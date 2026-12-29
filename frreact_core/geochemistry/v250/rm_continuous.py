"""New HT histories evaluate a continuous SUPCRTBL model at physical stage conditions."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..continuous_ht import PRIMARY, check_tp, verified
from . import gem_conditions, gem_design, rm_ht_plan
from .gem_system import canonical, fingerprint, require
from .rm_ht_database import extend, params, database
from .rm_ht_cell import calibrate
from .rm_ht_reaction import Reactor


def standard(source, tc, mpa):
    check_tp(PRIMARY, tc, mpa)
    table = gem_design.point(source, tc, mpa * 1e6, capability=(225., 340., 17e6, 20e6))
    # The adapter spells solid formulas in the iteration order of their atoms.
    # Match the immutable on-disk ordering before calibrating and hashing.
    return json.loads(canonical(table))


def calibrated(t, meta, scratch):
    """Project an independent HT point using the W and G reference fluids."""
    phases, keys, w = meta["minerals"], meta["elements"], meta["assays"]
    water = gem_design.solution(Path(scratch)/"W", t, w["W"], "NaCl")
    t = extend(t)
    ab = params(t, water)
    shift = calibrate(t, phases, keys, ab, w["G"])
    t["rm_ht"].update(gamma=list(ab), correction=shift,
                      identity=fingerprint(database(t, phases, ab, shift)))
    return t


def preview(tc, mpa, fractions=(0., 1., 0.)):
    """Aqueous equilibrium only. No solids transfer and no implicit heat balance."""
    path, meta, _ = verified(PRIMARY)
    t = standard(path, tc, mpa)
    phases, keys = meta["minerals"], meta["elements"]
    w = meta["assays"]
    f = np.asarray(fractions, float)
    require(f.shape == (3,) and np.isfinite(f).all() and min(f) >= 0 and abs(f.sum()-1) < 1e-12,
            "G, W and N water fractions must be nonnegative and sum to 1")
    with TemporaryDirectory() as scratch:
        t = calibrated(t, meta, scratch)
        reactor = Reactor(dict(table=t, phases=phases, keys=keys))
        inventory = np.array([[w[b]["inventory"].get(k, 0.) for k in keys] for b in "GWN"])
        state = reactor.solve(f @ inventory)
    return dict(source=PRIMARY, temperature_C=tc, pressure_MPa=mpa, source_sha256=meta["sha256"],
                fractions=dict(zip("GWN", f.tolist())), pH=state.ph, charge_eq=state.checks[1],
                max_element_error_mol=state.checks[0], logK_residual=state.residual,
                Ti_extrapolated=t["rm_ht"]["ti_extrapolated"], projection=fingerprint(reactor.cell.db),
                saturation={k:float(x) if np.isfinite(x) else None for k,x in state.saturation.items()})


def compile_history(parent, overrides=()):
    """Re-evaluate each unique point before freezing. Never change an existing request."""
    path, meta, _ = verified(PRIMARY)
    d = deepcopy(parent)
    plan = d["plan"]
    m = plan["model"]
    require(m["chemistry_engine"] == "GEMS3K" and m["solid_volume_basis"] == "initial"
            and m["phases"] == meta["minerals"] and m["components"][1:] == meta["elements"]
            and plan["inputs"]["source"]["sha256"] == meta["sha256"],
            "SUPCRTBL_HT requires a compatible finite-redox 23-phase CT source")
    code, activity, background, mode = gem_design._activity_options(m)
    require((code, background) == ("H", "NaCl"), "Unsupported HT activity model")
    changes = {}
    for name, tc, mpa in overrides:
        require(name not in changes and sum(s["bath"] == name for s in d["schedule"]) == 1,
                "Stage override must identify one unique feed")
        changes[name] = (float(tc), float(mpa))
    initial = plan["table"]
    origin = initial["T_K"] - 273.15, initial["P_Pa"] / 1e6
    plan["inputs"]["source"] = {"path":str(path), "sha256":meta["sha256"]}
    old_points = plan["points"]
    plan["points"] = {}
    with TemporaryDirectory() as tmp:
        def evaluate(tp, index):
            table = standard(path, *tp)
            if index:
                gem_conditions.geometry_volumes(plan, table, compile=True)
            # Recompute all native feeds from their conserved assays. The RM
            # compiler uses the local W activity and calibrates at local G.
            waters = {name:gem_design.solution(Path(tmp)/f"p{index}"/f"feed-{i}", table, assay,
                       background, mode, code=code, params=activity)
                      for i,(name,assay) in enumerate(plan["waters"].items())}
            return dict(table=table, waters=waters)

        plan.update(evaluate(origin, 0))
        require(plan["table"] == initial, "Initial thermodynamic state differs from the model")
        for stage in d["schedule"]:
            old = old_points[stage["point"]] if stage.get("point") else plan
            t = old["table"]
            require(t["T_K"] == stage.get("temperature_C", origin[0])+273.15
                    and t["P_Pa"] == stage.get("pressure_Pa",initial["P_Pa"])
                    and old["permissions"] == plan["permissions"]
                    and old["volume"] == plan["volume"]
                    and {k:v["inventory"] for k,v in old["waters"].items()} ==
                        {k:v["inventory"] for k,v in plan["waters"].items()},
                    "Inconsistent stage inputs or permissions")
            tp = changes.get(stage["bath"], (t["T_K"]-273.15, t["P_Pa"]/1e6))
            check_tp(PRIMARY, *tp)
            for k in ("point", "temperature_C", "pressure_Pa"):
                stage.pop(k, None)
            if tp == origin:
                continue
            tc, mpa = tp
            key = gem_conditions.point_key(plan, tc, mpa*1e6)
            if key not in plan["points"]:
                plan["points"][key] = dict(evaluate(tp, len(plan["points"])+1),
                                           permissions=plan["permissions"], volume=plan["volume"])
            stage.update(point=key, temperature_C=tc, pressure_Pa=mpa*1e6)

    plan["continuous_ht"] = dict(source=PRIMARY, sha256=meta["sha256"],
                                 method="SUPCRTBL-direct/1", parent_request=fingerprint(parent))
    result = rm_ht_plan.compile_request(d)
    result["source_request"] = fingerprint(parent)
    result = json.loads(canonical(result))
    rm_ht_plan.verify(result)
    return result
