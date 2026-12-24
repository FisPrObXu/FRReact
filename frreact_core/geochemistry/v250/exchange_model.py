"""Frozen inputs for full aqueous replacement in independent batch cells."""
import math
from pathlib import Path
import json

from .gem_system import GEMS, PHREEQC, check_tp, engine, fingerprint, require, verified
from .gem_mapping import validate

ELEMENTS = ("C", "Ca", "Cl", "H", "Mg", "O", "Zz")
CALCITE = dict(C=1, Ca=1, O=3)
BOUNDARY = "replace_all_aqueous_keep_solids"


def amounts(feed):
    """Formula amounts in mol, including solvent exactly once. No mineral feed."""
    require(set(feed) == {"H2O", "CaCO3", "MgCl2", "HCl", "O2"} and
            all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in feed.values())
            and min(feed[k] for k in ("H2O", "CaCO3", "MgCl2")) > 0, "Invalid formula amounts")
    c, h, m, w = (feed[k] for k in ("CaCO3", "HCl", "MgCl2", "H2O"))
    return dict(C=c, Ca=c, Cl=h+2*m, H=2*w+h, Mg=m, O=w+3*c+2*feed["O2"], Zz=0.)


def total(aqueous, stock):
    return {k: aqueous[k]+stock*CALCITE.get(k, 0) for k in ELEMENTS}


def validate_model(model):
    require(set(model) - {"space"} == {"schema","temperature_C","pressure_Pa","initial_calcite_mol",
                           "stages","boundary","transport_backend"} and
            model["schema"] == "frreact.carbonate-exchange/1" and model["boundary"] == BOUNDARY
            and model["transport_backend"] == "PETSc", "Unsupported batch model")
    initial = model["initial_calcite_mol"]
    if "space" in model:
        space = model["space"]
        require(set(space) == {"calcite_m3_mol","free_m3","source"} and
                isinstance(space["source"],str) and space["source"].strip()
                and len(space["free_m3"]) == len(initial)
                and all(type(q) in (int,float) and 0 <= q < math.inf
                        for q in [space["calcite_m3_mol"], *space["free_m3"]])
                and space["calcite_m3_mol"] > 0, "Invalid finite support")
    require(isinstance(initial,list) and initial and all(type(x) in (int,float) and
            math.isfinite(x) and x >= 0 for x in initial), "Invalid initial solid")
    require(type(model["temperature_C"]) in (int,float) and -273.15 < model["temperature_C"] < math.inf
            and type(model["pressure_Pa"]) in (int,float) and 0 < model["pressure_Pa"] < math.inf,
            "Invalid batch temperature or pressure")
    require(isinstance(model["stages"],list) and model["stages"], "Empty exchange schedule")
    for stage in model["stages"]:
        require(set(stage) == {"feed_mol", "duration_s", "fluid"} and
                type(stage["duration_s"]) in (int,float) and 0 < stage["duration_s"] < math.inf
                and isinstance(stage["fluid"],str) and stage["fluid"].strip()
                and len(stage["feed_mol"]) == len(initial), "Invalid boundary schedule")
        for feed in stage["feed_mol"]:
            amounts(feed)


def library_binding(spec):
    """Bind only the selected engine. This does not advance a cell."""
    if engine(spec) == GEMS:
        from .gem_node import GemNode
        with GemNode(spec["gem_system"]) as node:
            return {k: node.identity[k] for k in ("engine_version","engine_sha256","bridge_sha256")}
    from geochemistry.rc3.runtime import engine_sha256, candidate_runtime
    import phreeqcrm
    path = Path(phreeqcrm.__file__).resolve().parents[1]
    sha = engine_sha256()
    require(candidate_runtime(path, sha, runtime_directory=path) == path, "Missing verified RM runtime")
    manifest = json.loads((path/"runtime_manifest.json").read_bytes())
    return dict(engine_version=manifest["upstream"],engine_sha256=sha,patch_sha256=manifest["patch_sha256"])


def phreeqc_digest(db, model):
    from ..continuous_ht import PARENTS, slice_bytes
    if db in PARENTS:
        from hashlib import sha256
        if db == "pitzer_HT":
            require(all(feed["O2"] == 0 for stage in model["stages"] for feed in stage["feed_mol"]),
                    "pitzer_HT lacks the O(0) master required for an O2 feed")
        return sha256(slice_bytes(db, model["temperature_C"], model["pressure_Pa"]/1e6)).hexdigest()
    from geochemistry.rc3.fluids import database
    return database(db)[1]


def validate_input(record):
    data = record["input"]
    require(set(data) == {"schema","model","review","database_sha256","libraries"} and
            data["schema"] == "frreact.exchange-input/1" and fingerprint(data)==record["sha256"],
            "Changed or unknown exchange input")
    model = data["model"]
    validate_model(model)
    review = data["review"]
    spec = review["review"]
    require(review["sha256"] == fingerprint(spec) and spec["revision"] == fingerprint(model)
            and spec["schema"] == "frreact.chemistry-review/2"
            and not spec["warnings"] and spec["scope"] == "configuration_only"
            and spec["transport_backend"] == "PETSc" and spec["boundary"] == model["boundary"]
            and spec["stages"] == [dict(fluid=r["fluid"], duration_s=r["duration_s"],
                                       temperature_C=model["temperature_C"], pressure_Pa=model["pressure_Pa"])
                                   for r in model["stages"]]
            and all(spec[k] == model[k] for k in ("temperature_C","pressure_Pa")),
            "Review disagrees with the exchange model")
    if engine(spec) == GEMS:
        binding = spec["gem_system"]
        system, _ = verified(binding)
        check_tp(system, model["temperature_C"], model["pressure_Pa"])
        mapping = validate(binding,spec["resolved_phases"])
        require(data["database_sha256"] == binding["sha256"] and
                set(system["components"]) == set(ELEMENTS) and mapping["names"] == ["Calcite"]
                and not mapping["unresolved"], "Incomplete carbonate system")
        phase, = mapping["mapped"]
        require(phase["role"] == "equilibrium" and phase["phase_index"] >= system["solutions"]
                and phase["phase"] == "Calcite" and
                phase["coefficients"] == total(dict.fromkeys(ELEMENTS,0.),1.),
                "Calcite must be a pure, reversible CaCO3 phase")
    else:
        require(spec["chemistry_engine"] == PHREEQC and phreeqc_digest(spec["database_id"], model)
                == data["database_sha256"], "PHREEQC database has changed")
    return model, spec


def check_balance(feed, prior, stock, water, ph):
    require(set(water) == set(ELEMENTS) and math.isfinite(ph) and math.isfinite(stock) and stock >= 0,
            "Invalid exchange result")
    incoming = total(amounts(feed), prior)
    outgoing = total(water, stock)
    residual = {k: outgoing[k]-incoming[k] for k in ELEMENTS}
    # Absolute test for trace components and charge, relative term for solvent H/O.
    for k, value in residual.items():
        tol = 1e-12 + 1e-11*abs(incoming[k])
        require(abs(value) <= tol and (k == "Zz" or water[k] >= 0), f"Exchange balance failed: {k} {value}")
    return residual
