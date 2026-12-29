"""Read-only phase diagnostics. No registration or substitution in reaction models."""
from hashlib import sha256
from io import BytesIO
import json
import math

import numpy as np

from . import continuous_ht as ht

HOME = ht.HOME.parent / "mineral_ht"
ILLITE_HT = "SUPCRTBL_HT+Illite-Al"
INDEX_SHA256 = "640123de8390088ac3f53a3145cda162808a5fa9f849be9b9ebbb0d9520b496b"


def _verified(name, expected):
    raw = (HOME / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Changed mineral asset " + name)
    return raw


def catalogue():
    index = json.loads(_verified("index.json", INDEX_SHA256))
    if (index["schema"] != "frreact.mineral-ht/1" or index["scope"] != "diagnostic_only"
            or index["parent_index"] != ht.INDEX_SHA256 or set(index["sources"]) != set(ht.PARENTS)):
        raise ValueError("Incompatible mineral catalogue")
    return index


def _bracket(grid, value):
    """Use only adjacent grid values. No extrapolation beyond tabulated T or P."""
    for j, upper in enumerate(grid):
        if value == upper:
            return [(j, 1.)]
        if value < upper:
            if j == 0:
                break
            w = (value-grid[j-1])/(upper-grid[j-1])
            return [(j-1, 1.-w), (j, w)]
    raise ValueError("Outside the mineral table")


def _phases(source, tc, mpa, read):
    base = "phases/" + ht.PARENTS[source]
    parent = json.loads(read(base + ".json"))
    other = json.loads(read(base + ".pygcc.json"))
    links = json.loads(read("phases/links.json"))[source]
    speq = json.loads(read("speq/speq23.json"))
    with np.load(BytesIO(read(base + ".npz")), allow_pickle=False) as table:
        if (list(table["phases"]) != list(parent["phases"]) or tuple(table["temperature"]) != ht.TEMPS[1:]
                or tuple(table["pressure"]) != ht.PRESSURES or parent["sha256"] != other["parent_sha256"]
                or ht.catalogue()[source]["sha256"] != other["sha256"]):
            raise ValueError("Inconsistent phase grid")
        raw = table["logk"]
    nodes = [(i, j, p*t) for i, p in _bracket(ht.PRESSURES, mpa)
             for j, t in _bracket(ht.TEMPS[1:], tc)]
    def value(grid):
        return math.fsum(grid[i][j]*weight for i, j, weight in nodes)
    note = "node" if len(nodes)==1 else "bilinear estimate"
    for col, (phase, item) in enumerate(parent["phases"].items()):
        status = [note, item["kind"], "extrapolation >300 C" if tc>300 else "validity unverified"]
        other_entry = other["phases"].get(phase)
        if other_entry is None:
            status.append("outside equilibrium subset" if item["pygcc"] in
                          ("unavailable_from_pygcc", "outside_verified_subset") else item["pygcc"])
        if phase in links:
            status.append("independent PyGCC " + ", ".join(f"{a}/{b}" for a,b in links[phase]))
        # Some databases give a pressure correction even when they supply no
        # temperature law. Retain these raw values only in the audit archive.
        lk = None if item["law"]=="no_temperature_law" else value(raw[:, :, col])
        if lk is None:
            status.append("reference only, no temperature law")
        yield dict(phase=phase, method="parent / "+item["law"], formula=item["formula"],
                   equation=item["equation"], logK=lk, status=" | ".join(status))
        if other_entry:
            warning = ""
            pure = speq["species"].get(phase)
            if phase in speq["excluded"]:
                warning = " | independent SPEQ23 audit excluded this name"
            elif pure and any(not pure["valid"][i][j] for i,j,_ in nodes):
                warning = " | outside independent SPEQ23 validity"
            yield dict(phase=phase, method="PyGCC / SPEQ23 / LK_PHASE", formula=other_entry["formula"],
                       equation=other_entry["equation"], logK=value(other_entry["logk"]),
                       status=note+" | equilibrium subset"+(" | conditional >300 C" if tc>300 else "")+warning)


def _primary(tc, mpa, illite=False):
    from .v250 import rm_ht_database as db, rm_continuous
    path, meta, _ = ht.verified(ht.PRIMARY)
    table = rm_continuous.standard(path, tc, mpa)
    phases = meta["minerals"]
    if illite:
        from .v250 import ht_illite
        from tempfile import TemporaryDirectory
        if tc not in range(225,341,5) or mpa not in ht.PRESSURES:
            raise ValueError("Illite-Al requires exact HT temperature and pressure nodes")
        phases = phases[:-2]+[ht_illite.PHASE]+phases[-2:]
        with TemporaryDirectory() as scratch:
            table = ht_illite.extend(rm_continuous.calibrated(table, meta, scratch), phases)
    else:
        table = db.extend(table)
    solids, _, rx = db.project(table, phases)
    for reaction in rx:
        if reaction["solid"]:
            phase = reaction["key"]
            r = solids[phase]
            note = "HT target logK | electron reference offset 5"
            if "Ti" in r["atoms"] and table["rm_ht"]["ti_extrapolated"]:
                note += " | Ti extrapolation"
            if illite and phase == ht_illite.PHASE:
                note += " | PyGCC solid cycle | pure endmember"
                if table["rm_ht"]["illite"]["extrapolated"]:
                    note += " | extrapolation >300 C"
            yield dict(phase=phase, method=f"SUPCRTBL_HT / {len(phases)}", formula=db.formula(r["atoms"]),
                       equation=reaction["eq"], logK=reaction["logK"], G_J_mol=r["G_J_mol"],
                       V_m3_mol=r["V_m3_mol"], status=note)


def _equation(formula, coefficients):
    def side(sign):
        return [f"{abs(c):g} {name}" for name,c in coefficients.items() if sign*c>0]
    return " + ".join([formula, *side(-1)]) + " = " + " + ".join(side(1))


def _independent(tc, mpa, index, read):
    if tc not in range(225,351,5) or mpa not in ht.PRESSURES:
        raise ValueError("PyGCC requires exact nodes at 225–350 °C in 5 °C steps and "
                         "17.70, 18.35, 18.51, 18.60 or 18.68 MPa. Only clays extend above 340 °C.")
    for label, file in index["extensions"].items():
        clay = label in ("Illite", "Clays")
        if not clay and tc>340:
            continue
        pack = json.loads(read(file))
        method = "PyGCC / " + label
        if clay:
            for phase, obj in pack["phases"].items():
                node, = [r for r in obj["nodes"] if r["T_C"]==tc and r["P_Pa"]==round(mpa*1e6)]
                status = "clay estimate" + (" | extrapolation >300 C" if node["extrapolated"] else "")
                if not node["within_HT"]:
                    status += " | outside HT"
                yield dict(phase=phase, method=method, formula=obj["formula"],
                           equation=_equation(obj["formula"], obj["reaction"]),
                           logK=node["logK_dissolution"], G_J_mol=node["G_J_mol"],
                           V_m3_mol=obj["V_m3_mol"], Cp_J_mol_K=node["Cp_J_mol_K"], status=status)
        else:
            i,j = pack["P_Pa"].index(round(mpa*1e6)), pack["T_C"].index(tc)
            for phase, obj in pack["species"].items():
                row = dict(phase=phase, method=method, formula=obj["formula"], status="outside validity")
                if obj["valid"][i][j]:
                    row.update({k:obj[k][i][j] for k in ("G_J_mol","V_m3_mol","Cp_J_mol_K")})
                    row["status"] = " | ".join(["pure phase", "independent reference", *obj.get("flags",[])])
                yield row
        for phase, obj in pack.get("excluded", {}).items():
            reasons = obj.get("reasons") or obj.get("reason") or obj.get("flags") or "see source audit"
            note = ", ".join(map(str, reasons)) if isinstance(reasons,list) else str(reasons)
            yield dict(phase=phase, method=method, formula=obj.get("formula"), status="excluded | "+note)


def query(source, temperature_C, pressure_MPa, pattern=""):
    """Inspect exact independent nodes or parent grids. Substring match on phase names."""
    tc, mpa = float(temperature_C), float(pressure_MPa)
    if source != "PyGCC":
        ht.check_tp(ht.PRIMARY if source == ILLITE_HT else source, tc, mpa)
    if source in (ht.PRIMARY, ILLITE_HT):
        records = _primary(tc, mpa, source == ILLITE_HT)
    else:
        index = catalogue()
        def read(file):
            return _verified(file, index["files"][file])
        records = (_independent(tc, mpa, index, read) if source=="PyGCC"
                   else _phases(source, tc, mpa, read))
    empty = dict(source=source, phase="", method="", T_C=tc, P_MPa=mpa, logK=None, equation=None,
                 formula=None, G_J_mol=None, V_m3_mol=None, Cp_J_mol_K=None, status="")
    needle = pattern.strip().casefold()
    return [empty | r for r in records if needle in r["phase"].casefold()]
