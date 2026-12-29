"""Independent PyGCC standards and per-reaction coverage, separate from frozen jobs."""
from hashlib import sha256
from io import BytesIO
import json
import math

import numpy as np

from . import continuous_ht as ht

HOME = ht.HOME.parent / "component_ht"
SPEQ = "PyGCC_SPEQ23"
CT = "SUPCRTBL_HT_active"
GRID_SOURCES = (SPEQ, *(s + "_active" for s in ht.PARENTS), *(s + "_all" for s in ht.PARENTS))
SOURCES = (SPEQ, CT, *GRID_SOURCES[1:])
SCOPE = ("Diagnostic only. SPEQ23 uses a common reaction basis. *_active shows solver readback. "
         "The four complete inventories "
         "identify the source for each reaction, including independent estimates and unavailable "
         "data. Gases use standard states, not a high-pressure fugacity model. No run is modified.")


def catalogue():
    raw = (HOME / "index.json").read_bytes()
    if sha256(raw).hexdigest() != (HOME / "index.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Changed HT component index")
    index = json.loads(raw)
    if (index["schema"] != "frreact.component-ht/1" or index["scope"] != "diagnostic_only"
            or tuple(index["temperature_C"]) != ht.TEMPS[1:] or tuple(index["pressure_MPa"]) != ht.PRESSURES
            or set(index["sources"]) not in ({SPEQ}, set(GRID_SOURCES))):
        raise ValueError("Invalid HT component index")
    return index["sources"]


def _data(source):
    entries = catalogue()
    if source not in entries:
        raise ValueError(f"{source} is not installed. Select {SPEQ} for independent standards.")
    entry = entries[source]
    raw = (HOME / (source + ".npz")).read_bytes()
    if sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError("Changed HT components for " + source)
    with np.load(BytesIO(raw), allow_pickle=False) as pack:
        records = json.loads(str(pack["records"]))
        values = pack["logk"]
        energy = pack["G_J_mol"] if source == SPEQ else None
        shape = (entry["rows"], len(ht.PRESSURES), len(ht.TEMPS)-1)
        if (str(pack["source"]) != source or tuple(pack["temperature"]) != ht.TEMPS[1:]
                or tuple(pack["pressure"]) != ht.PRESSURES or len(records) != shape[0]
                or values.shape != shape or np.isinf(values).any()
                or np.isfinite(values).sum() != entry["valid"]
                or (energy is not None and (energy.shape != shape or
                    not np.array_equal(np.isfinite(values), np.isfinite(energy))))):
            raise ValueError("Invalid component grid for " + source)
    return records, values, energy


def _axis(grid, value):
    j = int(np.searchsorted(grid, value))
    if grid[j] == value:
        return [(j, 1.)]
    fraction = (value-grid[j-1]) / (grid[j]-grid[j-1])
    return [(j-1, 1.-fraction), (j, fraction)]


def check_tp(tc, mpa):
    if not (ht.TEMPS[1] <= tc <= ht.TEMPS[-1] and ht.PRESSURES[0] <= mpa <= ht.PRESSURES[-1]):
        raise ValueError("Component diagnostics require 225–340 °C and 17.70–18.68 MPa absolute")


def query(source, temperature_C, pressure_MPa, pattern=""):
    """Use adjacent valid nodes only. Missing values stay blank in the GUI and CSV."""
    if source not in SOURCES:
        raise ValueError("Unknown HT component source")
    tc, mpa = float(temperature_C), float(pressure_MPa)
    check_tp(tc, mpa)
    if source == CT:
        return [row for row in ct_rows(tc, mpa) if pattern.strip().casefold() in row["phase"].casefold()]
    records, values, energy = _data(source)
    nodes = [(i, j, p*t) for i, p in _axis(ht.PRESSURES, mpa) for j, t in _axis(ht.TEMPS[1:], tc)]
    needle = pattern.strip().casefold()

    def sample(array, col):
        if array is None:
            return None
        value = math.fsum(array[col, i, j] * weight for i, j, weight in nodes)
        return value if math.isfinite(value) else None

    result = []
    for col, item in enumerate(records):
        if needle not in item["phase"].casefold():
            continue
        lk = sample(values, col)
        status = [item["kind"], "node" if len(nodes) == 1 else "bilinear estimate"]
        if item.get("line"):
            status.append(f'line {item["line"]}')
        if "charge" in item:
            status.append(f'charge {item["charge"]:+d}')
        if item.get("basis"):
            status.append("basis identity")
        if "donor" in item:
            status.append(f'independent estimate from {item["donor"]} line {item["donor_line"]}')
        if item.get("reason"):
            status.append(item["reason"])
        status.extend(item.get("flags", []))
        if lk is None:
            status.append("unavailable at this state")
        if tc > 300:
            status.append("extrapolation >300 C")
        result.append(dict(source=source, phase=item["phase"], formula=item["formula"],
                           method=item["method"], equation=item.get("equation"), logK=lk,
                           T_C=tc, P_MPa=mpa, G_J_mol=sample(energy, col), V_m3_mol=None,
                           Cp_J_mol_K=None, status=" | ".join(status)))
    return result


def ct_rows(tc, mpa):
    """Actual 24-phase adapter targets. G and log K use its electron reference."""
    if tc not in ht.TEMPS[1:] or mpa not in ht.PRESSURES:
        raise ValueError("The CT adapter with Illite-Al requires an exact temperature and pressure node")
    from tempfile import TemporaryDirectory
    from .v250 import ht_illite, rm_continuous, rm_ht_database as db
    path, meta, _ = ht.verified(ht.PRIMARY)
    phases = meta["minerals"][:-2] + [ht_illite.PHASE] + meta["minerals"][-2:]
    with TemporaryDirectory() as scratch:
        t = rm_continuous.standard(path, tc, mpa)
        table = ht_illite.extend(rm_continuous.calibrated(t, meta, scratch), phases)
    species, basis, reactions = db.project(table, phases)
    targets = {r["key"]: r for r in reactions}
    items = []
    for name in [*meta["species"], *phases]:
        species_row = species[name]
        reaction = targets.get(name)
        status = [species_row["state"], "CT target logK", "electron reference offset 5"]
        method = "SUPCRTBL_HT"
        if reaction is None:
            if name not in basis:
                raise ValueError("Missing CT reaction " + name)
            status.append("basis identity")
        if name == ht_illite.PHASE:
            method += " / PyGCC solid cycle"
        if name.startswith("Ti(OH)"):
            method += " / Ti hydrolysis"
            status.append("zero excess volume assumed")
        if tc > 300 and (name == ht_illite.PHASE or "Ti" in species_row["atoms"]):
            status.append("extrapolation >300 C")
        items.append(dict(source=CT, phase=name, formula=db.formula(species_row["atoms"]),
                          method=method, equation=reaction["eq"] if reaction else f"{name} = {name}",
                          logK=reaction["logK"] if reaction else 0., T_C=tc, P_MPa=mpa,
                          G_J_mol=species_row["G_J_mol"], V_m3_mol=species_row["V_m3_mol"],
                          Cp_J_mol_K=None, status=" | ".join(status)))
    return items
