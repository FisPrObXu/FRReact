"""Opt-in Illite-Al equilibrium standard state for calibrated SUPCRTBL_HT points."""
from copy import deepcopy
import json
import math

from .. import continuous_ht as ht
from . import rm_ht_database as db
from .gem_system import digest, fingerprint, require


PHASE = "Illite-Al"
VERSION = "rm-ht-illite-al/1"
HOME = ht.HOME.parent / "mineral_ht"
SHA256 = "4d7764dbcbfe722a3924185e6e17cf62f4c75928918dd170d2495b9c77ad7d07"
SPEQ_SHA256 = "f27a981134277d3a76f0285fadf97debb085cef10dbfaebf7ac6be1050411d4c"
_ATOMS = {"Al": 2.85, "H": 2., "K": .85, "O": 12., "Si": 3.15}
_ANCHORS = {"Microcline": .85, "Pyrophyllite": 1., "Quartz": -3.4}


def _read(file, expected):
    raw = (HOME / file).read_bytes()
    require(digest(raw) == expected, "Changed Illite-Al reference " + file)
    return json.loads(raw)


def _point(t):
    """Check the pure-solid formation constant using the independent SPEQ export."""
    grid = _read("illite/illite.json", SHA256)
    require(grid["schema"] == "frreact.illite-pygcc/1" and grid["scope"] == "diagnostic_only"
            and not grid["production_approved"], "Unexpected PyGCC source scope")
    phase = grid["phases"][PHASE]
    require(phase["atoms"] == _ATOMS and phase["charge"] == 0 and phase["anchors"] == _ANCHORS,
            "Invalid Illite-Al solid cycle")
    temperature, pressure = t["T_K"], t["P_Pa"]
    matches = [n for n in phase["nodes"] if n["T_K"] == temperature and n["P_Pa"] == pressure]
    require(len(matches) == 1 and matches[0]["within_HT"], "Illite-Al requires an exact HT node")
    n = matches[0]
    require(225 <= n["T_C"] <= 340 and n["T_C"] + 273.15 == temperature
            and n["extrapolated"] == (n["T_C"] > 300) and n["Cp_J_mol_K"] > 0
            and 0 < t["Psat_Pa"] < pressure and 0 < n["Psat_Pa"] < pressure,
            "Invalid Illite-Al liquid point")
    speq = _read("speq/speq23.json", SPEQ_SHA256)
    i, j = speq["P_Pa"].index(pressure), speq["T_C"].index(n["T_C"])
    terms = []
    for name, weight in _ANCHORS.items():
        key, scale = grid["method"]["anchor_map"][name]
        ref = speq["species"][key]
        require(ref["valid"][i][j], "Invalid SPEQ23 reference " + key)
        terms.append(weight * scale * ref["G_J_mol"][i][j])
    # Preserve PyGCC's gas constant here. The dimensionless cycle is then
    # transferred to HT, whose PHREEQC adapter uses its own reference R.
    rt = grid["method"]["gas_constant_cal_mol_K"] * grid["method"]["cal_to_J"] * temperature
    residual = (math.fsum(terms) - n["G_J_mol"]) / (rt * math.log(10.)) - n["logK_cycle"]
    require(abs(residual) < 1.e-9, "Inconsistent Illite-Al formation constant")
    return phase, n, residual


def _check_parent(t, source):
    """Check the calibrated database and its precursor, including pressure and volumes."""
    meta = t["rm_ht"]
    require(meta["version"] == db.VERSION and t["sha256"] == source["parent_sha256"]
            and t["database"] == source["parent"], "Expected calibrated SUPCRTBL_HT")
    require({"gamma", "correction", "identity"} <= meta.keys(), "Missing HT calibration")
    # Reverse the two operations in rm_ht_database.extend. A database text
    # hash by itself omits pressure, geometry volumes and inactive records.
    raw = deepcopy(t)
    raw.pop("rm_ht")
    raw["species"] = raw["species"][:-3]
    quartz = next((r for r in raw["species"] if r["key"] == "Quartz"), None)
    require(quartz is not None, "Missing HT quartz")
    quartz["G_J_mol"] -= db.R * t["T_K"] * math.log(10.) * meta["quartz_logK_shift"]
    require(fingerprint(raw) == meta["parent"], "Changed HT parent point")
    rebuilt = db.extend(raw)
    require(rebuilt["species"] == t["species"] and
            all(meta.get(k) == v for k, v in rebuilt["rm_ht"].items()), "Changed HT standard states")
    text = db.database(t, source["minerals"], meta["gamma"], meta["correction"])
    require(fingerprint(text) == meta["identity"], "Changed 23-phase database")


def extend(table, phases=None):
    """Return an independent 24-phase point. Optional phases is the new order."""
    source = ht.catalogue()[ht.PRIMARY]
    old = source["minerals"]
    order = old + [PHASE] if phases is None else list(phases)
    require(len(order) == 24 and [x for x in order if x != PHASE] == old,
            "Illite-Al must preserve all 23 HT phases in order")
    rows = {r["key"]: r for r in table["species"]}
    require(len(rows) == len(table["species"]) and PHASE not in rows and "rm_ht" in table
            and "illite" not in table["rm_ht"] and PHASE not in table["rm_ht"].get("correction", {}),
            "Duplicate or incompatible Illite-Al extension")
    phase, node, residual = _point(table)
    _check_parent(table, source)
    coeff = phase["anchors"]
    require(all(rows[k]["state"] == "Solid" and rows[k]["charge"] == 0 for k in coeff),
            "Invalid HT solid anchors")
    for element in table["kg_mol"]:
        count = math.fsum(c * rows[k]["atoms"].get(element, 0.) for k, c in coeff.items())
        require(abs(count - _ATOMS.get(element, 0.)) < 1.e-12, "Unbalanced Illite-Al " + element)
    mass = math.fsum(x * table["kg_mol"][el] for el, x in _ATOMS.items())
    volume = phase["V_m3_mol"]
    require(abs(mass - phase["mass_kg_mol"]) < 1.e-12 and abs(mass - phase["pygcc_mass_kg_mol"]) < 1.e-6
            and volume > 0 and 2600 < mass / volume < 3100
            and abs(mass / volume - phase["density_kg_m3"]) < 1.e-8, "Invalid Illite-Al mass or volume")

    # SI(Al) = sum(c * SI_HT) + logK_cycle. Apply the same linear map to
    # the calibrated PHREEQC corrections, once, after the standard-state shift.
    t = deepcopy(table)
    meta = t["rm_ht"]
    correction = meta["correction"]
    correction[PHASE] = math.fsum(c * correction[k] for k, c in coeff.items())
    base = math.fsum(c * rows[k]["G_J_mol"] for k, c in coeff.items())
    rt = db.R * t["T_K"] * math.log(10.)
    energy = base - rt * node["logK_cycle"]
    require(math.isfinite(energy) and abs((base - energy) / rt - node["logK_cycle"]) < 1.e-10
            and abs(correction[PHASE]) < 2., "Invalid Illite-Al energy or correction")
    row = dict(key=PHASE, label=PHASE, model=VERSION, state="Solid", atoms=phase["atoms"],
               charge=0., G_J_mol=energy, V_m3_mol=volume, mass_kg_mol=mass)
    geometry = {"V_geometry_m3_mol" in r for r in rows.values() if r["state"] == "Solid"}
    require(len(geometry) == 1, "Inconsistent HT solid geometry basis")
    if True in geometry:
        row["V_geometry_m3_mol"] = volume
    t["species"].append(row)
    meta["illite"] = dict(version=VERSION, phase=PHASE, sha256=SHA256, speq_sha256=SPEQ_SHA256,
        parent_identity=meta["identity"], parent_table_sha256=fingerprint(table),
        formula=phase["formula"], anchors=coeff, logK_cycle=node["logK_cycle"],
        cycle_residual=residual, T_C=node["T_C"], P_Pa=node["P_Pa"], extrapolated=node["extrapolated"],
        density_kg_m3=mass / volume, G_J_mol=energy, correction=correction[PHASE],
        method="single pure endmember, PyGCC solid cycle on SUPCRTBL_HT anchors")
    meta["identity"] = fingerprint(db.database(t, order, meta["gamma"], correction))
    return t


def verify(table, phases=None):
    """Rebuild from the preserved 23-phase parent and check every output field."""
    parent = deepcopy(table)
    meta = parent["rm_ht"]
    audit = meta.pop("illite", {})
    require(audit.get("version") == VERSION and "parent_identity" in audit
            and parent["species"][-1]["key"] == PHASE, "Missing Illite-Al extension")
    parent["species"].pop()
    meta["correction"].pop(PHASE, None)
    meta["identity"] = audit["parent_identity"]
    require(fingerprint(parent) == audit.get("parent_table_sha256"), "Changed Illite-Al parent")
    require(fingerprint(extend(parent, phases)) == fingerprint(table), "Changed Illite-Al projection")
    return True
