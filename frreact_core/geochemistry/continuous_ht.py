"""Resolve continuous HT sources to PHREEQC pressure slices or the 23-phase adapter."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "runtime_assets"
HOME = ASSETS / "databases/continuous_ht"
PRIMARY = "SUPCRTBL_HT"
PARENTS = {"phreeqc_HT": "phreeqc_dat", "llnl_HT": "llnl",
           "Thermoddem_HT": "thermoddem_v1_10", "pitzer_HT": "pitzer"}
PRESSURES = (17.70, 18.35, 18.51, 18.60, 18.68)
TEMPS = (25, *range(225, 341, 5))
STARTS = (225, 245, 265, 285, 305, 320)
INDEX_SHA256 = "27ed8a3fdfa5fa81ba6af43c141031deec09e9abd935ffd1352946d23dc2642d"


def check_tp(source, tc, mpa):
    if source not in (PRIMARY, *PARENTS):
        raise ValueError("Unknown continuous database")
    lo, hi = (17., 20.) if source == PRIMARY else (PRESSURES[0], PRESSURES[-1])
    if not (225 <= tc <= 340 and lo <= mpa <= hi):
        raise ValueError(f"{source} requires 225–340 °C and {lo:g}–{hi:g} MPa absolute")


def catalogue():
    raw = (HOME / "index.json").read_bytes()
    if sha256(raw).hexdigest() != INDEX_SHA256:
        raise ValueError("Changed continuous HT index")
    index = json.loads(raw)
    if index["schema"] != "frreact.continuous-ht/1" or set(index["sources"]) != {PRIMARY, *PARENTS}:
        raise ValueError("Unexpected continuous HT index")
    return index["sources"]


def verified(source):
    row = catalogue()[source]
    path = HOME / (source + (".json" if source == PRIMARY else ".npz"))
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"Changed HT source: {source}")
    return path, row, raw


def interval(tc):
    # Adjacent expressions share their boundary values. The last stencil
    # starts at 320, so its first five degrees overlap the preceding one.
    start = max(t for t in STARTS if t <= tc)
    return start, start + 20


def coefficients(values, start):
    """PHREEQC analytical_expression in K through five knots and the load anchor."""
    indices = [0, *(TEMPS.index(t) for t in range(start, start + 21, 5))]
    k = np.array(TEMPS)[indices] + 273.15
    basis = np.column_stack((np.ones_like(k), k, 1/k, np.log10(k), 1/k**2, k**2))
    scale = np.linalg.norm(basis, axis=0)
    return np.linalg.solve(basis / scale, values[indices]) / scale[:, None]


def render(source, tc, mpa, raw, digest):
    """Compute a local PHREEQC expression. Pressure effects are counted once."""
    check_tp(source, tc, mpa)
    if source not in PARENTS:
        raise ValueError("SUPCRTBL_HT requires the 23-phase CT adapter")
    from scipy.interpolate import CubicSpline

    start, end = interval(tc)
    with np.load(BytesIO(raw), allow_pickle=False) as pack:
        if str(pack["id"]) != source or tuple(pack["temperature"]) != TEMPS or tuple(pack["pressure"]) != PRESSURES:
            raise ValueError("Mismatched HT grid")
        # Interpolate corrected node values, not the ill-conditioned coefficients.
        values = CubicSpline(PRESSURES, pack["values"], extrapolate=False)(mpa)
        activity = CubicSpline(PRESSURES, pack["activity"], extrapolate=False)(mpa)
        template = str(pack["template"])
    coef = coefficients(values, start)
    if not (np.isfinite(coef).all() and np.isfinite(activity).all()):
        raise ValueError("Invalid continuous parameters")
    chunks = template.split("@REACTION@")
    parts = [chunks[0]]
    for rest, anchor, row in zip(chunks[1:], values[0], coef.T, strict=True):
        parts.extend([f"    -log_k {anchor:.17g}\n    -analytic ",
                      " ".join(f"{v:.17g}" for v in row), rest])
    text = "".join(parts)
    for i, row in enumerate(activity):
        text = text.replace(f"@ACTIVITY{i}@", " ".join(f"{v:.12g}" for v in row))
    header = (f"# FRReact continuous HT slice | {source} | {digest}\n"
              f"# {start} to {end} C at {mpa:.17g} MPa absolute only. Re-evaluate for other conditions.\n"
              "# PyGCC 1.5.4, SPEQ23, JN91. Awolayo & Tutolo (2022) doi:10.1016/j.chemgeo.2022.120984\n"
              "# Equilibrium subset. No gas, kinetic or 23-phase CT qualification. No brine refit.\n")
    return (header + text).encode()


def slice_bytes(source, tc, mpa):
    check_tp(source, tc, mpa)
    _, row, raw = verified(source)
    return render(source, tc, mpa, raw, row["sha256"])
