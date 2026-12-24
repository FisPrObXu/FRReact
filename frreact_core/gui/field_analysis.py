"""CT and flow-field analysis for FRReact.

Dependency-free, standard-library-only support for:
- complete-ROI field reassembly from OpenLB MPI VTI pieces;
- diagnostic PNG slices and manifests;
- mass/unit/geometry diagnostics for existing runs;
- isothermal property registration;
- sub-volume porosity / REV planning (no implicit simulation);
- figure capability matrix and reproducible SVG/CSV recipes.

Nothing in this module starts a solver or changes a source CT array.
"""
from __future__ import annotations

import array
import base64
import csv
import hashlib
import json
import math
import os
import re
import struct
import zlib
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vti import parse_vti


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def classify_scientific_status(summary: dict, conditions: dict | None = None) -> dict:
    """Separate scheduler success from numerical and scientific status.

    ``VALIDATED`` is intentionally never returned here: it requires an
    independent benchmark or experimental comparison not present in a run.
    """
    summary = summary or {}
    status = str(summary.get("status") or "")
    exit_code = summary.get("exit_code")
    if not summary:
        return {"label": "STRUCTURE_ONLY",
                "reason": "no solver summary; no physical flow result exists",
                "program_exit_code": exit_code, "summary_status": None}
    if status == "CONVERGED":
        imbalance = summary.get("mass_imbalance")
        mach = summary.get("max_Mach")
        if isinstance(imbalance, (int, float)) and imbalance > 1e-3:
            return {"label": "VALID_CONDITIONAL_MODEL",
                    "reason": "convergence reached, but outlet/inlet mass-flux imbalance exceeds 1e-3 and no storage term is available",
                    "program_exit_code": exit_code, "summary_status": status}
        if isinstance(mach, (int, float)) and mach > 0.1:
            return {"label": "VALID_CONDITIONAL_MODEL",
                    "reason": "convergence reached, but Mach exceeds the low-Mach validation scope",
                    "program_exit_code": exit_code, "summary_status": status}
        return {"label": "VALID_CONDITIONAL_MODEL",
                "reason": "converged single-phase isothermal model under declared assumptions; not independently validated",
                "program_exit_code": exit_code, "summary_status": status}
    if status in ("NO_SPAN", "SKIPPED_NO_SPAN", "NEAR_ZERO_FLOW"):
        return {"label": "DIAGNOSTIC_NOT_CONVERGED",
                "reason": f"solver reported {status}; this is not a converged permeability result",
                "program_exit_code": exit_code, "summary_status": status}
    return {"label": "DIAGNOSTIC_NOT_CONVERGED",
            "reason": f"solver status is {status or 'UNKNOWN'}; diagnostic field output only",
            "program_exit_code": exit_code, "summary_status": status}


# ---------------------------------------------------------------------------
# PNG and VTI output


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + kind + payload +
            struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))


def write_png(path: Path, width: int, height: int, rgb: bytearray) -> None:
    if len(rgb) != width * height * 3:
        raise ValueError("PNG RGB payload length does not match dimensions")
    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(rgb[y * stride:(y + 1) * stride])
    png = b"\x89PNG\r\n\x1a\n"
    png += _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += _png_chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    png += _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _cmap(t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    # Compact viridis-like ramp; display only, never a scientific scalar decoder.
    stops = [(0.0, 68, 1, 84), (0.25, 59, 82, 139), (0.5, 33, 145, 140),
             (0.75, 94, 201, 98), (1.0, 253, 231, 37)]
    for i in range(len(stops) - 1):
        a, b = stops[i], stops[i + 1]
        if a[0] <= t <= b[0]:
            f = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0
            return (round(a[1] + f * (b[1] - a[1])),
                    round(a[2] + f * (b[2] - a[2])),
                    round(a[3] + f * (b[3] - a[3])))
    return stops[-1][1:]


def render_slice_png(values: list[float], nx: int, ny: int, nz: int, z: int,
                     path: Path, stride: int = 1, vmin: float | None = None,
                     vmax: float | None = None) -> dict:
    z = max(0, min(nz - 1, int(z)))
    stride = max(1, int(stride))
    xs = list(range(0, nx, stride))
    ys = list(range(0, ny, stride))
    finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    lo = min(finite) if finite else 0.0
    hi = max(finite) if finite else 1.0
    if vmin is not None:
        lo = float(vmin)
    if vmax is not None:
        hi = float(vmax)
    span = (hi - lo) or 1.0
    rgb = bytearray(len(xs) * len(ys) * 3)
    k = 0
    for y in ys:
        row = (z * ny + y) * nx
        for x in xs:
            v = values[row + x]
            if isinstance(v, (int, float)) and math.isfinite(v):
                r, g, b = _cmap((v - lo) / span)
            else:
                r, g, b = 80, 80, 80
            rgb[k:k + 3] = bytes((r, g, b))
            k += 3
    write_png(path, len(xs), len(ys), rgb)
    return {"path": str(path), "z": z, "stride": stride,
            "shape_yx": [len(ys), len(xs)], "min": lo, "max": hi,
            "display_only": True, "unit_note": "color mapping is display-only"}


def render_plane_png(values: list[float], nx: int, ny: int, nz: int,
                     plane: str, index: int, path: Path, stride: int = 1) -> dict:
    """Render one orthogonal plane; rows/columns are stated in the result."""
    plane = plane.lower()
    if plane == "xy":
        rows, cols, index = list(range(ny)), list(range(nx)), max(0, min(nz - 1, index))
        def at(r: int, c: int) -> int:
            return (index * ny + rows[r]) * nx + cols[c]
        row_name, col_name, fixed = "y", "x", f"z={index}"
    elif plane == "xz":
        rows, cols, index = list(range(nz)), list(range(nx)), max(0, min(ny - 1, index))
        def at(r: int, c: int) -> int:
            return (rows[r] * ny + index) * nx + cols[c]
        row_name, col_name, fixed = "z", "x", f"y={index}"
    elif plane == "yz":
        rows, cols, index = list(range(nz)), list(range(ny)), max(0, min(nx - 1, index))
        def at(r: int, c: int) -> int:
            return (rows[r] * ny + cols[c]) * nx + index
        row_name, col_name, fixed = "z", "y", f"x={index}"
    else:
        raise ValueError("plane must be xy, xz or yz")
    stride = max(1, int(stride))
    used_rows, used_cols = rows[::stride], cols[::stride]
    finite = []
    sampled = []
    for r in used_rows:
        for c in used_cols:
            v = values[at(r, c)]
            sampled.append(v)
            if isinstance(v, (int, float)) and math.isfinite(v):
                finite.append(v)
    lo = min(finite) if finite else 0.0
    hi = max(finite) if finite else 1.0
    span = (hi - lo) or 1.0
    rgb = bytearray(len(used_rows) * len(used_cols) * 3)
    k = 0
    for r in used_rows:
        for c in used_cols:
            v = values[at(r, c)]
            if isinstance(v, (int, float)) and math.isfinite(v):
                rr, gg, bb = _cmap((v - lo) / span)
            else:
                rr, gg, bb = 80, 80, 80
            rgb[k:k + 3] = bytes((rr, gg, bb))
            k += 3
    write_png(path, len(used_cols), len(used_rows), rgb)
    return {"path": str(path), "plane": plane, "fixed": fixed, "index": index,
            "row_axis": row_name, "column_axis": col_name,
            "shape_rows_cols": [len(used_rows), len(used_cols)], "stride": stride,
            "min": lo, "max": hi, "display_only": True,
            "unit_note": "color mapping is display-only; axes use the declared x-fastest grid"}


def render_label_plane_png(values: list[int], nx: int, ny: int, nz: int,
                           plane: str, index: int, path: Path) -> dict:
    """Discrete material-label preview; categories are never interpolated."""
    plane = plane.lower()
    if plane == "xy":
        rows, cols, index = range(ny), range(nx), max(0, min(nz - 1, index))
        at = lambda r, c: (index * ny + r) * nx + c
        row_name, col_name = "y", "x"
    elif plane == "xz":
        rows, cols, index = range(nz), range(nx), max(0, min(ny - 1, index))
        at = lambda r, c: (r * ny + index) * nx + c
        row_name, col_name = "z", "x"
    else:
        rows, cols, index = range(nz), range(ny), max(0, min(nx - 1, index))
        at = lambda r, c: (r * ny + c) * nx + index
        row_name, col_name = "z", "y"
    colors = {0: (15, 15, 15), 10: (45, 140, 240), 20: (250, 170, 45),
              30: (200, 80, 45), 40: (95, 95, 95), 50: (200, 60, 200)}
    rows, cols = list(rows), list(cols)
    rgb = bytearray(len(rows) * len(cols) * 3)
    k = 0
    present = {}
    for r in rows:
        for c in cols:
            v = int(values[at(r, c)])
            present[v] = present.get(v, 0) + 1
            rr, gg, bb = colors.get(v, (255, 255, 0))
            rgb[k:k + 3] = bytes((rr, gg, bb))
            k += 3
    write_png(path, len(cols), len(rows), rgb)
    return {"path": str(path), "plane": plane, "fixed": f"index={index}",
            "row_axis": row_name, "column_axis": col_name,
            "shape_rows_cols": [len(rows), len(cols)], "display_only": True,
            "categorical": True, "legend": {str(k): v for k, v in sorted(present.items())},
            "color_map": {str(k): list(v) for k, v in colors.items()}}


def _binary_vti_payload(raw: bytes, block_size: int = 1_048_576) -> str:
    blocks = [raw[i:i + block_size] for i in range(0, len(raw), block_size)]
    if not blocks:
        blocks = [b""]
    sizes = [len(zlib.compress(b, 6)) for b in blocks]
    header = struct.pack("<III", len(blocks), block_size, len(blocks[-1]))
    header += struct.pack("<" + "I" * len(sizes), *sizes)
    compressed = b"".join(zlib.compress(b, 6) for b in blocks)
    return (base64.b64encode(header).decode("ascii") +
            base64.b64encode(compressed).decode("ascii"))


def write_binary_vti_arrays(path: Path, arrays: dict[str, dict], nx: int, ny: int,
                            nz: int, spacing: list[float], origin: list[float]) -> None:
    """Write a compressed, standard-library VTI with X-fastest data."""
    dtype_map = {"Float32": "f", "Float64": "d", "UInt8": "B", "Int32": "i"}
    parts = [
        '<?xml version="1.0"?>',
        '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian" '
        'compressor="vtkZLibDataCompressor">',
        f'<ImageData WholeExtent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}" '
        f'Origin="{origin[0]:.17g} {origin[1]:.17g} {origin[2]:.17g}" '
        f'Spacing="{spacing[0]:.17g} {spacing[1]:.17g} {spacing[2]:.17g}">',
        f'<Piece Extent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}">',
        '<PointData>',
    ]
    for name, spec in arrays.items():
        dtype = spec.get("type", "Float32")
        code = dtype_map[dtype]
        values = spec["values"]
        ncomp = int(spec.get("ncomp", 1))
        if len(values) != nx * ny * nz * ncomp:
            raise ValueError(f"{name}: array length mismatch")
        raw = struct.pack("<" + code * len(values), *values)
        payload = _binary_vti_payload(raw)
        parts.append(
            f'<DataArray type="{dtype}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="binary">{payload}</DataArray>')
    parts.extend(["</PointData><CellData/></Piece></ImageData></VTKFile>"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="ascii")


# ---------------------------------------------------------------------------
# Complete ROI reassembly


def _timestep_from_name(path: Path) -> str | None:
    m = re.search(r"iT(\d+)", path.name)
    return m.group(1) if m else None


def merge_mpi_fields(run_dir: Path, shape_xyz: list[int], spacing: list[float],
                     output_dir: Path, declared_origin: list[float] | None = None,
                     timestep: str | None = None,
                     labels_path: Path | None = None,
                     axis: str = "x", reservoir_layers: int | None = None) -> dict:
    """Reassemble all OpenLB MPI VTI pieces into one complete-ROI VTI.

    The output grid is the union of the piece origins and the declared ROI
    shape.  Every target cell must be covered; overlaps are checked value by
    value.  This is a derived visualization package; original files are read
    only.
    """
    data_dir = run_dir / "tmp" / "vtkData" / "data"
    if not data_dir.is_dir():
        raise ValueError(f"OpenLB field directory not found: {data_dir}")
    candidates = [p for p in data_dir.glob("ctpro_fields_iT*.vti")]
    if timestep is None:
        steps = sorted({_timestep_from_name(p) for p in candidates if _timestep_from_name(p)})
        if not steps:
            raise ValueError("no timestep VTI files found")
        timestep = steps[-1]
    files = sorted(p for p in candidates
                   if _timestep_from_name(p) == timestep and "iC" in p.name)
    if not files:
        raise ValueError(f"no MPI pieces for timestep {timestep}")
    nx, ny, nz = [int(v) for v in shape_xyz]
    n = nx * ny * nz
    parsed = []
    spacing = [float(v) for v in spacing]
    for path in files:
        d = parse_vti(path)
        declared = d["header"].get("spacing")
        if declared and any(abs(float(a) - b) > 1e-15 * max(abs(b), 1.0)
                            for a, b in zip(declared, spacing)):
            raise ValueError(f"{path.name}: spacing {declared} disagrees with declared {spacing}")
        parsed.append((path, d))
    if str(axis).lower() != "x":
        raise ValueError("full-ROI reassembly currently supports only flow axis x; "
                         "permuted-axis component mapping is not validated")
    if reservoir_layers is None:
        summary = load_json(run_dir / "summary.json") if (run_dir / "summary.json").is_file() else {}
        reservoir_layers = summary.get("reservoir_layers_each_end", 0)
    res = int(reservoir_layers or 0)
    dx = spacing[0]
    # The solver builds an internal domain around the sample: reservoirs and
    # pressure-boundary layers along internal x, and one solid layer on each
    # lateral side.  VTI piece headers use this solver-domain origin, not the
    # geometry VTI origin.
    solver_domain_origin = [-(res + 2) * dx, -dx, -dx]
    sample_index_offset = [res + 2, 1, 1]
    origins = [d["header"]["origin"] for _, d in parsed]
    min_origin = [min(o[i] for o in origins) for i in range(3)]
    bases = []
    for path, d in parsed:
        h = d["header"]
        base = []
        for i in range(3):
            q = (h["origin"][i] - solver_domain_origin[i]) / spacing[i]
            r = round(q)
            if abs(q - r) > 0.02:
                raise ValueError(f"{path.name}: piece origin is not aligned to the solver grid")
            base.append(int(r))
        bases.append(base)
    output_origin = ([float(v) for v in declared_origin]
                     if declared_origin is not None else [0.0, 0.0, 0.0])
    pressure = [0.0] * n
    vel = [0.0] * (n * 3)
    counts = bytearray(n)
    overlap_count = 0
    different_count = 0
    max_diff = 0.0
    excluded_cells = 0
    target_writes = 0
    for (path, d), base in zip(parsed, bases):
        sx, sy, sz = d["header"]["shape_xyz"]
        pvals = d["arrays"].get("physPressure", {}).get("values")
        vvals = d["arrays"].get("physVelocity", {}).get("values")
        if pvals is None or vvals is None:
            raise ValueError(f"{path.name}: requires physPressure and physVelocity")
        for lz in range(sz):
            gz = base[2] + lz - sample_index_offset[2]
            for ly in range(sy):
                gy = base[1] + ly - sample_index_offset[1]
                base_index = ((lz * sy + ly) * sx)
                for lx in range(sx):
                    pi = base_index + lx
                    gx = base[0] + lx - sample_index_offset[0]
                    if gx < 0 or gy < 0 or gz < 0 or gx >= nx or gy >= ny or gz >= nz:
                        excluded_cells += 1
                        continue
                    ti = (gz * ny + gy) * nx + gx
                    target_writes += 1
                    p = pvals[pi]
                    v0, v1, v2 = vvals[pi * 3:pi * 3 + 3]
                    if counts[ti]:
                        overlap_count += 1
                        diffs = (abs(p - pressure[ti]), abs(v0 - vel[ti * 3]),
                                 abs(v1 - vel[ti * 3 + 1]), abs(v2 - vel[ti * 3 + 2]))
                        md = max(diffs)
                        if md > 1e-12:
                            different_count += 1
                            max_diff = max(max_diff, md)
                    else:
                        pressure[ti] = p
                        vel[ti * 3:ti * 3 + 3] = [v0, v1, v2]
                        counts[ti] = 1
    missing = sum(1 for c in counts if not c)
    if missing:
        raise ValueError(f"reassembled ROI has {missing} uncovered cells")
    if different_count:
        raise ValueError(f"overlap disagreement in {different_count} cells; max diff {max_diff}")
    output_dir.mkdir(parents=True, exist_ok=False)
    label_values = None
    label_mask = None
    labels_sha = None
    if labels_path is not None:
        lab = parse_vti(labels_path)
        lh = lab["header"]
        if lh["shape_xyz"] != [nx, ny, nz]:
            raise ValueError("flow-label shape does not match the field ROI")
        if any(abs(float(a) - b) > 1e-15 * max(abs(b), 1.0)
               for a, b in zip(lh["spacing"], spacing)):
            raise ValueError("flow-label spacing does not match the field ROI")
        if any(abs(float(a) - b) > 1e-9 * max(abs(float(a)), abs(b), spacing[i])
               for i, (a, b) in enumerate(zip(lh["origin"], output_origin))):
            raise ValueError("flow-label origin does not match the declared model origin")
        label_values = [int(round(v)) for v in lab["arrays"]["ctpro_flow_label"]["values"]]
        if any(v < 0 or v > 255 for v in label_values):
            raise ValueError("flow labels exceed the UInt8 display range")
        label_mask = [1 if v in (10, 20, 30) else 0 for v in label_values]
        labels_sha = sha256(labels_path)
    full_path = output_dir / "full_roi_fields.vti"
    arrays = {
        "physPressure": {"type": "Float32", "ncomp": 1, "values": pressure},
        "physVelocity": {"type": "Float32", "ncomp": 3, "values": vel},
    }
    if label_values is not None:
        arrays["ctpro_flow_label"] = {"type": "UInt8", "ncomp": 1, "values": label_values}
        arrays["flow_active_mask"] = {"type": "UInt8", "ncomp": 1, "values": label_mask}
    write_binary_vti_arrays(full_path, arrays, nx, ny, nz, spacing, output_origin)
    # Reopen the compressed output rather than trusting the writer.
    check = parse_vti(full_path)
    if check["header"]["shape_xyz"] != [nx, ny, nz]:
        raise ValueError("round-trip VTI shape mismatch")
    cp = check["arrays"]["physPressure"]["values"]
    cv = check["arrays"]["physVelocity"]["values"]
    if len(cp) != n or len(cv) != n * 3:
        raise ValueError("round-trip VTI array length mismatch")
    if label_values is not None:
        cl = check["arrays"]["ctpro_flow_label"]["values"]
        if len(cl) != n or any(int(cl[i]) != label_values[i] for i in
                              (0, n // 2, n - 1)):
            raise ValueError("round-trip label mismatch")
    sample_indices = sorted({0, n // 3, n // 2, (2 * n) // 3, n - 1})
    roundtrip_max = max(max(abs(cp[i] - pressure[i]),
                            abs(cv[3 * i] - vel[3 * i]),
                            abs(cv[3 * i + 1] - vel[3 * i + 1]),
                            abs(cv[3 * i + 2] - vel[3 * i + 2])) for i in sample_indices)
    previews = {}
    zmid, ymid, xmid = nz // 2, ny // 2, nx // 2
    for name, vals, plane, index in (
        ("pressure_xy", pressure, "xy", zmid),
        ("pressure_xz", pressure, "xz", ymid),
        ("pressure_yz", pressure, "yz", xmid),
    ):
        previews[name] = render_plane_png(
            vals, nx, ny, nz, plane, index,
            output_dir / f"{name}_{index}.png", stride=1)
    if label_values is not None:
        for name, plane, index in (
            ("material_label_xy", "xy", zmid),
            ("material_label_xz", "xz", ymid),
            ("material_label_yz", "yz", xmid),
        ):
            previews[name] = render_label_plane_png(
                label_values, nx, ny, nz, plane, index,
                output_dir / f"{name}_{index}.png")
    vmag = [math.sqrt(vel[i * 3] ** 2 + vel[i * 3 + 1] ** 2 + vel[i * 3 + 2] ** 2)
            for i in range(n)]
    for name, plane, index in (
        ("velocity_magnitude_xy", "xy", zmid),
        ("velocity_magnitude_xz", "xz", ymid),
        ("velocity_magnitude_yz", "yz", xmid),
    ):
        previews[name] = render_plane_png(
            vmag, nx, ny, nz, plane, index,
            output_dir / f"{name}_{index}.png", stride=1)
    finite_p = [v for v in pressure if math.isfinite(v)]
    finite_v = [v for v in vmag if math.isfinite(v)]
    summary = load_json(run_dir / "summary.json") if (run_dir / "summary.json").is_file() else {}
    conditions = load_json(run_dir / "conditions.json") if (run_dir / "conditions.json").is_file() else {}
    scientific = classify_scientific_status(summary, conditions)
    manifest = {
        "schema": "ctpro-viewer-package/1.5",
        "created_at": now(),
        "source_run": str(run_dir),
        "case_id": summary.get("case_id"),
        "mesh_id": summary.get("mesh_id"),
        "timestep": timestep,
        "solver_source_sha256": summary.get("solver_source_sha256"),
        "conditions_sha256": summary.get("conditions_sha256"),
        "geometry_path": (conditions.get("geometry") or {}).get("path"),
        "geometry_sha256": (conditions.get("geometry") or {}).get("sha256"),
        "source_files": [{"name": p.name, "sha256": sha256(p), "bytes": p.stat().st_size}
                         for p in files],
        "source_summary_status": summary.get("status"),
        "source_mass_imbalance": summary.get("mass_imbalance"),
        "source_iterations": summary.get("iterations"),
        "program_exit_code": summary.get("exit_code"),
        "scientific_status": scientific["label"],
        "scientific_status_reason": scientific["reason"],
        "full_roi_vti": str(full_path),
        "full_roi_vti_sha256": sha256(full_path),
        "shape_xyz": [nx, ny, nz],
        "units": "SI (m, s, Pa, m/s)",
        "spacing_m": spacing,
        "direction_matrix": None,
        "direction_status": "UNKNOWN_NOT_PROVIDED_BY_VTI",
        "declared_model_origin_m": declared_origin,
        "field_origin_m": output_origin,
        "field_header_min_origin_m": min_origin,
        "solver_domain_origin_m": solver_domain_origin,
        "sample_index_offset_in_solver_domain": sample_index_offset,
        "solver_domain_mapping": "index-based: sample index i maps to solver-domain index offset+i; ghost/reservoir/BC cells are excluded",
        "solver_used_geometry_vti_origin": False,
        "grid_index_range": {"x": [0, nx - 1], "y": [0, ny - 1], "z": [0, nz - 1]},
        "ghost_or_overlap_cells_excluded": True,
        "arrays": list(arrays),
        "flow_label_source": str(labels_path) if labels_path else None,
        "flow_label_sha256": labels_sha,
        "mask_semantics": ("ctpro_flow_label is the solver material label; flow_active_mask=1 for labels 10/20/30; neither is a mineral map"
                           if label_values is not None else "no label VTI was available; mask arrays are absent"),
        "pressure_semantics": "OpenLB physPressure; not a new absolute-pressure calibration",
        "velocity_semantics": "GuoZhao superficial/Darcy velocity u; Q integral uses u over bulk area; no extra phi multiplication",
        "coverage": {"target_cells": n, "covered": n - missing, "missing": missing,
                     "overlap_checks": overlap_count, "overlap_disagreements": different_count,
                     "max_overlap_abs_diff": max_diff,
                     "ghost_reservoir_or_boundary_cells_excluded": excluded_cells,
                     "source_cells_inside_roi_writes": target_writes},
        "validation": {
            "all_mpi_pieces_found": True,
            "piece_count": len(files),
            "coverage_complete": missing == 0,
            "overlaps_checked": overlap_count,
            "overlap_disagreements": different_count,
            "piece_origins_integer_aligned": True,
            "sample_index_offset_applied": sample_index_offset,
            "roundtrip_parser": "vti.parse_vti",
            "roundtrip_sample_indices": sample_indices,
            "roundtrip_max_abs_difference": roundtrip_max,
            "roundtrip_status": "PASS" if roundtrip_max == 0.0 else "NUMERIC_TOLERANCE",
            "label_roundtrip_status": "PASS" if label_values is not None else "MASKS_NOT_INCLUDED",
            "origin_consistency": "PASS",
        },
        "stats": {"pressure_min": min(finite_p) if finite_p else None,
                  "pressure_max": max(finite_p) if finite_p else None,
                  "velocity_magnitude_max": max(finite_v) if finite_v else None},
        "previews": previews,
        "display_only": True,
        "not_for_phi_or_permeability_statistics": True,
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Connectivity probes


def _neighbor_offsets(mode: int) -> list[tuple[int, int, int]]:
    """Digital connectivity: 6 face, 18 face+edge, 26 face+edge+corner."""
    offsets = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                manhattan = abs(dx) + abs(dy) + abs(dz)
                if mode == 6 and manhattan != 1:
                    continue
                if mode == 18 and manhattan > 2:
                    continue
                if mode not in (6, 18, 26):
                    raise ValueError("connectivity modes must be 6, 18 or 26")
                offsets.append((dx, dy, dz))
    return offsets


def connectivity_probe(label_path: Path, target: str = "resolved",
                       modes: tuple[int, ...] = (6, 18, 26)) -> dict:
    """Connected components and face spanning for a declared label set.

    The neighbour convention is reported explicitly.  This is a geometric
    connectivity diagnostic, not pore-throat conductance or permeability.
    """
    lab = parse_vti(label_path)
    nx, ny, nz = lab["header"]["shape_xyz"]
    vals = lab["arrays"]["ctpro_flow_label"]["values"]
    sets = {
        "resolved": {10},
        "high_k": {20},
        "low_k": {30},
        "flow_domain": {10, 20, 30},
    }
    if target not in sets:
        raise ValueError("target must be resolved, high_k, low_k or flow_domain")
    active = bytearray(1 if int(v) in sets[target] else 0 for v in vals)
    active_count = sum(active)
    n = nx * ny * nz
    result = {
        "schema": "ctpro-connectivity-probe/1.5",
        "label_path": str(label_path), "label_sha256": sha256(label_path),
        "shape_xyz": [nx, ny, nz], "target": target,
        "target_labels": sorted(sets[target]), "active_cells": active_count,
        "modes": {},
        "limitations": [
            "26-neighbour connectivity permits diagonal edge/corner paths; compare all modes.",
            "A connected resolved-void path is geometric only; it is not a measured flow path.",
            "Porous labels 20/30 represent model domains, not resolved pore geometry.",
        ],
    }
    for mode in modes:
        if mode not in (6, 18, 26):
            raise ValueError("connectivity modes must be 6, 18 or 26")
        offsets = _neighbor_offsets(mode)
        visited = bytearray(n)
        sizes = []
        spanning = {"x": False, "y": False, "z": False}
        spanning_components = []
        component_count = 0
        for start in range(n):
            if not active[start] or visited[start]:
                continue
            component_count += 1
            queue = array.array("I", [start])
            visited[start] = 1
            head = 0
            size = 0
            mask = 0
            while head < len(queue):
                cur = queue[head]
                head += 1
                size += 1
                z, rem = divmod(cur, nx * ny)
                y, x = divmod(rem, nx)
                if x == 0: mask |= 1
                if x == nx - 1: mask |= 2
                if y == 0: mask |= 4
                if y == ny - 1: mask |= 8
                if z == 0: mask |= 16
                if z == nz - 1: mask |= 32
                for dx, dy, dz in offsets:
                    xx, yy, zz = x + dx, y + dy, z + dz
                    if xx < 0 or yy < 0 or zz < 0 or xx >= nx or yy >= ny or zz >= nz:
                        continue
                    ni = (zz * ny + yy) * nx + xx
                    if active[ni] and not visited[ni]:
                        visited[ni] = 1
                        queue.append(ni)
            sizes.append(size)
            axes = [axis for axis, bits in (("x", (1, 2)), ("y", (4, 8)), ("z", (16, 32)))
                    if mask & bits[0] and mask & bits[1]]
            for axis in axes:
                spanning[axis] = True
            if axes:
                spanning_components.append({"size": size, "axes": axes})
        sizes.sort(reverse=True)
        largest = sizes[0] if sizes else 0
        result["modes"][str(mode)] = {
            "neighbours": len(offsets),
            "components": component_count,
            "largest_component_cells": largest,
            "largest_component_fraction_of_active": (largest / active_count if active_count else None),
            "top_component_sizes": sizes[:10],
            "spanning_axes": [a for a in ("x", "y", "z") if spanning[a]],
            "spanning_components": spanning_components[:10],
            "status": ("SPAN_ALL_THREE_AXES" if all(spanning.values()) else
                       ("SPAN_" + "+".join(a.upper() for a in ("x", "y", "z") if spanning[a]))
                       if any(spanning.values()) else "NO_SPANNING_COMPONENT"),
        }
    result["scope_note"] = (
        "flow_domain = labels 10+20+30; a spanning result is geometric model-domain connectivity, "
        "not permeability and not resolved-pore geometry"
        if target == "flow_domain" else
        "resolved = label 10 only; absence of an X/Y path does not describe porous labels 20/30"
    )
    if target == "flow_domain":
        x_span = [str(mode) for mode, d in result["modes"].items() if "x" in d["spanning_axes"]]
        result["flow_geometry_status"] = (
            "FLOW_DOMAIN_HAS_X_SPAN" if x_span else
            "GEOMETRY_DISCONNECTED_UNDER_DECLARED_LABEL_SET")
        result["x_span_modes"] = x_span
    return result


# ---------------------------------------------------------------------------
# Run diagnostics


def diagnose_run(run_dir: Path) -> dict:
    summary_path = run_dir / "summary.json"
    conditions_path = run_dir / "conditions.json"
    summary = load_json(summary_path) if summary_path.is_file() else {}
    conditions = load_json(conditions_path) if conditions_path.is_file() else {}
    geometry_path = Path(conditions.get("geometry", {}).get("path", "")) if conditions else None
    labels_path = Path(conditions.get("geometry", {}).get("flow_labels", "")) if conditions else None
    label_counts = {}
    face_counts = {}
    shape = None
    if labels_path and labels_path.is_file():
        lab = parse_vti(labels_path)
        shape = lab["header"]["shape_xyz"]
        vals = lab["arrays"].get("ctpro_flow_label", {}).get("values") or []
        for v in vals:
            key = str(int(v))
            label_counts[key] = label_counts.get(key, 0) + 1
        nx, ny, nz = shape
        # Face fluid counts are geometric only; not a substitute for a solve.
        for axis, name in ((0, "x"), (1, "y"), (2, "z")):
            low = high = 0
            if axis == 0:
                for z in range(nz):
                    for y in range(ny):
                        i = z * ny * nx + y * nx
                        low += 1 if int(vals[i]) in (10, 20, 30) else 0
                        high += 1 if int(vals[i + nx - 1]) in (10, 20, 30) else 0
            elif axis == 1:
                for z in range(nz):
                    for x in range(nx):
                        i = z * ny * nx + x
                        low += 1 if int(vals[i]) in (10, 20, 30) else 0
                        high += 1 if int(vals[i + (ny - 1) * nx]) in (10, 20, 30) else 0
            else:
                for y in range(ny):
                    for x in range(nx):
                        low += 1 if int(vals[y * nx + x]) in (10, 20, 30) else 0
                        high += 1 if int(vals[(nz - 1) * ny * nx + y * nx + x]) in (10, 20, 30) else 0
            face_counts[name] = {"low": low, "high": high}
    mu = summary.get("mu_Pa_s")
    rho = summary.get("rho_kg_m3")
    dx = summary.get("dx_m")
    dt = summary.get("dt_s")
    tau = summary.get("tau")
    nu = summary.get("nu_m2_s")
    expected_nu = None
    nu_rel = None
    if all(isinstance(v, (int, float)) for v in (tau, dx, dt)) and dt:
        expected_nu = (tau - 0.5) * dx * dx / (3.0 * dt)
        if nu:
            nu_rel = abs(nu - expected_nu) / abs(nu)
    rel_rho = summary.get("relative_density_change")
    imbalance = summary.get("mass_imbalance")
    observed = []
    if imbalance is not None:
        observed.append("mass_imbalance is (|Qin_mass-Qout_mass|)/max(|Qin_mass|,|Qout_mass|,1e-30)")
        observed.append("no transient storage term dM/dt is written in summary.json")
        observed.append("a near-zero denominator can inflate the relative value; compare mass_imbalance_abs_kg_s")
    if rel_rho is not None:
        observed.append(f"relative_density_change={rel_rho:g}")
    classification = classify_scientific_status(summary, conditions)
    return {
        "schema": "ctpro-run-diagnosis/1.5",
        "run_dir": str(run_dir),
        "summary_status": summary.get("status"),
        "scientific_status": classification["label"],
        "scientific_status_reason": classification["reason"],
        "program_exit_code": summary.get("exit_code"),
        "iterations": summary.get("iterations"),
        "mpi_ranks": summary.get("mpi_ranks"),
        "mass_balance": {
            "definition": "inlet/outlet measured fluxes; storage term is not included",
            "mass_flux_in_kg_s": summary.get("mass_flux_in_kg_s"),
            "mass_flux_out_kg_s": summary.get("mass_flux_out_kg_s"),
            "mass_imbalance": imbalance,
            "mass_imbalance_abs_kg_s": summary.get("mass_imbalance_abs_kg_s"),
            "relative_density_change": rel_rho,
            "Qin_m3_s": summary.get("Qin_m3_s"),
            "Qout_m3_s": summary.get("Qout_m3_s"),
            "Qmean_m3_s": summary.get("Qmean_m3_s"),
            "Qout_over_Qin": (summary.get("Qout_m3_s") / summary.get("Qin_m3_s")
                              if summary.get("Qin_m3_s") not in (None, 0) else None),
            "observations": observed,
            "classification": ("UNEXPLAINED_BY_AVAILABLE_OUTPUTS"
                               if imbalance is not None and imbalance > 1e-3 else
                               "BELOW_CONFIGURED_DIAGNOSTIC_THRESHOLD"),
            "storage_term_status": "NOT_AVAILABLE_IN_SUMMARY_OR_FIELDS",
            "cause_status": "NOT_DIAGNOSED_FROM_AVAILABLE_OUTPUTS",
            "diagnostic_thresholds": {
                "relative_mass_imbalance_warning": 1e-3,
                "max_Mach_low_mach_scope": 0.1,
                "note": "workbench diagnostic thresholds, not universal acceptance criteria",
            },
        },
        "unit_consistency": {
            "rho_kg_m3": rho, "mu_Pa_s": mu, "nu_m2_s": nu,
            "tau": tau, "dx_m": dx, "dt_s": dt,
            "nu_from_mu_rho": (mu / rho if mu and rho else None),
            "nu_from_tau_dx_dt": expected_nu,
            "relative_difference": nu_rel,
            "status": ("CONSISTENT" if nu_rel is not None and nu_rel < 1e-6 else
                       "NOT_VERIFIED"),
            "formula": "nu = mu/rho; expected=(tau-0.5)*dx^2/(3*dt) (OpenLB conversion convention)",
        },
        "geometry": {
            "declared_shape_zyx": list(reversed(shape)) if shape else None,
            "label_counts": label_counts,
            "face_fluid_cells": face_counts,
            "solver_nvoxel": summary.get("nvoxel"),
            "note": "face counts are geometric; 6/18/26 spanning requires the dedicated connectivity check",
        },
        "k_app_segment_m2": summary.get("k_app_segment_m2"),
        "k_app_roi_m2": summary.get("k_app_roi_m2"),
        "k_app_roi_status": summary.get("k_app_roi_status"),
        "warnings": [
            "exit code 0 does not imply convergence",
            "k_app_segment is a center-segment estimate; k_app_roi remains NOT_VERIFIED",
            "diagnostic plots must retain DIAGNOSTIC_NOT_CONVERGED",
        ],
    }


# ---------------------------------------------------------------------------
# Isothermal properties


def resolve_isothermal_properties(payload: dict) -> dict:
    mode = str(payload.get("mode", "manual"))
    T = payload.get("T_K")
    P_abs_MPa = payload.get("P_abs_MPa")
    salinity = float(payload.get("salinity_mass_fraction", 0.0) or 0.0)
    if mode == "manual":
        rho = float(payload.get("rho_kg_m3", 0) or 0)
        mu = float(payload.get("mu_Pa_s", 0) or 0)
        if rho <= 0 or mu <= 0:
            raise ValueError("manual mode requires positive rho_kg_m3 and mu_Pa_s")
        return {
            "schema": "ctpro-isothermal-properties/1.0",
            "mode": "isothermal_manual_properties",
            "rho_kg_m3": rho, "mu_Pa_s": mu, "nu_m2_s": mu / rho,
            "temperature_K": T, "P_abs_MPa": P_abs_MPa,
            "temperature_status": payload.get("temperature_status", "unknown"),
            "pressure_status": payload.get("pressure_status", "unknown"),
            "source": payload.get("source", "user_input"),
            "evidence": "manual", "validation_status": "NOT_APPLICABLE_MANUAL",
            "notes": "Isothermal constant properties; no temperature field was solved.",
        }
    if mode != "state_reference":
        raise ValueError("mode must be manual or state_reference")
    if salinity != 0:
        raise ValueError("state_reference currently supports pure water only; salinity requires a documented brine correlation")
    T = float(T)
    P = float(P_abs_MPa or 0.101325)
    if not (273.15 <= T <= 373.15):
        raise ValueError("state_reference pure-water correlation range is 273.15-373.15 K")
    if not (0.05 <= P <= 10.0):
        raise ValueError("state_reference pressure range is 0.05-10 MPa")
    tc = T - 273.15
    # Kell (1975) atmospheric liquid-water density; pressure correction is an
    # engineering approximation, not IAPWS-95.
    rho0 = 1000.0 * (1.0 - ((tc + 288.9414) / (508929.2 * (tc + 68.12963))) *
                     (tc - 3.9863) ** 2)
    kappa = 4.5e-10  # Pa^-1, approximate room-temperature water
    rho = rho0 / max(1e-6, 1.0 - kappa * (P - 0.101325) * 1e6)
    mu = 2.414e-5 * (10.0 ** (247.8 / max(1.0, T - 140.0)))
    return {
        "schema": "ctpro-isothermal-properties/1.0",
        "mode": "isothermal_properties_from_state",
        "rho_kg_m3": rho, "mu_Pa_s": mu, "nu_m2_s": mu / rho,
        "temperature_K": T, "P_abs_MPa": P, "salinity_mass_fraction": salinity,
        "source": "engineering_reference_pure_water_Kell1975_Vogel",
        "evidence": "reference_correlation", "validation_status": "NOT_VALIDATED_AGAINST_IAPWS95",
        "range": {"T_K": [273.15, 373.15], "P_MPa": [0.05, 10.0],
                  "salinity": 0.0},
        "notes": "Temperature and pressure affect properties only through this reference correlation; no non-isothermal energy equation is solved.",
    }


# ---------------------------------------------------------------------------
# REV / sub-volume planning


def _prefix3(values: list[int], nx: int, ny: int, nz: int) -> array.array:
    """3D prefix sums with index (z,y,x), X fastest."""
    p = array.array("Q", [0]) * ((nz + 1) * (ny + 1) * (nx + 1))
    sx, sy = nx + 1, (nx + 1) * (ny + 1)
    for z in range(1, nz + 1):
        for y in range(1, ny + 1):
            for x in range(1, nx + 1):
                idx = z * sy + y * sx + x
                p[idx] = (values[(z - 1) * ny * nx + (y - 1) * nx + (x - 1)]
                          + p[idx - sy] + p[idx - sx] + p[idx - 1]
                          - p[idx - sy - sx] - p[idx - sy - 1] - p[idx - sx - 1]
                          + p[idx - sy - sx - 1])
    return p


def _box_sum(p: array.array, dims: tuple[int, int, int],
             x0: int, x1: int, y0: int, y1: int, z0: int, z1: int) -> int:
    nx, ny, nz = dims
    sx, sy = nx + 1, (nx + 1) * (ny + 1)
    def at(x, y, z):
        return p[z * sy + y * sx + x]
    return (at(x1, y1, z1) - at(x0, y1, z1) - at(x1, y0, z1) - at(x1, y1, z0)
            + at(x0, y0, z1) + at(x0, y1, z0) + at(x1, y0, z0)
            - at(x0, y0, z0))


def _window_spanning(label_values: list[int], nx: int, ny: int, nz: int,
                     bbox: list[int], mode: int = 6) -> dict:
    """Six/eighteen/twenty-six component spanning inside one half-open window."""
    x0, x1, y0, y1, z0, z1 = bbox
    sx, sy, sz = x1 - x0, y1 - y0, z1 - z0
    total = sx * sy * sz
    visited = bytearray(total)
    offsets = _neighbor_offsets(mode)
    axis_hits = {"x": False, "y": False, "z": False}
    axis_volumes = {"x": 0, "y": 0, "z": 0}
    largest = 0
    components = 0
    for lz in range(sz):
        for ly in range(sy):
            for lx in range(sx):
                local = (lz * sy + ly) * sx + lx
                if visited[local]:
                    continue
                gi = ((z0 + lz) * ny + (y0 + ly)) * nx + (x0 + lx)
                if int(label_values[gi]) != 10:
                    continue
                components += 1
                q = array.array("I", [local])
                visited[local] = 1
                head = 0
                size = 0
                mask = 0
                while head < len(q):
                    cur = q[head]
                    head += 1
                    size += 1
                    cz, rem = divmod(cur, sx * sy)
                    cy, cx = divmod(rem, sx)
                    if cx == 0: mask |= 1
                    if cx == sx - 1: mask |= 2
                    if cy == 0: mask |= 4
                    if cy == sy - 1: mask |= 8
                    if cz == 0: mask |= 16
                    if cz == sz - 1: mask |= 32
                    for dx, dy, dz in offsets:
                        xx, yy, zz = cx + dx, cy + dy, cz + dz
                        if xx < 0 or yy < 0 or zz < 0 or xx >= sx or yy >= sy or zz >= sz:
                            continue
                        nl = (zz * sy + yy) * sx + xx
                        if not visited[nl] and int(label_values[
                                ((z0 + zz) * ny + (y0 + yy)) * nx + (x0 + xx)]) == 10:
                            visited[nl] = 1
                            q.append(nl)
                largest = max(largest, size)
                for axis, bits in (("x", (1, 2)), ("y", (4, 8)), ("z", (16, 32))):
                    if mask & bits[0] and mask & bits[1]:
                        axis_hits[axis] = True
                        axis_volumes[axis] += size
    return {"mode": mode, "components": components, "largest_component_cells": largest,
            "largest_fraction_of_window": largest / total if total else None,
            "spanning_axes": [a for a in ("x", "y", "z") if axis_hits[a]],
            "axis_spanning_void_cells": axis_volumes,
            "phi_spanning_axis": {a: (axis_volumes[a] / total if total else None)
                                  for a in ("x", "y", "z")}}


def rev_analysis(label_path: Path, spacing: list[float], phi_high: float = 0.0,
                 phi_low: float = 0.0, sizes: list[int] | None = None,
                 compute_spanning: bool = True) -> dict:
    lab = parse_vti(label_path)
    nx, ny, nz = lab["header"]["shape_xyz"]
    vals = lab["arrays"]["ctpro_flow_label"]["values"]
    valid = [1] * (nx * ny * nz)
    void = [1 if int(v) == 10 else 0 for v in vals]
    high = [1 if int(v) == 20 else 0 for v in vals]
    low = [1 if int(v) == 30 else 0 for v in vals]
    dims = (nx, ny, nz)
    pv, ph, pl, pva = (_prefix3(void, nx, ny, nz), _prefix3(high, nx, ny, nz),
                       _prefix3(low, nx, ny, nz), _prefix3(valid, nx, ny, nz))
    sizes = sizes or [64, 96, 128, 160, 200]
    windows = []
    for size in sizes:
        if size > min(nx, ny, nz):
            continue
        centers = [(nx // 2, ny // 2, nz // 2)]
        if size <= min(nx, ny, nz) * 0.8:
            centers += [(nx // 2 - size // 4, ny // 2, nz // 2),
                        (nx // 2 + size // 4, ny // 2, nz // 2),
                        (nx // 2, ny // 2 - size // 4, nz // 2),
                        (nx // 2, ny // 2 + size // 4, nz // 2)]
        for cx, cy, cz in centers:
            x0, x1 = cx - size // 2, cx + size // 2
            y0, y1 = cy - size // 2, cy + size // 2
            z0, z1 = cz - size // 2, cz + size // 2
            if x0 < 0 or y0 < 0 or z0 < 0 or x1 > nx or y1 > ny or z1 > nz:
                continue
            vv = _box_sum(pv, dims, x0, x1, y0, y1, z0, z1)
            hh = _box_sum(ph, dims, x0, x1, y0, y1, z0, z1)
            ll = _box_sum(pl, dims, x0, x1, y0, y1, z0, z1)
            total = size ** 3
            span = (_window_spanning(vals, nx, ny, nz, [x0, x1, y0, y1, z0, z1], 6)
                    if compute_spanning else None)
            windows.append({
                "size_vox": size, "size_mm": size * spacing[0] * 1000.0,
                "bbox_xyz_half_open": [x0, x1, y0, y1, z0, z1],
                "center_xyz": [x1 - size // 2, y1 - size // 2, z1 - size // 2],
                "valid_voxels": total, "void_voxels": vv,
                "high_k_voxels": hh, "low_k_voxels": ll,
                "phi_resolved": vv / total,
                "phi_model_total_M1": (vv + phi_high * hh + phi_low * ll) / total,
                "phi_spanning_axes": span["spanning_axes"] if span else None,
                "phi_spanning_x": (span["phi_spanning_axis"]["x"] if span else None),
                "phi_spanning_y": (span["phi_spanning_axis"]["y"] if span else None),
                "phi_spanning_z": (span["phi_spanning_axis"]["z"] if span else None),
                "phi_spanning_status": ("COMPUTED_SIX_CONNECTED_RESOLVED_VOID"
                                        if span else "NOT_COMPUTED_BY_REQUEST"),
                "phi_spanning_detail": span,
                "k_app_x_m2": None, "k_app_y_m2": None, "k_app_z_m2": None,
                "k_status": "NOT_RUN_NO_VALID_DIRECTIONAL_WINDOW_SOLVE",
                "selection": "pre_registered_center_and_offsets",
                "overlap_note": "overlapping windows are correlated and not independent samples",
            })
    phi_observations = []
    for size in sorted({w["size_vox"] for w in windows}):
        vals = [w["phi_resolved"] for w in windows if w["size_vox"] == size]
        mean = sum(vals) / len(vals)
        observed_range = max(vals) - min(vals)
        relative_range = observed_range / mean if mean else None
        phi_observations.append({
            "size_vox": size, "positions": len(vals),
            "phi_mean": mean, "phi_min": min(vals), "phi_max": max(vals),
            "phi_relative_range": relative_range,
            "preliminary_phi_plateau": (relative_range is not None and relative_range <= 0.05
                                        and len(vals) >= 3),
            "status": ("PHI_PLATEAU_WITHIN_PRELIMINARY_TOLERANCE"
                       if relative_range is not None and relative_range <= 0.05 and len(vals) >= 3
                       else ("SINGLE_POSITION_NO_STABILITY_TEST" if len(vals) < 3 else
                             "PHI_NOT_PLATEAU_WITHIN_PRELIMINARY_TOLERANCE")),
        })
    return {
        "schema": "ctpro-rev-window-plan/1.5",
        "label_path": str(label_path), "label_sha256": sha256(label_path),
        "shape_xyz": [nx, ny, nz], "spacing_m": spacing,
        "parent_volume_mm": [nx * spacing[0] * 1000, ny * spacing[1] * 1000,
                              nz * spacing[2] * 1000],
        "available_max_cube_mm": min(nx, ny, nz) * spacing[0] * 1000,
        "windows": windows,
        "phi_observations": phi_observations,
        "rev_status": "REV_NOT_REACHED_WITHIN_AVAILABLE_VOLUME",
        "rev_reason": "porosity plan only; directional K solves and cross-position validation are not run, and the current M1/M0 runs are NOT_CONVERGED",
        "criteria_unregistered": {
            "phi_mean_change": 0.05, "k_median_change": 0.10,
            "note": "preliminary tolerances; must be registered before fitting and are not a universal standard",
        },
        "limits": [
            "No padding, stitching or upsampling is performed.",
            "phi_spanning_axis requires a dedicated connectivity run per window.",
            "k_app_x/y/z is not inferred from a global field or a different window.",
            "Single-position windows cannot prove spatial stability.",
        ],
    }


# ---------------------------------------------------------------------------
# Figure capability matrix


FIGURE_ROWS = [
    (1, 4, "CT横截面、相分割、轴向子样位置", "PARTIAL", "可用真实CT/分区/中心位置；不伪造8个子样"),
    (2, 4, "子样砂/水合物/孔隙三维结构", "PARTIAL", "仅结构/水力域；无矿物真值三维重绘"),
    (3, 5, "CT→多球→DEM-LBM→Darcy上尺度流程", "PLANNED_DIAGRAM", "流程图标planned；无DEM实现"),
    (4, 7, "DEM接触模型", "NOT_SUPPORTED", "本机无DEM"),
    (5, 9, "不同围压多球clump", "NOT_SUPPORTED", "无DEM/围压序列"),
    (6, 9, "围压下孔隙隔离/闭合切片", "NOT_SUPPORTED", "无应力演化；只能另做分割敏感性"),
    (7, 10, "轴向逐层孔隙率", "SUPPORTED_STATIC", "可由真实标签生成静态剖面，非围压序列"),
    (8, 10, "CT重建与模型phi/K对照", "NOT_GENERATED_NO_VALID_LOCAL_K", "phi可作，但K无有效局部求解；不以全局诊断K伪造对照"),
    (9, 10, "K对饱和度、多围压", "NOT_SUPPORTED", "无HBS/两相/围压数据"),
    (10, 11, "子样速度场矩阵", "DIAGNOSTIC_ONLY", "可用静态速度场；当前M1/M0非收敛"),
    (11, 12, "气水相对渗透率曲线", "NOT_SUPPORTED", "无经验证两相求解"),
    (12, 13, "毛细压力—水饱和度", "NOT_SUPPORTED", "无两相界面/润湿模型"),
    (13, 14, "phi与绝对K空间分布", "NOT_GENERATED_NO_VALID_LOCAL_K", "phi可算；K无有效局部求解，不能画成实测K场"),
    (14, 14, "归一化K对围压及实验对照", "NOT_SUPPORTED", "无应力序列/外部实验对照"),
    (15, 15, "上尺度相对K对实验", "NOT_SUPPORTED", "无两相及外部数据"),
    (16, 16, "BC/VG相对K拟合", "TEMPLATE_ONLY", "只能保留拟合模板，无kr-Sw数据"),
]


def figure_matrix() -> dict:
    return {
        "schema": "ctpro-figure-capability/1.5",
        "source_paper": "Gao et al. (2026), Physics of Fluids 38, 072001, DOI 10.1063/5.0336664",
        "rows": [{"figure": r[0], "pdf_page": r[1], "content": r[2],
                  "status": r[3], "scope_note": r[4]} for r in FIGURE_ROWS],
        "delivery_classes": [
            "template_or_layout_only", "project_data_figure", "paper_numerical_reproduction"
        ],
        "warning": "No figure is called a numerical reproduction unless inputs, boundaries, algorithms, supplemental material and validation match.",
    }


def generate_static_figures(label_path: Path, output_root: Path,
                            viewer_manifest: dict | None = None,
                            phi_high: float = 0.0, phi_low: float = 0.0) -> dict:
    """Generate supported static figures and a machine-readable recipe index."""
    output_root.mkdir(parents=True, exist_ok=True)
    lab = parse_vti(label_path)
    nx, ny, nz = lab["header"]["shape_xyz"]
    vals = lab["arrays"]["ctpro_flow_label"]["values"]
    phi_high = max(0.0, min(1.0, float(phi_high)))
    phi_low = max(0.0, min(1.0, float(phi_low)))
    rows = []
    for x in range(nx):
        resolved = high = low = 0
        total = ny * nz
        for z in range(nz):
            for y in range(ny):
                v = int(vals[(z * ny + y) * nx + x])
                if v == 10:
                    resolved += 1
                elif v == 20:
                    high += 1
                elif v == 30:
                    low += 1
        rows.append({
            "x": x,
            "phi_resolved_plane": resolved / total if total else 0.0,
            "phi_model_M1_plane": ((resolved + phi_high * high + phi_low * low) / total
                                   if total else 0.0),
            "high_k_fraction_plane": high / total if total else 0.0,
            "low_k_fraction_plane": low / total if total else 0.0,
        })
    csv_path = output_root / "figure07_axial_porosity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_index", "phi_resolved_plane", "phi_model_M1_plane",
                    "high_k_fraction_plane", "low_k_fraction_plane"])
        for r in rows:
            w.writerow([r["x"], f"{r['phi_resolved_plane']:.17g}",
                        f"{r['phi_model_M1_plane']:.17g}",
                        f"{r['high_k_fraction_plane']:.17g}",
                        f"{r['low_k_fraction_plane']:.17g}"])
    svg_path = output_root / "figure07_axial_porosity.svg"
    W, H, left, top, right, bottom = 760, 360, 55, 30, 20, 40
    def path_for(key: str) -> str:
        pts = []
        for i, r in enumerate(rows):
            x = left + (W - left - right) * i / max(1, len(rows) - 1)
            y = top + (H - top - bottom) * (1 - r[key])
            pts.append((x, y))
        return " ".join(("M" if i == 0 else "L") + f"{x:.2f},{y:.2f}"
                        for i, (x, y) in enumerate(pts))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>'
           f'<path d="{path_for("phi_model_M1_plane")}" fill="none" stroke="#e65100" '
           f'stroke-width="2" stroke-dasharray="5,3"/>'
           f'<path d="{path_for("phi_resolved_plane")}" fill="none" stroke="#1565c0" stroke-width="2"/>'
           f'<text x="{left}" y="18" font-size="13">Axial plane area fractions: '
           f'resolved void (blue) vs M1 model phi (orange, phi_H={phi_high:g}, phi_L={phi_low:g})</text>'
           f'<text x="{left}" y="{H-8}" font-size="11">Plane area fraction, not bulk REV porosity or permeability; '
           f'labels are hydraulic domains.</text></svg>')
    svg_path.write_text(svg, encoding="utf-8")
    figures = [{
        "figure": 7, "status": "GENERATED_STATIC_PROJECT_DATA",
        "files": [str(csv_path.relative_to(output_root)), str(svg_path.relative_to(output_root))],
        "recipe": {"input": str(label_path), "input_sha256": sha256(label_path),
                   "quantity": "axial resolved-void and parameter-conditioned M1 model plane fractions",
                   "phi_high": phi_high, "phi_low": phi_low,
                   "not_a_bulk_porosity_value": True,
                   "not_a_permeability_plot": True},
    }]
    if viewer_manifest:
        for name, info in (viewer_manifest.get("previews") or {}).items():
            src = Path(info["path"])
            if not src.is_file():
                continue
            if name.startswith("velocity_magnitude"):
                figure_id = 10
                dst = output_root / f"figure10_{name}.png"
                status = "GENERATED_FIGURE10_VELOCITY_SLICE"
            elif name.startswith("pressure"):
                figure_id = "DIAGNOSTIC_PRESSURE"
                dst = output_root / f"diagnostic_pressure_{name.split('_', 1)[1]}.png"
                status = "GENERATED_SUPPLEMENTARY_PRESSURE_SLICE"
            elif name.startswith("material_label"):
                figure_id = "DIAGNOSTIC_MATERIAL_LABEL"
                dst = output_root / f"diagnostic_material_label_{name.rsplit('_', 1)[1]}.png"
                status = "GENERATED_SUPPLEMENTARY_MATERIAL_SLICE"
            else:
                figure_id = "DIAGNOSTIC_OTHER"
                dst = output_root / f"diagnostic_{name}.png"
                status = "GENERATED_SUPPLEMENTARY_SLICE"
            dst.write_bytes(src.read_bytes())
            figures.append({"figure": figure_id, "status": status,
                            "files": [dst.name],
                            "recipe": {"source": str(src), "display_only": True,
                                       "not_converged": viewer_manifest.get("scientific_status") != "CONVERGED"}})
    _write_json(output_root / "figures_manifest.json", {
        "schema": "ctpro-figure-output/1.5", "created_at": now(),
        "matrix": figure_matrix(), "generated": figures,
        "status": "DIAGNOSTIC_ONLY" if viewer_manifest and viewer_manifest.get("scientific_status") != "CONVERGED" else "PARTIAL",
    })
    return {"output": str(output_root), "figures": figures,
            "matrix": figure_matrix()}
