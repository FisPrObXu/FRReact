"""Structure-only A package validation and B-side label generation.

The A package is deliberately treated as measured structure data: no flow
labels, phi/K or OpenLB material IDs are assumed to exist.  This module verifies
the package contract, compares RAW arrays with the exported VTI numerically,
and later builds B flow labels only from an explicit reviewed interpretation.
"""
from __future__ import annotations

import array
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from project_results.label_layers import json_label, label_path, valid_label_key
from vti import parse_vti, write_binary_vti, write_label_vti

FLOW_MODELS = ("RESOLVED_VOID", "HIGH_K_POROUS", "LOW_K_POROUS",
               "IMPERMEABLE_SOLID", "UNCERTAIN")
FLOW_CODE = {
    "RESOLVED_VOID": 10,
    "HIGH_K_POROUS": 20,
    "LOW_K_POROUS": 30,
    "IMPERMEABLE_SOLID": 40,
    "UNCERTAIN": 50,
}
CODE_NAME = {10: "RESOLVED_VOID", 20: "HIGH_K_POROUS", 30: "LOW_K_POROUS",
             40: "IMPERMEABLE_SOLID", 50: "UNCERTAIN"}
HYDRAULIC_DOMAIN_LABELS = "arrays/hydraulic_domain_labels.uint8.raw"
HYDRAULIC_DOMAIN_PROVENANCE = "arrays/hydraulic_domain_provenance.uint8.raw"
HYDRAULIC_DOMAIN_MAPPING = "hydraulic_domain_mapping.json"
HYDRAULIC_DOMAIN_NAMES = {
    0: "OUTSIDE_OR_UNASSIGNED",
    1: "RESOLVED_VOID",
    2: "HIGH_K_POROUS",
    3: "LOW_K_POROUS",
    4: "IMPERMEABLE_SOLID",
    5: "UNCERTAIN",
}
HYDRAULIC_TO_FLOW = {0: 40, 1: 10, 2: 20, 3: 30, 4: 40, 5: 50}
DTYPE = {
    "uint8": {"typecode": "B", "bytes": 1, "vti": "UInt8"},
    "uint16": {"typecode": "H", "bytes": 2, "vti": "UInt16"},
    "uint32": {"typecode": "I", "bytes": 4, "vti": "UInt32"},
    "uint64": {"typecode": "Q", "bytes": 8, "vti": "UInt64"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_manifest(package_root: Path) -> dict | None:
    path = package_root / "manifest.json"
    if not path.is_file():
        return None
    manifest = read_json(path)
    if manifest.get("package_kind") != "structure_data_package":
        return None
    return manifest


def _safe_rel(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        raise ValueError(f"package path escapes package root: {rel}")
    if not p.is_file():
        raise ValueError(f"package file missing: {rel}")
    return p


def _dtype_spec(dtype: str) -> dict:
    key = str(dtype or "").strip().lower().replace("unsigned ", "u")
    aliases = {"u8": "uint8", "u16": "uint16", "u32": "uint32", "u64": "uint64",
               "unsigned_char": "uint8"}
    key = aliases.get(key, key)
    if key not in DTYPE:
        raise ValueError(f"unsupported RAW dtype: {dtype}")
    return DTYPE[key]


def _raw_values(path: Path, dtype: str) -> list[int]:
    spec = _dtype_spec(dtype)
    data = path.read_bytes()
    values = array.array(spec["typecode"], data)
    if values.itemsize > 1 and sys.byteorder != "little":
        values.byteswap()
    return values.tolist()


def _numeric_hash(values: list[int | float], dtype: str) -> str:
    spec = _dtype_spec(dtype)
    def integers():
        for value in values:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError("fractional or nonfinite VTI value in an unsigned RAW layer")
            yield int(value)
    arr = array.array(spec["typecode"], integers())
    if arr.itemsize > 1 and sys.byteorder != "little":
        arr.byteswap()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _counter(values) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(Counter(int(v) for v in values).items())}


def _source_class_ids(value) -> list:
    """Normalize A's source_attenuation_classes (ids or objects) for display."""
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for item in value:
        if isinstance(item, dict):
            item = item.get("phase_id", item.get("class_id", item.get("id")))
        if item is not None:
            out.append(json_label(item) if valid_label_key(str(item)) else item)
    return out


def _hydraulic_domain_confirmed(domain: dict) -> bool:
    """A may use assigned/manual_confirmed or confirmed variants."""
    if int(domain.get("voxel_count", 0) or 0) == 0:
        return True
    if int(domain.get("hydraulic_domain_id", 0) or 0) == 0:
        return True
    status = str(domain.get("mapping_status", "")).strip().upper()
    provenance = str(domain.get("label_provenance", "")).strip().lower()
    return status in ("ASSIGNED", "CONFIRMED", "AUTO_CONFIRMED", "MANUAL_CONFIRMED") \
        or provenance in ("manual_confirmed", "auto_confirmed", "confirmed")


def _hydraulic_mapping(package_root: Path) -> dict:
    path = package_root / HYDRAULIC_DOMAIN_MAPPING
    if not path.is_file():
        return {"present": False, "status": "MAPPING_NOT_PROVIDED",
                "path": HYDRAULIC_DOMAIN_MAPPING, "domains": [], "errors": []}
    try:
        raw = read_json(path)
    except Exception as exc:
        return {"present": True, "status": "INVALID", "path": HYDRAULIC_DOMAIN_MAPPING,
                "domains": [], "errors": [f"invalid JSON: {exc}"]}
    domains = raw.get("domains") or raw.get("hydraulic_domains") or raw.get("mapping") or raw
    if isinstance(domains, dict):
        domains = [{"hydraulic_domain_id": k, **v} if isinstance(v, dict) else v
                   for k, v in domains.items()]
    if not isinstance(domains, list):
        return {"present": True, "status": "INVALID", "path": HYDRAULIC_DOMAIN_MAPPING,
                "domains": [], "errors": ["domains must be a list or object"]}
    required = ("hydraulic_domain_id", "domain_name", "source_attenuation_classes",
                "voxel_count", "volume_fraction", "mapping_status", "evidence_type",
                "evidence_source", "spatial_scale", "label_provenance")
    errors = []
    normalized = []
    for i, d in enumerate(domains):
        if not isinstance(d, dict):
            errors.append(f"domain[{i}] is not an object")
            continue
        missing = [k for k in required if k not in d]
        if missing:
            errors.append(f"domain[{i}] missing {missing}")
        key = str(d.get("hydraulic_domain_id"))
        did = int(key) if valid_label_key(key) else None
        if did is None:
            errors.append(f"domain[{i}] invalid hydraulic_domain_id")
        normalized.append({
            "hydraulic_domain_id": json_label(did) if did is not None else None,
            "domain_name": d.get("domain_name") or HYDRAULIC_DOMAIN_NAMES.get(did),
            "source_attenuation_classes": _source_class_ids(d.get("source_attenuation_classes", [])),
            "source_attenuation_classes_raw": d.get("source_attenuation_classes", []),
            "voxel_count": int(d.get("voxel_count", 0) or 0),
            "volume_fraction": float(d.get("volume_fraction", 0.0) or 0.0),
            "mapping_status": str(d.get("mapping_status", "REQUIRES_REVIEW")),
            "evidence_type": d.get("evidence_type"),
            "evidence_source": d.get("evidence_source"),
            "spatial_scale": d.get("spatial_scale"),
            "label_provenance": d.get("label_provenance"),
            "notes": d.get("notes", ""),
        })
    return {
        "present": True,
        "status": "PROVIDED" if not errors else "INVALID",
        "path": HYDRAULIC_DOMAIN_MAPPING,
        "domains": normalized,
        "assignments": raw.get("assignments", []) if isinstance(raw, dict) else [],
        "label_encoding": raw.get("label_encoding") if isinstance(raw, dict) else None,
        "evidence_boundary": raw.get("evidence_boundary") if isinstance(raw, dict) else None,
        "errors": errors,
        "schema_version": raw.get("schema_version") if isinstance(raw, dict) else None,
    }


def derive_raw_geometry(package_root, output):
    """Create a B-owned VTI only for packages that supply geometry as RAW."""
    import math
    import numpy as np
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkIOXML import vtkXMLImageDataWriter

    manifest = find_manifest(package_root)
    if manifest is None or (package_root / "geometry.vti").exists():
        raise ValueError("RAW conversion requires a structure-only input without A geometry")
    contract = manifest.get("array_contract", {})
    if "geometry.vti" in contract or any(
            (row.get("path") if isinstance(row, dict) else row) == "geometry.vti"
            for row in manifest.get("files", ())):
        raise ValueError("A manifest declares geometry.vti but it is missing")
    shape = manifest.get("shape_zyx") or []
    coords = manifest.get("physical_coordinates") or {}
    spacing, origin = coords.get("spacing_m_xyz") or [], coords.get("origin_m_xyz") or []
    if (len(shape)!=3 or any(type(v) is not int or v<=0 for v in shape)
            or coords.get("axis_order")!="ZYX" or len(spacing)!=3 or len(origin)!=3
            or not all(math.isfinite(v) for v in [*spacing,*origin]) or min(spacing)<=0):
        raise ValueError("RAW-only import needs complete XYZ geometry and ZYX order")
    count = math.prod(shape)
    image = vtkImageData()
    image.SetDimensions(*shape[::-1])
    image.SetSpacing(*spacing)
    image.SetOrigin(*origin)
    direction = coords.get("direction")
    if direction is not None:
        direction = np.asarray(direction,float)
        if direction.shape!=(3,3) or not np.isfinite(direction).all():
            raise ValueError("Malformed RAW-only coordinate direction")
        image.SetDirectionMatrix(direction.ravel())
    inputs=[]
    for rel, info in contract.items():
        path=_safe_rel(package_root,rel)
        dtype=np.dtype("<u"+str(_dtype_spec(info["dtype"])["bytes"]))
        data=np.memmap(path,mode="r",dtype=dtype)
        if data.size!=count or path.stat().st_size!=info["bytes"] or sha256(path)!=info["sha256"]:
            raise ValueError(f"Invalid RAW layer {rel}")
        vtk=numpy_to_vtk(data,deep=False)
        vtk.SetName(Path(rel).name.split(".")[0])
        image.GetPointData().AddArray(vtk)
        inputs.append(data)
    output.parent.mkdir(parents=True,exist_ok=True)
    writer=vtkXMLImageDataWriter()
    writer.SetFileName(str(output))
    writer.SetInputData(image)
    writer.SetDataModeToBinary()
    if writer.Write()!=1:
        raise OSError("Could not write B geometry derived from A RAW")


def validate_structure_package(package_root: Path, *, derived_geometry=None) -> dict:
    """Validate a structure package and return an audit summary.

    All paths are relative to the package. The function reads arrays but never
    modifies them.
    """
    package_root = package_root.resolve()
    manifest = find_manifest(package_root)
    if manifest is None:
        raise ValueError("not a structure_data_package (manifest.json package_kind)")
    metadata = read_json(package_root / "metadata.json")
    roi_file = read_json(package_root / "roi.json")
    segmentation = read_json(package_root / "segmentation.json")
    evidence = read_json(package_root / "evidence.json")
    verification = read_json(package_root / "verification.json")
    connectivity = read_json(package_root / "connectivity_report.json") \
        if (package_root / "connectivity_report.json").is_file() else {}
    shape_zyx = [int(v) for v in manifest.get("shape_zyx", metadata.get("shape_zyx", []))]
    if len(shape_zyx) != 3 or min(shape_zyx) <= 0:
        raise ValueError("manifest/metadata shape_zyx is missing or invalid")
    nz, ny, nx = shape_zyx
    total = nx * ny * nz
    geom_path = derived_geometry if derived_geometry is not None else _safe_rel(package_root, "geometry.vti")
    parsed = parse_vti(geom_path)
    header = parsed["header"]
    expected_xyz = [nx, ny, nz]
    if header["shape_xyz"] != expected_xyz:
        raise ValueError(f"geometry shape {header['shape_xyz']} != manifest {expected_xyz}")
    spacing = [float(v) for v in manifest.get("spacing_m_xyz", metadata.get("physical_coordinates", {}).get("spacing_m_xyz", header["spacing"]))]
    origin = [float(v) for v in manifest.get("physical_coordinates", {}).get("origin_m_xyz", header["origin"])]
    for i in range(3):
        if abs(float(header["spacing"][i]) - spacing[i]) > 1e-12 * max(1.0, abs(spacing[i])):
            raise ValueError(f"geometry spacing[{i}] conflicts with manifest")
        if abs(float(header["origin"][i]) - origin[i]) > 1e-12 * max(1.0, abs(origin[i])):
            raise ValueError(f"geometry origin[{i}] conflicts with manifest")
    contract = metadata.get("array_contract", {})
    if not isinstance(contract, dict) or not contract:
        contract = manifest.get("array_contract", {})
    arrays: dict[str, dict] = {}
    errors: list[str] = []
    geometry_info = {
        "path": geom_path.name,
        "is_B_derived_from_raw": derived_geometry is not None,
        "sha256": sha256(geom_path),
        "bytes": geom_path.stat().st_size,
        "vti_arrays": [a["name"] for a in header["arrays"]],
        "contract_sha256": (manifest.get("array_contract", {}).get("geometry.vti", {}) or {}).get("sha256"),
    }
    if geometry_info["contract_sha256"] and geometry_info["contract_sha256"] != geometry_info["sha256"]:
        errors.append("geometry.vti SHA256 does not match manifest")
    vti_names = {a["name"]: a for a in header["arrays"]}
    hydraulic_rel=label_path(contract,"hydraulic_domain_labels")
    rock_rel=label_path(contract,"rock_phase_labels")
    for rel, spec in contract.items():
        if rel == "geometry.vti":
            continue
        if not isinstance(spec, dict):
            continue
        dtype = str(spec.get("dtype", ""))
        raw_path = _safe_rel(package_root, rel)
        raw_size = raw_path.stat().st_size
        raw_sha = sha256(raw_path)
        declared_bytes = int(spec.get("bytes", manifest.get("array_contract", {}).get(rel, {}).get("bytes", -1)))
        declared_sha = str(spec.get("sha256", manifest.get("array_contract", {}).get(rel, {}).get("sha256", "")))
        stem = Path(rel).name.split(".")[0]
        candidates = [stem, stem.replace("_labels", "_label")]
        vti_name = next((n for n in candidates if n in vti_names), None)
        numeric_sha = None
        numeric_match = False
        values = []
        counts = {}
        label_layer = any(x in Path(rel).name.lower() for x in ("mask", "envelope", "label", "pore_candidate"))
        is_hydraulic = rel == hydraulic_rel
        if not vti_name and not is_hydraulic:
            errors.append(f"VTI array for {rel} not found; tried {candidates}")
        elif is_hydraulic and not vti_name:
            # Hydraulic domain labels are a standalone A-layer; the VTI may
            # remain the independent rock/ROI carrier. Validate the RAW directly.
            values = _raw_values(raw_path, dtype)
            if len(values) != total:
                errors.append(f"hydraulic domain RAW has {len(values)} values, expected {total}")
            else:
                numeric_sha = _numeric_hash(values, dtype)
                numeric_match = numeric_sha == raw_sha
                if not numeric_match:
                    errors.append(f"hydraulic domain RAW numeric hash mismatch for {rel}")
                counts = _counter(values)
        else:
            values = parsed["arrays"][vti_name]["values"]
            if len(values) != total:
                errors.append(f"VTI array {vti_name} has {len(values)} values, expected {total}")
            else:
                try:
                    numeric_sha = _numeric_hash(values, dtype)
                except (ValueError, OverflowError) as exc:
                    errors.append(f"Invalid integer VTI values for {rel}: {exc}")
                numeric_match = numeric_sha == raw_sha
                if not numeric_match:
                    errors.append(f"A RAW and B VTI numeric hash differ for {rel}")
                if label_layer and numeric_sha is not None:
                    counts = _counter(values)
        if raw_size != declared_bytes:
            errors.append(f"RAW byte count mismatch for {rel}: {raw_size} != {declared_bytes}")
        if declared_sha and raw_sha != declared_sha:
            errors.append(f"RAW SHA256 mismatch for {rel}")
        arrays[rel] = {
            "path": rel,
            "dtype": dtype,
            "bytes": raw_size,
            "sha256_a_raw": raw_sha,
            "sha256_b_vti_numeric": numeric_sha,
            "numeric_match": numeric_match,
            "declared_bytes": declared_bytes,
            "declared_sha256": declared_sha,
            "vti_array": vti_name,
            "counts": counts,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
            "mean": (sum(values) / len(values)) if values else None,
        }
    hydraulic_map = _hydraulic_mapping(package_root)
    hydraulic_path = package_root / hydraulic_rel
    hydraulic_counts = {}
    hydraulic_values = []
    if hydraulic_path.is_file():
        hydraulic_dtype = arrays.get(hydraulic_rel,{}).get("dtype","uint8")
        hydraulic_values = _raw_values(hydraulic_path, hydraulic_dtype)
        if len(hydraulic_values) != total:
            errors.append(f"hydraulic domain labels have {len(hydraulic_values)} values, expected {total}")
        hydraulic_counts = _counter(hydraulic_values)
        if hydraulic_rel not in arrays:
            arrays[hydraulic_rel] = {
                "path": hydraulic_rel,
                "dtype": hydraulic_dtype,
                "bytes": hydraulic_path.stat().st_size,
                "sha256_a_raw": sha256(hydraulic_path),
                "sha256_b_vti_numeric": _numeric_hash(hydraulic_values, hydraulic_dtype),
                "numeric_match": _numeric_hash(hydraulic_values, hydraulic_dtype) == sha256(hydraulic_path),
                "declared_bytes": hydraulic_path.stat().st_size,
                "declared_sha256": sha256(hydraulic_path),
                "vti_array": None,
                "counts": hydraulic_counts,
                "min": min(hydraulic_values) if hydraulic_values else None,
                "max": max(hydraulic_values) if hydraulic_values else None,
                "mean": (sum(hydraulic_values) / len(hydraulic_values)) if hydraulic_values else None,
            }
    elif hydraulic_map["present"]:
        errors.append("hydraulic_domain_mapping.json exists but hydraulic_domain_labels.uint8.raw is missing")
    provenance_path = package_root / HYDRAULIC_DOMAIN_PROVENANCE
    provenance_values = []
    provenance_counts = {}
    if provenance_path.is_file():
        provenance_dtype = "uint8"
        provenance_values = _raw_values(provenance_path, provenance_dtype)
        if len(provenance_values) != total:
            errors.append(f"hydraulic provenance has {len(provenance_values)} values, expected {total}")
        if any(int(v) not in (0, 1, 2, 3) for v in provenance_values):
            errors.append("hydraulic provenance contains values outside 0..3")
        provenance_counts = _counter(provenance_values)
        provenance_entry = arrays.setdefault(HYDRAULIC_DOMAIN_PROVENANCE, {
            "path": HYDRAULIC_DOMAIN_PROVENANCE,
            "dtype": provenance_dtype,
        })
        provenance_entry.update({
            "bytes": provenance_path.stat().st_size,
            "sha256_a_raw": sha256(provenance_path),
            "sha256_b_vti_numeric": _numeric_hash(provenance_values, provenance_dtype),
            "numeric_match": _numeric_hash(provenance_values, provenance_dtype) == sha256(provenance_path),
            "declared_bytes": provenance_path.stat().st_size,
            "declared_sha256": sha256(provenance_path),
            "counts": provenance_counts,
            "min": min(provenance_values) if provenance_values else None,
            "max": max(provenance_values) if provenance_values else None,
            "mean": (sum(provenance_values) / len(provenance_values)) if provenance_values else None,
        })
        provenance_entry.setdefault("vti_array", None)
    if hydraulic_map["errors"]:
        errors.extend(hydraulic_map["errors"])
    if hydraulic_map["present"] and hydraulic_counts:
        declared = sum(int(d.get("voxel_count", 0)) for d in hydraulic_map["domains"])
        if declared != len(hydraulic_values):
            errors.append(f"hydraulic mapping voxel_count sum {declared} != labels {len(hydraulic_values)}")
        for d in hydraulic_map["domains"]:
            did = d.get("hydraulic_domain_id")
            actual = int(hydraulic_counts.get(str(did), 0))
            if int(d.get("voxel_count", 0)) != actual:
                errors.append(f"hydraulic mapping domain {did} voxel_count {d.get('voxel_count')} != labels {actual}")
            if str(d.get("mapping_status", "")).upper() not in (
                    "CONFIRMED", "AUTO_CONFIRMED", "MANUAL_CONFIRMED",
                    "ASSIGNED", "REQUIRES_REVIEW", "UNCONFIRMED",
                    "OUTSIDE_OR_UNASSIGNED", "NOT_PROVIDED", "MAPPING_NOT_PROVIDED"):
                errors.append(f"hydraulic mapping domain {did} has unknown mapping_status")
    # Required structure layers.
    required = {"arrays/roi_gray.uint16.raw": "roi_gray",
                "arrays/envelope.uint8.raw": "envelope",
                "arrays/roi_mask.uint8.raw": "roi_mask",
                rock_rel: "rock_phase_labels",
                "arrays/pore_candidate.uint8.raw": "pore_candidate"}
    missing = [rel for rel in required if rel not in arrays]
    if missing:
        errors.append(f"required structure arrays missing: {missing}")
    mask_rel = "arrays/roi_mask.uint8.raw"
    pore_rel = "arrays/pore_candidate.uint8.raw"
    if mask_rel in arrays and rock_rel in arrays and pore_rel in arrays:
        mask = _raw_values(package_root / mask_rel, arrays[mask_rel]["dtype"])
        rock = _raw_values(package_root / rock_rel, arrays[rock_rel]["dtype"])
        pore = _raw_values(package_root / pore_rel, arrays[pore_rel]["dtype"])
        roi_domain = sum(1 for v in mask if v)
        envelope_count = None
        if "arrays/envelope.uint8.raw" in arrays:
            envelope_count = sum(int(v) for k, v in arrays["arrays/envelope.uint8.raw"]["counts"].items() if int(k) != 0)
        pore_count = sum(1 for v in pore if v)
        pore_outside = sum(1 for m, q in zip(mask, pore) if q and not m)
        rock_outside = sum(1 for m, r in zip(mask, rock) if (not m) and r)
        class1 = [(r == 1) for r in rock]
        candidate = [(q == 1) for q in pore]
        class1_matches_candidate = all(a == b for a, b in zip(class1, candidate))
        roi = (roi_file.get("rois") or [{}])[0]
        bbox = roi_file.get("bbox_zyx_half_open")
        original_index = None
        if isinstance(bbox, list) and len(bbox) == 3:
            original_index = {"bbox_zyx_half_open": bbox,
                              "z_start": bbox[0][0], "y_start": bbox[1][0], "x_start": bbox[2][0]}
        # Face counts are explicitly over the actual ROI mask, not only its bbox.
        face_counts = {}
        # All layers are C-order ZYX (x fastest). A changed measurement axis
        # does not change the storage strides; sum the actual valid ROI faces.
        for axis in 'xyz':
            if axis=='x':
                low=sum(bool(mask[(z*ny+y)*nx]) for z in range(nz) for y in range(ny))
                high=sum(bool(mask[(z*ny+y)*nx+nx-1]) for z in range(nz) for y in range(ny))
            elif axis=='y':
                low=sum(bool(mask[z*ny*nx+x]) for z in range(nz) for x in range(nx))
                high=sum(bool(mask[z*ny*nx+(ny-1)*nx+x]) for z in range(nz) for x in range(nx))
            else:
                low=sum(bool(v) for v in mask[:ny*nx])
                high=sum(bool(v) for v in mask[(nz-1)*ny*nx:])
            face_counts[axis]={'low':int(low),'high':int(high)}
        classes = []
        for phase in segmentation.get("phases", []):
            pid = str(phase.get("phase_id"))
            classes.append({
                "phase_id": json_label(phase["phase_id"]),
                "candidate_name": phase.get("candidate_name"),
                "gray_min": phase.get("gray_min"),
                "gray_max": phase.get("gray_max"),
                "validation_status": phase.get("validation_status"),
                "confidence": phase.get("confidence"),
                "voxels": int(arrays[rock_rel]["counts"].get(pid, 0)),
                "volume_fraction_raw": phase.get("volume_fraction"),
                "mineral_identity_confirmed": False,
            })
        if not hydraulic_path.is_file():
            hydraulic_status = "MAPPING_NOT_PROVIDED"
        elif not hydraulic_map["present"]:
            hydraulic_status = "REQUIRES_REVIEW"
        elif hydraulic_map["status"] != "PROVIDED" or errors:
            hydraulic_status = "INVALID"
        elif all(_hydraulic_domain_confirmed(d) for d in hydraulic_map["domains"]):
            hydraulic_status = "PROVIDED_CONFIRMED"
        else:
            hydraulic_status = "REQUIRES_REVIEW"
        named_domains = {str(d["hydraulic_domain_id"]): d["domain_name"] for d in hydraulic_map["domains"]}
        domain_codes = {k: FLOW_CODE[name] for k, name in named_domains.items() if name in FLOW_CODE}
        if named_domains.get("0") == "OUTSIDE_OR_UNASSIGNED":
            domain_codes["0"] = 40
        hydraulic_summary = {
            "labels_path": hydraulic_rel if hydraulic_path.is_file() else None,
            "labels_sha256": sha256(hydraulic_path) if hydraulic_path.is_file() else None,
            "mapping_path": HYDRAULIC_DOMAIN_MAPPING if hydraulic_map["present"] else None,
            "provenance_path": HYDRAULIC_DOMAIN_PROVENANCE if provenance_path.is_file() else None,
            "provenance_sha256": sha256(provenance_path) if provenance_path.is_file() else None,
            "provenance_counts": provenance_counts,
            "mapping_status": hydraulic_status,
            "counts": hydraulic_counts,
            "domains": hydraulic_map["domains"],
            "assignments": hydraulic_map.get("assignments", []),
            "label_encoding": hydraulic_map.get("label_encoding"),
            "evidence_boundary": hydraulic_map.get("evidence_boundary"),
            "domain_names": named_domains or HYDRAULIC_DOMAIN_NAMES,
            "voxel_count": len(hydraulic_values) if hydraulic_values else 0,
            "volume_fraction": {
                str(k): (v / total) for k, v in hydraulic_counts.items()
            } if hydraulic_values else {},
            "mapping_errors": hydraulic_map["errors"],
            "b_flow_model_by_domain": domain_codes if named_domains else {str(k): v for k,v in HYDRAULIC_TO_FLOW.items()},
        }
        structure = {
            "package_kind": manifest.get("package_kind"),
            "bundle_id": manifest.get("bundle_id"),
            "structure_id": manifest.get("bundle_id"),
            "sample_id": manifest.get("sample_id") or metadata.get("sample_id") or roi.get("sample_id"),
            "sample_id_status": "provided" if (manifest.get("sample_id") or metadata.get("sample_id") or roi.get("sample_id")) else "not_provided_by_A_package",
            "roi_id": roi.get("roi_id"),
            "roi_name": roi.get("name"),
            "roi_shape_kind": roi.get("shape_kind"),
            "roi_params": roi.get("params"),
            "roi_mask_is_envelope_in_bbox": roi_file.get("roi_mask_is_envelope_in_bbox"),
            "resampled": roi_file.get("resampled"),
            "original_volume_index": original_index,
            "local_coordinates": {
                "origin_m_xyz": origin,
                "origin_evidence": manifest.get("physical_coordinates", {}).get("origin_evidence", metadata.get("physical_coordinates", {}).get("origin_evidence")),
                "spacing_m_xyz": spacing,
                "spacing_evidence": manifest.get("spacing_evidence", metadata.get("physical_coordinates", {}).get("spacing_evidence")),
                "direction": metadata.get("physical_coordinates", {}).get("direction"),
                "axis_order": manifest.get("physical_coordinates", {}).get("axis_order", metadata.get("physical_coordinates", {}).get("axis_order")),
                "linear_index": "x fastest, then y, then z",
            },
            "classes": classes,
            "class_counts": _counter(rock),
            "hydraulic_domain": hydraulic_summary,
            "roi_domain_voxels": roi_domain,
            "outside_roi_voxels": total - roi_domain,
            "sample_envelope_voxels": envelope_count,
            "pore_candidate_voxels": pore_count,
            "pore_candidate_outside_roi": pore_outside,
            "rock_labels_outside_roi": rock_outside,
            "class1_matches_pore_candidate": class1_matches_candidate,
            "roi_face_counts": face_counts,
            "roi_face_area_m2": {
                axis: {side: c[side] * {"x": spacing[1] * spacing[2],
                                         "y": spacing[0] * spacing[2],
                                         "z": spacing[0] * spacing[1]}[axis]
                       for side in ("low", "high")}
                for axis, c in face_counts.items()},
            "pore_candidate_status": "algorithm_candidate_unvalidated",
            "mineral_identity_confirmed": bool(evidence.get("mineral_identity_confirmed")),
            "permeability_confirmed": bool(evidence.get("permeability_confirmed")),
            "a_candidate_connectivity": {
                "no_span": connectivity.get("no_span"),
                "spanning": ((connectivity.get("neighborhoods") or {}).get("6") or {}).get("spanning"),
                "components_6": ((connectivity.get("neighborhoods") or {}).get("6") or {}).get("components"),
                "largest_component_voxels": ((connectivity.get("neighborhoods") or {}).get("6") or {}).get("largest_component_voxels"),
                "note": connectivity.get("candidate_note") or connectivity.get("note"),
                "status": "A candidate-only report; not a B flow-model NO_SPAN decision",
            },
        }
        checks = {
            "roi_mask_nonzero": roi_domain > 0,
            "roi_mask_equals_envelope": arrays.get("arrays/envelope.uint8.raw", {}).get("sha256_a_raw") == arrays[mask_rel]["sha256_a_raw"],
            "pore_candidate_binary": set(int(k) for k in arrays[pore_rel]["counts"]) <= {0, 1},
            "pore_candidate_within_roi": pore_outside == 0,
            "arrays_numeric_match": all(v["numeric_match"] for v in arrays.values()),
            "required_arrays_present": not missing,
            "manifest_has_no_flow_parameters": manifest.get("flow_parameters_included") is False,
        }
        declared_candidate=(segmentation.get("pore_candidate_phase") or {}).get("phase_id")
        if declared_candidate is not None:
            matches=all((r==int(declared_candidate))==bool(q) for r,q in zip(rock,pore))
            checks["declared_class_matches_pore_candidate"]=matches
            if int(declared_candidate)==1:
                checks["class1_matches_pore_candidate"]=matches
    else:
        structure = {}
        checks = {"required_arrays_present": False}
    # Keep the audit field consumed by older readers, using the RAW/VTI
    # comparisons performed above. No companion file is required or read.
    checksum = {"source": "array_contract", "checked": len(arrays),
                "all_ok": bool(arrays) and not errors and all(a["numeric_match"] for a in arrays.values())}
    checks["verification_reported_all_ok"] = bool(verification.get("all_ok"))
    all_ok = all(checks.values()) and not errors
    return {
        "schema_version": "ctpro-structure-audit/1.0",
        "valid": all_ok,
        "errors": errors,
        "checks": checks,
        "checksums": checksum,
        "manifest": {
            "schema_version": manifest.get("schema_version"),
            "package_kind": manifest.get("package_kind"),
            "bundle_id": manifest.get("bundle_id"),
            "flow_parameters_included": manifest.get("flow_parameters_included"),
            "flow_assignment_status": manifest.get("flow_assignment_status"),
            "pore_status": manifest.get("pore_status"),
            "export_validation": manifest.get("export_validation"),
        },
        "shape_zyx": shape_zyx,
        "shape_xyz": expected_xyz,
        "dtype_by_array": {rel: a["dtype"] for rel, a in arrays.items()},
        "spacing_m_xyz": spacing,
        "origin_m_xyz": origin,
        "axis_order": "ZYX",
        "arrays": arrays,
        "geometry": geometry_info,
        "structure": structure,
        "evidence": evidence,
        "segmentation": {
            "algorithm": segmentation.get("algorithm"),
            "thresholds": segmentation.get("thresholds"),
            "phases": segmentation.get("phases", []),
        },
        "previews": [str(p.relative_to(package_root)) for p in sorted((package_root / "preview").glob("*.png"))]
        if (package_root / "preview").is_dir() else [],
        "verification": verification,
        "warnings": [
            "A structure package contains no flow labels or phi/K; B material interpretation is required before solving.",
            "Pore candidate and attenuation classes are algorithm candidates, not confirmed minerals or validated pores.",
            "Spacing/origin evidence states are preserved; they are not silently upgraded to measured.",
        ],
    }


def _raw_array(package_root: Path, rel: str, dtype: str) -> list[int]:
    return _raw_values(_safe_rel(package_root, rel), dtype)


def build_flow_labels_from_hydraulic(package_root: Path, structure: dict,
                                     label_out: Path, geometry_out: Path,
                                     domain_models: dict | None = None) -> dict:
    """Map A hydraulic-domain labels directly to solver flow labels.

    This is the A->B auto-mapping path. It never rewrites the A RAW/VTI layers.
    ``domain_models`` may override a hydraulic domain for an explicit M1
    scenario; it is keyed by the integer hydraulic domain id.
    """
    package_root = package_root.resolve()
    arrays = structure["arrays"]
    hydraulic_rel=label_path(arrays,"hydraulic_domain_labels")
    mask_rel = "arrays/roi_mask.uint8.raw"
    if hydraulic_rel not in arrays:
        raise ValueError("structure package has no registered hydraulic domain labels")
    mask = _raw_array(package_root, mask_rel, arrays[mask_rel]["dtype"])
    hydraulic = _raw_array(package_root, hydraulic_rel,
                           arrays[hydraulic_rel]["dtype"])
    if len(mask) != len(hydraulic):
        raise ValueError("hydraulic labels and ROI mask lengths differ")
    overrides = {int(k): str(v) for k, v in (domain_models or {}).items()}
    declared = structure["structure"].get("hydraulic_domain", {}).get("b_flow_model_by_domain", HYDRAULIC_TO_FLOW)
    codes = {int(key): value for key,value in declared.items()}
    for key, model in overrides.items():
        if model not in FLOW_CODE:
            raise ValueError(f"hydraulic domain {key}: invalid M1 flow model {model!r}")
        codes[key] = FLOW_CODE[model]
    labels = []
    bad = set()
    for m, h in zip(mask, hydraulic):
        if not m:
            labels.append(40)
            continue
        hid = int(h)
        if hid not in codes:
            bad.add(hid)
            labels.append(40)
        else:
            labels.append(codes[hid])
    if bad:
        raise ValueError(f"select a flow model for hydraulic domains {sorted(bad)}")
    counts_raw = _counter(labels)
    counts = {CODE_NAME.get(int(k), str(k)): v for k, v in counts_raw.items()}
    write_label_vti(label_out, labels, structure["shape_xyz"][0], structure["shape_xyz"][1],
                    structure["shape_xyz"][2], structure["spacing_m_xyz"], structure["origin_m_xyz"])
    binary = [1 if c == 10 else 0 for c in labels]
    write_binary_vti(geometry_out, binary, structure["shape_xyz"][0], structure["shape_xyz"][1],
                     structure["shape_xyz"][2], structure["spacing_m_xyz"], structure["origin_m_xyz"])
    return {
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "mapping_mode": "A_hydraulic_domain_labels",
        "hydraulic_domain_counts": _counter(hydraulic),
        "flow_label_counts": counts,
        "fluid_voxels": sum(1 for c in labels if c in (10, 20, 30)),
        "solid_voxels": sum(1 for c in labels if c == 40),
        "uncertain_voxels": sum(1 for c in labels if c == 50),
        "flow_labels_sha256": sha256(label_out),
        "solver_geometry_sha256": sha256(geometry_out),
        "outside_roi_voxels": structure["structure"]["outside_roi_voxels"],
        "roi_domain_voxels": structure["structure"]["roi_domain_voxels"],
        "binary_geometry_source": "A hydraulic domain labels; outside ROI is solid",
        "porous_present": any(c in (20, 30) for c in labels),
        "candidate_only": True,
    }


def build_flow_labels(package_root: Path, structure: dict, class_models: dict[str, str],
                      label_out: Path, geometry_out: Path) -> dict:
    """Build B flow labels from explicit class interpretation.

    The A arrays are read-only.  Outside the actual ROI mask is set to solid.
    Only labels selected by the reviewed B interpretation become fluid/porous.
    """
    package_root = package_root.resolve()
    arrays = structure["arrays"]
    mask_rel = "arrays/roi_mask.uint8.raw"
    rock_rel = label_path(arrays,"rock_phase_labels")
    if mask_rel not in arrays or rock_rel not in arrays:
        raise ValueError("structure package lacks roi_mask or rock_phase_labels")
    mask = _raw_array(package_root, mask_rel, arrays[mask_rel]["dtype"])
    rock = _raw_array(package_root, rock_rel, arrays[rock_rel]["dtype"])
    classes = [str(c["phase_id"]) for c in structure["structure"]["classes"]]
    missing = [c for c in classes if c not in class_models]
    if missing:
        raise ValueError(f"material interpretation missing classes: {missing}")
    invalid = sorted({m for m in class_models.values() if m not in FLOW_MODELS})
    if invalid:
        raise ValueError(f"invalid flow models: {invalid}")
    labels = []
    for m, r in zip(mask, rock):
        if not m:
            labels.append(40)
            continue
        labels.append(FLOW_CODE[class_models[str(int(r))]])
    counts_raw = _counter(labels)
    counts = {CODE_NAME.get(int(k), str(k)): v for k, v in counts_raw.items()}
    write_label_vti(label_out, labels, structure["shape_xyz"][0], structure["shape_xyz"][1],
                    structure["shape_xyz"][2], structure["spacing_m_xyz"], structure["origin_m_xyz"])
    binary = [1 if c == 10 else 0 for c in labels]
    write_binary_vti(geometry_out, binary, structure["shape_xyz"][0], structure["shape_xyz"][1],
                     structure["shape_xyz"][2], structure["spacing_m_xyz"], structure["origin_m_xyz"])
    fluid = sum(1 for c in labels if c in (10, 20, 30))
    solid = sum(1 for c in labels if c == 40)
    uncertain = sum(1 for c in labels if c == 50)
    return {
        "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "class_models": {str(k): v for k, v in sorted(class_models.items(), key=lambda kv: int(kv[0]))},
        "flow_label_counts": counts,
        "fluid_voxels": fluid,
        "solid_voxels": solid,
        "uncertain_voxels": uncertain,
        "flow_labels_sha256": sha256(label_out),
        "solver_geometry_sha256": sha256(geometry_out),
        "outside_roi_voxels": structure["structure"]["outside_roi_voxels"],
        "roi_domain_voxels": structure["structure"]["roi_domain_voxels"],
        "binary_geometry_source": "explicit structure-class interpretation; outside ROI is solid",
        "porous_present": any(c in (20, 30) for c in labels),
        "candidate_only": True,
    }
