"""Read and verify the A-side structure contract directly in its source ZIP."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from hashlib import file_digest
import json
from math import prod
from pathlib import Path, PurePosixPath
import re
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np


PACKAGE_KIND = "structure_data_package"
DIGEST = re.compile(r"[0-9a-fA-F]{64}")
CT_ARRAY = re.compile(r"arrays/([A-Za-z][A-Za-z0-9_]*)\.(uint8|uint16|uint32|uint64)\.raw")
MASKS = ("envelope", "roi_mask", "pore_candidate")
PHYSICAL_ASSIGNMENTS = (
    "原岩矿物组合、有限库存和反应权限",
    "矿物摩尔体积及空间分配",
    "孔隙率、孔体与孔喉容量",
    "水力域、渗透率和导流参数",
    "初始水化学与流体物性",
)


class InvalidStructurePackage(ValueError):
    code = "integrity_failed"


class IncompatibleStructurePackage(InvalidStructurePackage):
    code = "incompatible"


@dataclass
class CTArchive:
    path: Path
    prefix: str
    digest: str
    size_bytes: int
    manifest: dict[str, Any]
    metadata: dict[str, Any]
    roi: dict[str, Any]
    evidence: dict[str, Any]
    segmentation: dict[str, Any]
    shape_zyx: tuple[int, int, int]
    spacing: tuple[float, float, float] | None
    origin: tuple[float, float, float] | None
    direction: list[list[float]] | None
    coordinate_evidence: dict[str, Any]
    arrays: dict[str, dict[str, Any]]
    checks: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def receipt(self) -> dict[str, Any]:
        return {
            "schema": "frreact.desktop-ct-import/1",
            "status": "partial" if self.missing else "verified",
            "source_path": str(self.path),
            "archive_sha256": self.digest,
            "schema_version": self.manifest["schema_version"],
            "coordinate_frame": {
                "axis_order": "ZYX",
                "spacing_m_xyz": self.spacing,
                "origin_m_xyz": self.origin,
                "direction": self.direction,
                "evidence": self.coordinate_evidence,
            },
            "confirmed_structure": ["导出的 CT 灰度和 ROI 空间范围"],
            "candidate_layers": {
                key: self.evidence.get("layers", {}).get(key, {})
                for key in self.arrays
                if key not in ("roi_gray", "roi_mask", "envelope")
            },
            "model_assignments_required": list(PHYSICAL_ASSIGNMENTS),
            "missing_structure": self.missing,
            "checks": self.checks,
            "warnings": self.warnings,
        }


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not DIGEST.fullmatch(value):
        raise InvalidStructurePackage(f"{label} 的 SHA-256 声明无效")
    return value.lower()


def _relative(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or "\\" in name or ".." in path.parts or str(path) != name:
        raise InvalidStructurePackage(f"结构包路径无效：{name}")
    return name


def _read_json(bundle: ZipFile, name: str) -> dict[str, Any]:
    data = json.loads(bundle.read(name))
    if not isinstance(data, dict):
        raise InvalidStructurePackage(f"不是 JSON 对象：{name}")
    return data


def _shape(value: Any, source: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3 or any(type(x) is not int or x <= 0 for x in value):
        raise IncompatibleStructurePackage(f"{source} 的 shape_zyx 无效")
    return tuple(value)


def _coordinate(sources: list[dict], key: str, shape: tuple[int, ...]) -> np.ndarray | None:
    result = None
    for source in sources:
        if source.get(key) is None:
            continue
        value = np.asarray(source[key], dtype=float)
        if value.shape != shape or not np.isfinite(value).all():
            raise InvalidStructurePackage(f"{key} 维度错误或包含非有限值")
        if result is not None and not np.allclose(value, result, rtol=1e-10, atol=1e-14):
            raise InvalidStructurePackage(f"包内的 {key} 声明冲突")
        result = value
    return result


def current_receipt(receipt: dict) -> dict:
    """Interpret old import records without rewriting the historical receipt."""
    if receipt.get("schema") != "frreact.desktop-ct-import/1":
        return receipt
    missing = receipt.get("missing_structure") or []
    remaining = [name for name in missing if name != "checksums.sha256"]
    status = receipt.get("status")
    if status == "partial" and missing and not remaining:
        status = "verified"
    return dict(receipt, status=status, missing_structure=remaining,
                warnings=[w for w in receipt.get("warnings", []) if not w.startswith("缺少 ZIP 外部 .sha256")])


def current_ct_spec(catalog, spec: dict) -> dict:
    """Resolve a legacy partial flag only against the matching imported CT."""
    ct = spec.get("ct_source") or {}
    if ct.get("structure_status") != "partial" or not ct.get("field_set_id") or spec.get("frozen_native"):
        return spec
    field = catalog.get_field_set(ct["field_set_id"])
    if not field or field["format"] != "raw":
        return spec
    meta = json.loads(field["meta_json"])
    receipt = meta.get("structure_import") or {}
    labels = meta.get("arrays", {}).get("rock_phase_labels") or {}
    if (receipt.get("status") != "partial" or current_receipt(receipt)["status"] != "verified"
            or not ct.get("archive_sha256") or receipt.get("archive_sha256") != ct["archive_sha256"]
            or not ct.get("coordinate_frame") or receipt.get("coordinate_frame") != ct["coordinate_frame"]
            or meta.get("roi_id") != ct.get("roi_id")
            or not labels or labels.get("shape_zyx") != ct.get("native_shape_zyx")
            or labels.get("counts") != ct.get("class_voxel_counts")):
        return spec
    return dict(spec, ct_source=dict(ct, structure_status="verified"))


def _declarations(manifest: dict) -> dict[str, tuple[str, int | None]]:
    entries: dict[str, tuple[str, int | None]] = {}
    for row in manifest.get("files", []):
        name = _relative(row["path"])
        if name.lower().endswith(".sha256"):
            continue
        size = row.get("bytes")
        if name in entries or type(size) is not int or size < 0:
            raise InvalidStructurePackage(f"文件清单重复或字节数无效：{name}")
        entries[name] = (_digest(row["sha256"], name), size)
    return entries


def read_ct_archive(path: Path, *, progress=None, cancelled=None) -> CTArchive:
    path = path.resolve()
    initial = path.stat()
    try:
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            with ZipFile(stream) as bundle:
                result = _read_archive(bundle, path, digest, initial.st_size,
                                       progress=progress, cancelled=cancelled)
    except BadZipFile as exc:
        raise InvalidStructurePackage("ZIP 损坏或 CRC 校验失败") from exc
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, InvalidStructurePackage):
            raise
        raise InvalidStructurePackage(f"无法读取结构包声明：{exc}") from exc
    final = path.stat()
    if (initial.st_ino, initial.st_mtime_ns, initial.st_size) != (final.st_ino, final.st_mtime_ns, final.st_size):
        raise InvalidStructurePackage("校验期间源 ZIP 发生变化")
    return result


def _read_archive(bundle, path, digest, size, *, progress, cancelled) -> CTArchive:
    names = [entry.filename for entry in bundle.infolist() if not entry.is_dir()]
    for name in names:
        _relative(name)
    if len(names) != len(set(names)):
        raise InvalidStructurePackage("ZIP 中存在重复文件")
    names = [name for name in names if not name.lower().endswith(".sha256")]
    candidates = [name for name in names if PurePosixPath(name).name == "manifest.json"]
    if len(candidates) != 1:
        raise IncompatibleStructurePackage("请选择包含一个 A 端 manifest.json 的结构包")
    manifest_name = candidates[0]
    prefix = manifest_name.removesuffix("manifest.json")
    manifest = _read_json(bundle, manifest_name)
    if manifest.get("package_kind") != PACKAGE_KIND or str(manifest.get("schema_version")).split(".")[0] != "1":
        raise IncompatibleStructurePackage("无法识别 A 端结构包格式版本")
    if any(not name.startswith(prefix) for name in names):
        raise InvalidStructurePackage("ZIP 包含越出结构包根目录的文件")
    files = set(names)
    missing = []
    warnings = []
    def optional(name):
        if prefix + name not in files:
            missing.append(name)
            return {}
        return _read_json(bundle, prefix + name)

    metadata = optional("metadata.json")
    roi_file = optional("roi.json")
    evidence = optional("evidence.json")
    segmentation = optional("segmentation.json")
    declarations = _declarations(manifest)
    shape = _shape(manifest.get("shape_zyx") or metadata.get("shape_zyx"), "结构包")
    if metadata.get("shape_zyx") is not None and _shape(metadata["shape_zyx"], "metadata") != shape:
        raise InvalidStructurePackage("manifest 与 metadata 的维度冲突")

    identity = manifest.get("identity", {})
    other_identity = metadata.get("identity", {})
    roi_id = identity.get("roi_id")
    if any(identity.get(key) != other_identity[key] for key in ("sample_id", "roi_id")
           if key in identity and key in other_identity):
        raise InvalidStructurePackage("manifest 与 metadata 的样品或 ROI 身份冲突")
    rois = roi_file.get("rois", [])
    selected = [row for row in rois if row.get("roi_id") == roi_id]
    if rois and len(selected) != 1:
        raise InvalidStructurePackage("roi.json 与 manifest 的 ROI 身份不一致")
    roi = selected[0] if selected else {}
    bbox = identity.get("source_index", {}).get("bbox_zyx_half_open") or roi_file.get("bbox_zyx_half_open")
    if bbox is not None and (len(bbox) != 3 or any(len(pair) != 2 or pair[1]-pair[0] != width
            for pair, width in zip(bbox, shape, strict=True))):
        raise InvalidStructurePackage("ROI 原始索引范围与数组维度不一致")
    sources = [manifest.get("physical_coordinates", {}), metadata.get("physical_coordinates", {}),
               manifest, metadata, roi]
    spacing = _coordinate(sources, "spacing_m_xyz", (3,))
    origin = _coordinate(sources[:-1], "origin_m_xyz", (3,))
    roi_origin = _coordinate([roi], "origin_m_xyz", (3,))
    direction = _coordinate(sources, "direction", (3, 3))
    if spacing is not None and np.any(spacing <= 0):
        raise InvalidStructurePackage("体素间距必须大于零")
    if direction is not None and not np.allclose(direction.T @ direction, np.eye(3), atol=1e-7):
        raise IncompatibleStructurePackage("CT 方向矩阵必须为正交坐标变换")
    if any(obj.get("axis_order", "ZYX") != "ZYX" for obj in sources):
        raise IncompatibleStructurePackage("当前 A 端资料要求原生 ZYX 轴序")
    for value, label in ((spacing, "体素间距"), (origin, "原点"), (direction, "空间方向")):
        if value is None:
            missing.append(label)
    coordinate_evidence = {key: str(next((obj[key] for obj in sources if obj.get(key)), evidence.get(key, "unknown")))
                           for key in ("spacing_evidence", "origin_evidence", "direction_evidence")}
    if origin is None:
        origin = roi_origin
    elif roi_origin is not None and not np.allclose(roi_origin, origin, rtol=1e-10, atol=1e-14):
        convention = identity.get("source_index", {}).get("origin_convention")
        if (convention != "export-local first voxel center (ROI bbox origin)" or bbox is None
                or spacing is None or direction is None):
            raise InvalidStructurePackage("包内的 origin_m_xyz 声明冲突，且缺少可核实的裁切变换")
        crop_start_xyz = np.array([pair[0] for pair in reversed(bbox)])
        if not np.allclose(roi_origin + direction @ (crop_start_xyz * spacing), origin,
                           rtol=1e-10, atol=1e-14):
            raise InvalidStructurePackage("包内的 origin_m_xyz 声明与裁切平移不一致")
        coordinate_evidence["crop_origin_transform"] = {
            "reference_origin_m_xyz": roi_origin.tolist(),
            "crop_start_index_xyz": crop_start_xyz.tolist(),
            "coordinate_frame": "first exported voxel center",
        }
        warnings.append("ROI 记录的基准原点经已核对的裁切平移换算；显示使用导出首体素中心。")
    if coordinate_evidence["direction_evidence"] == "unknown":
        warnings.append("方向证据未确认，使用包内导出的局部轴")

    contract = manifest.get("array_contract", {})
    metacontract = metadata.get("array_contract", {})
    if not contract or (metacontract and set(contract) != set(metacontract)):
        raise InvalidStructurePackage("manifest 与 metadata 的数组清单不一致或缺失")
    specs = {}
    for name, spec in contract.items():
        _relative(name)
        check = metacontract.get(name, {})
        expected = _digest(spec.get("sha256"), name)
        if any(field in check and field in spec and check[field] != spec[field]
               for field in ("sha256", "bytes", "dtype", "axis_order", "shape_zyx", "endianness", "order")):
            raise InvalidStructurePackage(f"数组契约冲突：{name}")
        if name in declarations and declarations[name] != (expected, spec.get("bytes")):
            raise InvalidStructurePackage(f"数组和文件清单冲突：{name}")
        declarations[name] = (expected, spec.get("bytes"))
        if not name.endswith(".raw"):
            continue
        match = CT_ARRAY.fullmatch(name)
        layer = {**spec, **check}
        byte_order = layer.get("endianness", "little")
        if (match is None or match[2] != layer.get("dtype") or layer.get("axis_order", "ZYX") != "ZYX"
                or layer.get("order", "C") != "C"
                or byte_order not in (("little", "not_applicable") if layer.get("dtype") == "uint8" else ("little",))
                or layer.get("components", 1) != 1):
            raise IncompatibleStructurePackage(f"不支持的原生数组格式：{name}")
        key = match[1]
        if key in specs or _shape(layer.get("shape_zyx", list(shape)), name) != shape:
            raise InvalidStructurePackage(f"数组重复或维度与 ROI 不一致：{name}")
        if prod(shape) * np.dtype(match[2]).itemsize != layer.get("bytes"):
            raise InvalidStructurePackage(f"维度与类型给出的字节数不一致：{name}")
        specs[key] = {**layer, "member": prefix+name, "sha256":expected,
                      "shape_zyx":list(shape), "axis_order":"ZYX"}
    if not specs or any(name.endswith(".raw") and name.removeprefix(prefix) not in contract for name in names):
        raise InvalidStructurePackage("缺少可用数组或 ZIP 中存在未登记的 RAW 文件")

    for index, (name, (expected, nbytes)) in enumerate(declarations.items()):
        if cancelled is not None and cancelled():
            raise InterruptedError("已取消结构包读取")
        member = prefix + name
        if member not in files or (nbytes is not None and bundle.getinfo(member).file_size != nbytes):
            raise InvalidStructurePackage(f"已声明文件缺失或大小错误：{name}")
        if progress is not None:
            progress(10 + int(75 * index/len(declarations)), f"校验结构包：{name}")
        with bundle.open(member) as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise InvalidStructurePackage(f"包内文件 SHA-256 不一致：{name}")

    for key in ("roi_gray", "roi_mask", "rock_phase_labels"):
        if key not in specs:
            missing.append(key)
    _count_spatial_arrays(bundle, specs)
    checks = {"zip_members":len(files), "verified_members":len(declarations),
              "raw_arrays":len(specs)}
    return CTArchive(path, prefix.removesuffix("/"), digest, size, manifest, metadata, roi, evidence,
                     segmentation, shape, tuple(spacing) if spacing is not None else None,
                     tuple(origin) if origin is not None else None, direction.tolist() if direction is not None else None,
                     coordinate_evidence, specs, checks, warnings, missing)


def _count_spatial_arrays(bundle: ZipFile, specs: dict[str, dict]) -> None:
    def read(key):
        entry = specs[key]
        return np.frombuffer(bundle.read(entry["member"]), dtype=np.dtype(entry["dtype"]).newbyteorder("<"))

    roi = read("roi_mask") if "roi_mask" in specs else None
    for key in (*MASKS, "rock_phase_labels", "hydraulic_domain_labels", "hydraulic_domain_provenance"):
        if key not in specs:
            continue
        values = roi if key == "roi_mask" else read(key)
        if key in MASKS and np.max(values) > 1:
            raise InvalidStructurePackage(f"掩膜须为 0/1：{key}")
        if key == "roi_mask" and not np.any(values):
            raise InvalidStructurePackage("ROI 掩膜为空")
        if roi is not None and key in ("pore_candidate", "rock_phase_labels"):
            if np.any((roi == 0) & (values != 0)):
                raise InvalidStructurePackage(f"{key} 在 ROI 外出现有效标签")
            values = values[roi != 0]
        # Bounded blocks also support non-contiguous uint64 labels.
        counts = Counter()
        for offset in range(0, values.size, 1_000_000):
            labels, n = np.unique(values[offset:offset+1_000_000], return_counts=True)
            counts.update({str(int(label)): int(number) for label, number in zip(labels, n, strict=True)})
        specs[key]["counts"] = dict(counts)
