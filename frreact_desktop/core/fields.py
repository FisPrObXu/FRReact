"""Reading native spatial results (VTI / NPZ) without touching the solver.

Only two file families are needed in practice:

* ``*.vti`` – VTK ImageData written by the native G1 writer.  Cell data carries
  one array per variable (``pH``, ``pressure_Pa``, ``mineral_Quartz(alpha)_mol``…)
  and the XML header carries origin/spacing, i.e. the physical coordinate system.
* ``*.npz`` – raw arrays in ``(nx, ny, nz)`` or ``(nx, ny, nz, ncomp)`` layout
  plus ``*_names`` companion arrays that label the components.  Staggered face
  fluxes (``qx``, ``qy``, ``qz``) live in ``*-faces.npz``.

The reader is deliberately read-only and defensive: a partially written file
from a live run must never crash the GUI.
"""
from __future__ import annotations

import ast
import hashlib
import io
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .variables import ATOMIC_WEIGHT, FieldSetLayout, derive_descriptors

#: Companion arrays that label component containers.
COMPONENT_COMPANIONS: dict[str, str] = {
    "minerals_mol": "mineral_names",
    "mineral_inventory": "mineral_names",
    "gas_mol": "gas_names",
    "dissolved_element_mol": "element_names",
    "solid_element_mol": "element_names",
    "gas_element_mol": "element_names",
    "stock_mol": "phase_names",
    "by_class_m3": "class_ids",
}

FORMAT_VTI = "vti"
FORMAT_NPZ = "npz"
FORMAT_RAW = "raw"


@dataclass
class FieldSetInfo:
    path: str
    format: str
    shape: tuple[int, int, int] | None
    origin: tuple[float, float, float] | None
    spacing: tuple[float, float, float] | None
    keys: list[str]
    components: dict[str, list[str]] = field(default_factory=dict)
    ncomp: dict[str, int] = field(default_factory=dict)
    stage: str = ""
    time_s: float | None = None
    spacing_evidence: str = ""
    origin_evidence: str = ""
    error: str = ""
    container: str = ""          # zip archive when the member lives inside one
    member: str = ""
    array_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    raw_arrays: dict[str, dict] = field(default_factory=dict)
    direction: list[list[float]] | None = None
    npz_views: dict[str, dict] = field(default_factory=dict)
    point_data: bool = False

    @property
    def location(self) -> str:
        return f"{self.container}::{self.member}" if self.container else self.path

    def layout(self) -> FieldSetLayout:
        return FieldSetLayout(
            path=self.path, format=self.format, shape=self.shape or (0, 0, 0),
            keys=self.keys, components=self.components, ncomp=self.ncomp,
            array_shapes=self.array_shapes,
            origin=self.origin, spacing=self.spacing, stage=self.stage,
            time_s=self.time_s,
        )

    def descriptors(self):
        return derive_descriptors(self.layout())


# --------------------------------------------------------------------- inspect
def inspect_field_set(path: str | Path, *, stage: str = "",
                      time_s: float | None = None, deep: bool = True) -> FieldSetInfo:
    path = Path(path)
    try:
        if path.suffix.lower() == ".vti":
            return _inspect_vti(path, stage, time_s)
        if path.suffix.lower() == ".npz":
            return _inspect_npz(path, stage, time_s, deep)
    except Exception as exc:  # noqa: BLE001 - report, never crash the GUI
        return FieldSetInfo(str(path), path.suffix.lstrip("."), None, None, None,
                            [], stage=stage, time_s=time_s, error=str(exc))
    return FieldSetInfo(str(path), path.suffix.lstrip("."), None, None, None,
                        stage=stage, time_s=time_s, error="unsupported field format")


def _extent(values: str) -> tuple[int, int, int, int, int, int]:
    parts = [int(v) for v in values.split()]
    if len(parts) != 6:
        raise ValueError(f"bad extent {values!r}")
    return tuple(parts)  # type: ignore[return-value]


def _floats(values: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not values:
        return default
    parts = [float(v) for v in values.split()[:3]]
    return tuple(parts) if len(parts) == 3 else default  # type: ignore[return-value]


def _inspect_vti(path: Path, stage: str, time_s: float | None) -> FieldSetInfo:
    info = _inspect_vti_bytes(path.read_bytes(), stage, time_s)
    info.path = str(path)
    return info


def inspect_zip_member(archive: str | Path, member: str, *, stage: str = "",
                       time_s: float | None = None,
                       cache_dir: str | Path | None = None,
                       deep: bool = True) -> FieldSetInfo:
    """Inspect a VTI/NPZ stored inside a published checkpoint archive."""
    archive = Path(archive)
    try:
        with zipfile.ZipFile(archive) as bundle:
            payload = bundle.read(member)
    except Exception as exc:  # noqa: BLE001
        return FieldSetInfo(f"{archive}::{member}", Path(member).suffix.lstrip("."),
                            None, None, None, [], stage=stage, time_s=time_s,
                            error=str(exc), container=str(archive), member=member)
    suffix = Path(member).suffix.lower()
    try:
        if suffix == ".vti":
            info = _inspect_vti_bytes(payload, stage, time_s)
        elif suffix == ".npz":
            info = _inspect_npz_bytes(payload, stage, time_s, deep)
        else:
            raise ValueError(suffix)
    except Exception as exc:  # noqa: BLE001
        return FieldSetInfo(f"{archive}::{member}", suffix.lstrip("."), None, None,
                            None, [], stage=stage, time_s=time_s, error=str(exc),
                            container=str(archive), member=member)
    info.path = f"{archive}::{member}"
    info.container = str(archive)
    info.member = member
    return info


def _inspect_vti_bytes(payload: bytes, stage: str, time_s: float | None) -> FieldSetInfo:
    root = ET.fromstring(payload)
    image = root.find("ImageData")
    if image is None:
        raise ValueError("not ImageData")
    piece = image.find("Piece")
    part = _extent((piece.get("Extent") if piece is not None else None) or image.get("WholeExtent", "0 -1 0 -1 0 -1"))
    points = bool(image.findall("Piece/PointData/DataArray")) and not image.findall("Piece/CellData/DataArray")
    shape = tuple(part[i+1] - part[i] + int(points) for i in (0,2,4))
    direction = np.fromstring(image.get("Direction", "1 0 0 0 1 0 0 0 1"), sep=" ").reshape(3,3).tolist()
    keys: list[str] = []
    ncomp: dict[str, int] = {}
    for section in ((piece.find("CellData") if piece is not None else None),
                    (piece.find("PointData") if piece is not None else None)):
        if section is None:
            continue
        for node in section.findall("DataArray"):
            name = node.attrib.get("Name", "")
            if name:
                keys.append(name)
                ncomp[name] = int(node.attrib.get("NumberOfComponents", "1"))
    return FieldSetInfo("", FORMAT_VTI, shape,
                        _floats(image.attrib.get("Origin"), (0.0, 0.0, 0.0)),
                        _floats(image.attrib.get("Spacing"), (1.0, 1.0, 1.0)),
                        keys, {}, ncomp, stage=stage, time_s=time_s,
                        direction=direction, point_data=bool(points), array_shapes={key: shape for key in keys},
                        spacing_evidence="VTI Spacing 属性", origin_evidence="VTI Origin 属性")


def _inspect_npz(path: Path, stage: str, time_s: float | None,
                  deep: bool = True) -> FieldSetInfo:
    with zipfile.ZipFile(path) as bundle:
        return _npz_from_zip(bundle, str(path), stage, time_s, deep)


def _inspect_npz_bytes(payload: bytes, stage: str, time_s: float | None,
                       deep: bool = True) -> FieldSetInfo:
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        return _npz_from_zip(bundle, "", stage, time_s, deep)


def _read_npy_header(handle) -> tuple[tuple[int, ...], bool, str]:
    """Read a .npy header without decompressing the payload."""
    magic = handle.read(6)
    if magic != b"\x93NUMPY":
        raise ValueError("not an NPZ member")
    major = handle.read(1)[0]
    minor = handle.read(1)[0]
    length = int.from_bytes(handle.read(2 if major == 1 else 4), "little")
    text = handle.read(length).decode("latin1").strip()
    header = ast.literal_eval(text)
    return tuple(header["shape"]), bool(header["fortran_order"]), str(header["descr"])


def _npy_shapes(bundle: zipfile.ZipFile) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    for info in bundle.infolist():
        name = info.filename
        if not name.endswith(".npy"):
            continue
        with bundle.open(info) as handle:
            try:
                shape, _, _ = _read_npy_header(handle)
            except Exception:
                continue
        shapes[name[:-4]] = shape
    return shapes


def _npz_from_zip(bundle: zipfile.ZipFile, display: str, stage: str,
                  time_s: float | None, deep: bool) -> FieldSetInfo:
    shapes = _npy_shapes(bundle)
    arrays3: dict[str, tuple[int, ...]] = {
        key: shape for key, shape in shapes.items()
        if len(shape) >= 3 and all(d > 0 for d in shape[:3])
    }
    spatial: tuple[int, int, int] | None = None
    field_shapes: dict[str, tuple[int, ...]] = {}
    if arrays3:
        spatial = tuple(max(sh[i] for sh in arrays3.values()) for i in range(3))  # type: ignore[assignment]
        # staggered face arrays carry n-1 along their normal axis; accept them as
        # members of the same native nx*ny*nz grid.
        field_shapes = {
            key: sh for key, sh in arrays3.items()
            if all(d in (spatial[i] - 1, spatial[i]) for i, d in enumerate(sh[:3]))
        }
    field_keys: list[str] = []
    ncomp: dict[str, int] = {}
    components: dict[str, list[str]] = {}
    array_shapes: dict[str, tuple[int, ...]] = {}
    for key, shape in field_shapes.items():
        if key.endswith("_names") or key in ("class_ids", "spacing", "origin"):
            continue
        field_keys.append(key)
        array_shapes[key] = shape
        count = int(shape[3]) if len(shape) == 4 else 1
        ncomp[key] = count
        companion = COMPONENT_COMPANIONS.get(key)
        if count > 1:
            names: list[str] = []
            if companion and companion in shapes and shapes[companion][:1] == (count,):
                names = _read_small_names(bundle, companion)
            if len(names) == count:
                components[key] = names
            else:
                components[key] = [f"{key}[{i}]" for i in range(count)]
    arrays_probe = {"_shapes_": None}
    spacing, spacing_evidence = _npz_spacing_probe(bundle, shapes, deep)
    origin, origin_evidence = _npz_origin_probe(bundle, shapes, deep, spatial)
    info = FieldSetInfo(display, FORMAT_NPZ, spatial, origin, spacing,
                        field_keys, components, ncomp, stage=stage, time_s=time_s,
                        spacing_evidence=spacing_evidence,
                        origin_evidence=origin_evidence, array_shapes=array_shapes)
    del arrays_probe
    return info


def _read_small_names(bundle: zipfile.ZipFile, key: str) -> list[str]:
    try:
        with np.load(io.BytesIO(bundle.read(key + ".npy")), allow_pickle=False) as arr:
            return [str(v) for v in np.asarray(arr).ravel()]
    except Exception:
        try:
            with bundle.open(key + ".npy") as handle:
                _read_npy_header(handle)
        except Exception:
            pass
        return []


def _load_array(bundle: zipfile.ZipFile, key: str) -> np.ndarray | None:
    try:
        return np.load(io.BytesIO(bundle.read(key + ".npy")), allow_pickle=False)
    except Exception:
        return None


def _npz_spacing_probe(bundle: zipfile.ZipFile, shapes: dict[str, tuple[int, ...]],
                       deep: bool) -> tuple[tuple[float, float, float] | None, str]:
    if "spacing" in shapes and shapes["spacing"][:1] == (3,):
        arr = _load_array(bundle, "spacing")
        if arr is not None:
            values = tuple(float(v) for v in np.ravel(arr)[:3])
            return values, "NPZ spacing 数组"  # type: ignore[return-value]
    if deep and "bulk_m3" in shapes:
        arr = _load_array(bundle, "bulk_m3")
        if arr is not None:
            positive = np.asarray(arr, dtype=float)[np.asarray(arr, dtype=float) > 0]
            if positive.size:
                size = float(np.cbrt(np.median(positive)))
                return (size, size, size), "由 bulk_m3 单元体积立方根估算"
    for names in (("x", "y", "z"), ("X", "Y", "Z")):
        if all(name in shapes and len(shapes[name]) == 1 for name in names):
            dx = _load_array(bundle, names[0])
            dy = _load_array(bundle, names[1])
            dz = _load_array(bundle, names[2])
            if dx is not None and dy is not None and dz is not None:
                return ((abs(float(np.median(np.diff(np.ravel(dx))))),
                         abs(float(np.median(np.diff(np.ravel(dy))))),
                         abs(float(np.median(np.diff(np.ravel(dz)))))), "由坐标数组差分估算")
    return None, "未提供空间步长"


def _npz_origin_probe(bundle: zipfile.ZipFile, shapes: dict[str, tuple[int, ...]],
                      deep: bool, spatial: tuple[int, int, int] | None
                      ) -> tuple[tuple[float, float, float] | None, str]:
    if "origin" in shapes and shapes["origin"][:1] == (3,):
        arr = _load_array(bundle, "origin")
        if arr is not None:
            return tuple(float(v) for v in np.ravel(arr)[:3]), "NPZ origin 数组"  # type: ignore[return-value]
    if all(name in shapes and len(shapes[name]) == 1 for name in ("x", "y", "z")):
        x = _load_array(bundle, "x")
        y = _load_array(bundle, "y")
        z = _load_array(bundle, "z")
        if x is not None and y is not None and z is not None:
            return ((float(np.min(x)), float(np.min(y)), float(np.min(z))),
                    "由坐标数组最小值估算")
    if spatial:
        return (0.0, 0.0, 0.0), "默认原点到单元角点"
    return None, "未提供原点"


# ------------------------------------------------------------------------ load
class FieldReader:
    """Lazily loads arrays and computes derived variables on demand."""

    def __init__(self, path: str | Path, info: FieldSetInfo | None = None):
        self.path = Path(path.split("::")[0]) if info and info.container else Path(path)
        self.info = info or inspect_field_set(self.path)
        self._cache: dict[str, np.ndarray] = {}
        self._vti = None

    def _readable_path(self) -> Path:
        if not self.info.container:
            return self.path
        from .. import paths

        digest = hashlib.sha256(self.info.location.encode("utf-8")).hexdigest()[:16]
        target = paths.CACHE_DIR / "fields" / digest / Path(self.info.member).name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(self.info.container) as bundle:
                payload = bundle.read(self.info.member)
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(target)
        return target

    # -- raw
    def keys(self) -> list[str]:
        return list(self.info.keys)

    def raw(self, key: str) -> np.ndarray:
        if key in self._cache:
            return self._cache[key]
        array = self._read_raw(key)
        self._cache[key] = array
        return array

    def _read_raw(self, key: str) -> np.ndarray:
        if self.info.format == FORMAT_RAW:
            return self._read_raw_array(key)
        if self.info.format == FORMAT_VTI:
            import pyvista as pv

            if self._vti is None:
                self._vti = pv.read(str(self._readable_path()))
            if key in self._vti.cell_data:
                array = np.asarray(self._vti.cell_data[key])
            elif key in self._vti.point_data:
                array = np.asarray(self._vti.point_data[key])
            else:
                raise KeyError(f"array {key} not in {self.path.name}")
            # pyvista returns flat cell arrays; restore native (nx, ny, nz)
            shape = self.info.shape
            if shape and array.ndim == 1 and array.size == int(np.prod(shape)):
                array = array.reshape(tuple(shape), order="F")
            elif shape and array.ndim == 2 and array.shape[0] == int(np.prod(shape)):
                array = array.reshape((*shape, array.shape[1]), order="F")
            return array
        if self.info.npz_views:
            view = self.info.npz_views[key]
            with np.load(self._readable_path(), allow_pickle=False) as data:
                array = data[view["member"]]
            if view.get("magnitude"):
                array = np.linalg.norm(array, axis=-1)
            if "component" in view:
                array = array[..., view["component"]]
            if view.get("positive_face"):
                axis = "zyx".index(view["positive_face"])
                expected = list(self.info.shape[::-1])
                expected[axis] -= 1
                if array.shape != tuple(expected):
                    raise ValueError(f"内部面流量维度与网格不符 {key}")
                # Positive face of each lower-index cell. Outer face is not observed.
                widths = [(0, 0)] * 3
                widths[axis] = (0, 1)
                array = np.pad(array.astype(float,copy=False), widths, constant_values=np.nan)
            if view.get("aggregate_classes"):
                array = array.sum(axis=-1)
            return array.swapaxes(0, 2)  # signed publication ZYX -> desktop XYZ
        with np.load(self._readable_path(), allow_pickle=True) as data:
            return np.asarray(data[key])

    def _read_raw_array(self, key: str) -> np.ndarray:
        """Read a package ``*.raw`` array on demand (ZYX or XYZ contract)."""
        import zipfile
        from tempfile import NamedTemporaryFile

        from .. import paths

        spec = self.info.raw_arrays.get(key)
        if not spec:
            raise KeyError(f"raw array {key} is not declared for this field set")
        member = str(spec.get("member") or "")
        dtype = np.dtype(spec.get("dtype") or "uint8").newbyteorder("<")
        shape_zyx = tuple(int(v) for v in spec.get("shape_zyx") or ())
        axis_order = str(spec.get("axis_order") or "ZYX").upper()
        container = self.info.container or str(self.path).split("::")[0]
        digest = hashlib.sha256(
            f"{container}::{member}:{spec.get('sha256','')}".encode("utf-8")).hexdigest()[:16]
        cache_dir = paths.CACHE_DIR / "ct" / digest
        target = cache_dir / Path(member).name
        if not target.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            expected_hash = str(spec.get("sha256") or "")
            raw_hash = hashlib.sha256()
            with NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as output:
                temp = Path(output.name)
                try:
                    with zipfile.ZipFile(container) as bundle, bundle.open(member) as source:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            raw_hash.update(block)
                            output.write(block)
                    if len(expected_hash) == 64 and raw_hash.hexdigest() != expected_hash.lower():
                        raise ValueError(f"原生 CT 数组与导入记录不符：{key}")
                    output.close()
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
        array = np.fromfile(target, dtype=dtype)
        expected = int(np.prod(shape_zyx)) if shape_zyx else array.size
        if expected and array.size != expected:
            raise ValueError(
                f"raw array {key}: expected {expected} values, got {array.size}")
        if shape_zyx:
            array = array.reshape(shape_zyx)
            if axis_order == "ZYX":
                array = np.transpose(array, (2, 1, 0))  # -> (x, y, z)
        return array

    # -- derived
    def values(self, key: str) -> np.ndarray:
        if key in self.info.keys:
            return self.raw(key)
        if key == "darcy_flux_magnitude":
            return self._darcy_magnitude()
        if key == "mineral_total_mol":
            return self._sum_matching(("minerals_mol", "stock_mol"))
        if key == "dissolved_element_total_mol":
            return self._component_sum("dissolved_element_mol")
        if key == "solid_element_total_mol":
            return self._component_sum("solid_element_mol")
        if key == "effective_water_capacity_m3":
            return self._water_capacity()
        if key.startswith("mass_") and key.endswith("_g"):
            return self._mass_variable(key)
        raise KeyError(f"unknown variable {key}")

    def _darcy_magnitude(self) -> np.ndarray:
        if self.info.format != FORMAT_NPZ:
            raise KeyError("darcy magnitude requires face arrays in NPZ")
        arrays = {}
        with np.load(self._readable_path(), allow_pickle=True) as data:
            for name in ("qx", "qy", "qz"):
                if name in data:
                    arrays[name] = np.asarray(data[name], dtype=float)
        if len(arrays) != 3:
            raise KeyError("qx/qy/qz are not all present")
        def to_centres(face: np.ndarray, axis: int) -> np.ndarray:
            """Average staggered faces to cell centres along their normal axis."""
            count = face.shape[axis] + 1
            lo = np.take(face, 0, axis=axis)
            hi = np.take(face, -1, axis=axis)
            padded = np.concatenate(
                [np.expand_dims(lo, axis), face, np.expand_dims(hi, axis)], axis=axis)
            first = np.take(padded, np.arange(count), axis=axis)
            second = np.take(padded, np.arange(1, count + 1), axis=axis)
            return 0.5 * (first + second)
        # native G1 face arrays use ZYX storage: qz(nz-1,ny,nx), qy(nz,ny-1,nx),
        # qx(nz,ny,nx-1)
        cx = to_centres(arrays["qx"], 2)
        cy = to_centres(arrays["qy"], 1)
        cz = to_centres(arrays["qz"], 0)
        return np.sqrt(cx * cx + cy * cy + cz * cz)

    def _sum_matching(self, bases: Iterable[str]) -> np.ndarray:
        total = None
        for base in bases:
            if base in self.info.keys:
                arr = self.raw(base)
                if arr.ndim == 4:
                    summed = arr.sum(axis=-1)
                    total = summed if total is None else total + summed
        for key in self.info.keys:
            if key.startswith("mineral_") and key.endswith("_mol"):
                arr = self.raw(key)
                total = arr if total is None else total + arr
        if total is None:
            raise KeyError("no mineral arrays")
        return total

    def _component_sum(self, base: str) -> np.ndarray:
        if base in self.info.keys:
            arr = self.raw(base)
            return arr.sum(axis=-1) if arr.ndim == 4 else arr
        prefix = base.replace("_mol", "")
        total = None
        for key in self.info.keys:
            if key.startswith(prefix) and key.endswith("_mol"):
                arr = self.raw(key)
                total = arr if total is None else total + arr
        if total is None:
            raise KeyError(base)
        return total

    def _water_capacity(self) -> np.ndarray:
        porosity = self.raw("porosity")
        bulk = self.raw("bulk_m3") if "bulk_m3" in self.info.keys else np.ones_like(porosity)
        return porosity * bulk

    def _mass_variable(self, key: str) -> np.ndarray:
        # mass_<base>_<element>_g
        base, _, rest = key[len("mass_"):].partition("_")
        element = rest.rsplit("_", 1)[0]
        if base == "dissolved":
            source = "dissolved_element_mol"
        elif base == "solid":
            source = "solid_element_mol"
        else:
            source = f"{base}_element_mol"
        if source not in self.info.keys:
            raise KeyError(source)
        components = self.info.components.get(source, [])
        if element not in components:
            raise KeyError(f"{element} not in {source}")
        index = components.index(element)
        arr = self.raw(source)[..., index]
        return arr * ATOMIC_WEIGHT.get(element, 1.0)

    # -- geometry
    def cell_centres(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = np.asarray(self.info.shape or (0, 0, 0))
        origin = np.asarray(self.info.origin or (0.0, 0.0, 0.0))
        spacing = np.asarray(self.info.spacing or (1.0, 1.0, 1.0))
        offset = 0. if self.info.npz_views or self.info.raw_arrays or self.info.point_data else .5
        return tuple(origin[i] + (np.arange(shape[i]) + offset) * spacing[i] for i in range(3))


# ------------------------------------------------------------------ operations
def slice2d(array: np.ndarray, axis: str, index: int) -> np.ndarray:
    axis = axis.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(axis)
    if array.ndim < 3:
        raise ValueError("array is not spatial")
    index = max(0, min(index, array.shape["xyz".index(axis)] - 1))
    return np.take(array, index, axis="xyz".index(axis))


def probe(array: np.ndarray, i: int, j: int, k: int) -> Any:
    value = array[i, j, k]
    if isinstance(value, np.ndarray):
        return [float(v) for v in np.ravel(value)]
    return float(value)


def stats(array: np.ndarray, mask: np.ndarray | None = None,
          weights: np.ndarray | None = None) -> dict[str, float | int]:
    data = np.asarray(array, dtype=float)
    finite = np.isfinite(data)
    if mask is not None:
        finite &= np.broadcast_to(mask.astype(bool), data.shape)
    values = data[finite]
    if values.size == 0:
        return {"count": 0}
    result = {
        "count": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "sum": float(np.sum(values)),
    }
    if weights is not None:
        w = np.broadcast_to(np.asarray(weights, dtype=float), data.shape)[finite]
        if np.sum(w) > 0:
            result["weighted_mean"] = float(np.sum(values * w) / np.sum(w))
            result["weighted_sum"] = float(np.sum(values * w))
    return result


def difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise difference with an explicit shape check.

    No silent resampling: comparing runs at different native resolutions is a
    scientific decision, not an implementation detail.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"native shapes differ: {a.shape} vs {b.shape}; "
            "explicit resampling consent required")
    return a - b


def region_mask(shape: tuple[int, ...], *, i0: int = 0, i1: int | None = None,
                j0: int = 0, j1: int | None = None, k0: int = 0,
                k1: int | None = None) -> np.ndarray:
    mask = np.zeros(shape[:3], dtype=bool)
    mask[i0:i1, j0:j1, k0:k1] = True
    return mask
