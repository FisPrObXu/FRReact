#!/usr/bin/env python3
"""Read-only access to one project's scientific inputs and migrated runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from project_results import ProjectResultStore
from project_results.label_layers import label_path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ProjectFigureData:
    """All figure inputs for one project/run, with explicit provenance."""

    def __init__(self, project_id: str, run_id: str | None = None,
                 root: Path | None = None):
        self.store = ProjectResultStore(root)
        self.root = self.store.root
        self.project_id = project_id
        self.project_dir = self.store.project_dir(project_id)
        if not self.project_dir.is_dir():
            raise FileNotFoundError(f"project not found: {self.project_dir}")
        self.receipt_path = self.project_dir / "input" / "import_receipt.json"
        if not self.receipt_path.is_file():
            raise FileNotFoundError(f"project has no import receipt: {self.project_dir}")
        self.receipt = json.loads(self.receipt_path.read_text(encoding="utf-8"))
        self.a_root = self.project_dir / self.receipt["a_package_root"]
        self.shape = tuple(int(v) for v in self.receipt["shape_zyx"])
        self.spacing = tuple(float(v) for v in self.receipt["spacing_m_xyz"])
        self.origin = tuple(float(v) for v in self.receipt["origin_m_xyz"])
        self.run_id = run_id
        self.run_dir = self.store.run_dir(project_id, run_id) if run_id else None
        self._cache: dict[str, np.ndarray] = {}
        self._field: dict | None = None

    # ---------------------------------------------------------------- arrays
    def array(self, relative: str, dtype: str) -> np.ndarray:
        if relative in self._cache:
            return self._cache[relative]
        path = self.a_root / relative
        data = np.fromfile(path, dtype=dtype)
        if data.size != int(np.prod(self.shape)):
            raise ValueError(f"{relative}: {data.size} values != {np.prod(self.shape)}")
        arr = data.reshape(self.shape)  # ZYX
        self._cache[relative] = arr
        return arr

    def gray(self) -> np.ndarray:
        return self.array("arrays/roi_gray.uint16.raw", np.uint16)

    def hydraulic(self) -> np.ndarray:
        return self._class_layer("hydraulic_domain_labels")

    def rock_phase(self) -> np.ndarray:
        return self._class_layer("rock_phase_labels")

    def _class_layer(self, stem):
        arrays = self.receipt.get("arrays", {})
        name = label_path(arrays, stem)
        source_type = arrays.get(name, {}).get("dtype") or Path(name).suffixes[-2][1:]
        dtype = np.dtype(source_type).newbyteorder("<")
        return self.array(name, dtype)

    def roi_mask(self) -> np.ndarray:
        return self.array("arrays/roi_mask.uint8.raw", np.uint8)

    def hydraulic_counts(self) -> dict:
        ids, counts = np.unique(self.hydraulic(), return_counts=True)
        return {str(i): 0 for i in range(6)} | {str(i): int(n) for i,n in zip(ids, counts, strict=True)}

    def domain_names(self) -> dict:
        declared=(self.receipt.get('hydraulic_domain') or {}).get('domains') or []
        if declared:
            return {int(d['hydraulic_domain_id']):d['domain_name'] for d in declared}
        return {1: "Resolved void", 2: "High-K porous", 3: "Low-K porous",
                4: "Impermeable solid", 5: "Uncertain"}

    # ------------------------------------------------------------------- runs
    def run_manifest(self) -> dict:
        if not self.run_dir:
            raise ValueError("no run selected")
        path = self.run_dir / "run_manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def field_run(self) -> tuple[Path, dict]:
        if self._field:
            return self._field["path"], self._field["meta"]
        selected = self.run_manifest()
        source_id = selected.get("parameters", {}).get("source_field_run_id") or selected.get("context", {}).get("source_field_run_id")
        if source_id:
            source = self.store.read_manifest(self.project_id, source_id)
            if source.get("scenario_id") != selected.get("scenario_id"):
                raise ValueError("source field scenario does not match selected run")
            candidates = [self.store.run_dir(self.project_id, source_id)]
        elif selected.get('context', {}).get('flow_field'):
            candidates = [self.run_dir]
        else:
            candidates = [self.store.run_dir(self.project_id, r["run_id"])
                          for r in self.store.list_runs(self.project_id)
                          if r.get("scenario_id") == selected.get("scenario_id")
                          and list(self.store.run_dir(self.project_id, r["run_id"]).rglob("m0_velocity.npz"))]
        if len(candidates) != 1:
            raise ValueError("select an unambiguous source_field_run_id for this scenario")
        run = candidates[0]
        manifest = self.store.read_manifest(self.project_id, run.name)
        context = manifest.get('context') or {}
        npz = (run/context['flow_field']) if context.get('flow_field') else next(run.rglob("m0_velocity.npz"))
        meta_path = (run/context['flow_metadata']) if context.get('flow_metadata') else next(run.rglob("M0_FIELD.json"))
        if run.resolve() not in npz.resolve().parents or run.resolve() not in meta_path.resolve().parents:
            raise ValueError('field reference escapes selected source run')
        self._field = {"path": npz.parent, "meta": json.loads(meta_path.read_text(encoding="utf-8")),
                       "npz": npz, "meta_path": meta_path}
        return npz.parent, self._field["meta"]

    def convergence_root(self) -> Path:
        selected = self.run_manifest()
        source_id = selected.get("parameters", {}).get("convergence_run_id")
        if not source_id:
            raise ValueError("Fig05 requires an explicit project-owned convergence_run_id")
        source = self.store.read_manifest(self.project_id, source_id)
        if source.get("scenario_id") != selected.get("scenario_id"):
            raise ValueError("convergence scenario does not match selected run")
        return self.store.run_dir(self.project_id, source_id) / "solver"

    def m0_arrays(self) -> dict:
        _, meta = self.field_run()
        npz = self._field["npz"]
        with np.load(npz, allow_pickle=False) as z:
            data = {k: np.asarray(z[k]) for k in z.files}
        cc = meta.get("coordinate_contract") or {}
        data["spacing_xyz"] = tuple(cc.get("spacing_xyz_m") or self.spacing)
        data["origin_xyz"] = tuple(cc.get("origin_xyz_m") or self.origin)
        data["meta"] = meta
        data["npz_path"] = npz
        return data

    # ------------------------------------------------------------- provenance
    def provenance(self) -> dict:
        files = {
            "import_receipt": self.receipt_path,
            "geometry": self.project_dir / self.receipt.get("geometry", ""),
        }
        for key, rel in (("ct", "arrays/roi_gray.uint16.raw"),
                         ("hydraulic", "arrays/hydraulic_domain_labels.uint8.raw"),
                         ("mask", "arrays/roi_mask.uint8.raw")):
            files[key] = self.a_root / rel
        out = {}
        for key, path in files.items():
            if path.is_file():
                out[key] = {"path": str(path), "sha256": sha256(path),
                            "size_bytes": path.stat().st_size}
        return out

    def physical_extent_mm(self) -> tuple[float, float]:
        return (self.shape[2] * self.spacing[0] * 1e3,
                self.shape[1] * self.spacing[1] * 1e3)
