"""Deterministic synthetic solver used for end-to-end workflow verification.

This solver is **not** a scientific kernel.  It exists so that the desktop
workflow (submit -> queue -> run -> pause -> resume -> results -> analysis) can
be exercised without starting any real MPI/PETSc/PhreeqcRM calculation, as
required during the night shift.  Every run it produces is tagged
``kind=synthetic`` and carries a manifest field saying so.

The file formats it writes are the same native formats the real kernels write
(VTI cell fields, staggered face NPZ, manifest with artifact hashes), so the
reader/analysis/3D layers under test are exactly the production code paths.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .catalog import Catalog
from .fields import inspect_field_set
from .object_model import (
    Artifact, FieldSet, RunStatus, sha256_file, stable_id, utc_now,
)

ProgressFn = Callable[[str, float], None]
PauseFn = Callable[[], bool]
CancelFn = Callable[[], bool]


@dataclass
class StageSpec:
    fluid: str
    temperature_C: float
    duration_s: float
    duration_label: str = ""


class SyntheticSolver:
    def __init__(self, catalog: Catalog, run_id: str, request: dict[str, Any],
                 project_dir: Path, *, progress: ProgressFn | None = None,
                 pause_requested: PauseFn | None = None,
                 cancelled: CancelFn | None = None):
        self.catalog = catalog
        self.run_id = run_id
        self.request = request
        self.project_dir = Path(project_dir)
        self.run_dir = self.project_dir / "runs" / run_id
        self.fields_dir = self.run_dir / "fields"
        self._progress = progress or (lambda message, fraction: None)
        self._pause = pause_requested or (lambda: False)
        self._cancel = cancelled or (lambda: False)
        self.stages = self._stages()
        self.n = max(8, min(64, int(request.get("grid") or 16)))
        self.spacing = 1.0e-4
        self.origin = (-self.n * self.spacing / 2, -self.n * self.spacing / 2,
                       -self.n * self.spacing / 2)
        self.minerals = ["Quartz", "Calcite", "Muscovite", "Albite", "Pyrite"]
        self.elements = ["Na", "K", "Ca", "Mg", "Si", "Sr", "C", "S"]
        self.state = self._load_checkpoint()
        self.state.setdefault("stage_index", 0)
        self.state.setdefault("step", 0)
        self.state.setdefault("time_s", 0.0)
        self.state.setdefault("mineral_inventory", [120.0, 45.0, 30.0, 80.0, 12.0])
        self.state.setdefault("porosity_mean", 0.12)
        self.state.setdefault("pH", 6.4)
        self._started_at = time.time()

    def _log(self, message: str) -> None:
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / "logs").mkdir(exist_ok=True)
            with (self.run_dir / "logs" / "run.log").open("a", encoding="utf-8") as handle:
                handle.write(f"{utc_now()} {message}\n")
        except OSError:
            pass

    # ------------------------------------------------------------------ setup
    def _stages(self) -> list[StageSpec]:
        raw = self.request.get("stages") or []
        stages: list[StageSpec] = []
        for index, item in enumerate(raw):
            if isinstance(item, dict):
                stages.append(StageSpec(
                    fluid=str(item.get("fluid") or f"F{index + 1}"),
                    temperature_C=float(item.get("temperature_C") or 25.0),
                    duration_s=float(item.get("duration_s") or 3.15576e9),
                    duration_label=str(item.get("duration_label") or ""),
                ))
        if not stages:
            stages = [
                StageSpec("A", 280.0, 3.15576e9, "0–100 yr"),
                StageSpec("MIX2", 265.0, 3.15576e9, "100–200 yr"),
                StageSpec("B", 300.0, 3.15576e9, "200–300 yr"),
            ]
        return stages

    def _load_checkpoint(self) -> dict[str, Any]:
        path = self.run_dir / "checkpoint.json"
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
        return {}

    def _save_checkpoint(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        payload = dict(self.state)
        payload.update({"updated": utc_now(), "grid": self.n})
        (self.run_dir / "checkpoint.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ arrays
    def _grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.n
        z, y, x = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
        return x.astype(float), y.astype(float), z.astype(float)

    def _fields_for_stage(self, index: int, stage: StageSpec,
                          progress_fraction: float) -> dict[str, np.ndarray]:
        n = self.n
        x, y, z = self._grid()
        normalised = (x + 0.5) / n
        # advective front moves with the stage; heat and pH follow the fluid
        front = min(0.98, 0.12 + 0.82 * (index + 1) / max(1, len(self.stages)))
        front += 0.25 * progress_fraction
        front = min(0.98, front)
        arrival = 1.0 / (1.0 + np.exp(-(front - normalised) * 14.0))
        temperature = stage.temperature_C - 18.0 * (1.0 - arrival) - 6.0 * (normalised - 0.5)
        fluid_ph = {"A": 4.9, "B": 7.1, "MIX1": 6.2, "MIX2": 5.6}.get(stage.fluid, 6.4)
        pH = self.state["pH"] + (fluid_ph - self.state["pH"]) * arrival
        pH = np.clip(pH + 0.15 * np.sin(2 * math.pi * normalised), 2.0, 11.0)
        porosity = np.clip(self.state["porosity_mean"] + 0.02 * np.sin(3 * x / n)
                           + 0.015 * arrival, 0.02, 0.6)
        pressure = 19.0e6 - 2.4e6 * (1.0 - arrival) + 1.2e5 * np.cos(2 * math.pi * y / n)
        inventory = np.asarray(self.state["mineral_inventory"], dtype=float)
        # finite mineral inventory dissolves with cumulative fluid contact
        consumption = np.clip(0.35 * arrival * (index + 1), 0.0, 0.85)
        minerals = np.zeros((n, n, n, len(self.minerals)), dtype=float)
        for m_index, total in enumerate(inventory):
            minerals[..., m_index] = total * (1.0 - consumption) * (
                0.6 + 0.4 * np.cos(0.5 * m_index + 2 * math.pi * normalised))
        dissolved = np.zeros((n, n, n, len(self.elements)), dtype=float)
        for e_index, _element in enumerate(self.elements):
            dissolved[..., e_index] = (0.01 + 0.004 * e_index) * arrival * (
                0.8 + 0.2 * np.sin(0.4 * x + e_index))
        solid = minerals.sum(axis=-1)[..., None] * np.linspace(0.02, 0.08, len(self.elements))
        gas_saturation = np.clip(0.08 + 0.05 * np.cos(2 * math.pi * normalised), 0.0, 0.5)
        water_kg = porosity * (self.spacing ** 3) * 1000.0
        inlet = {f"inlet_{stage.fluid}_kg": arrival * 1.2}
        qx = arrival * 2.8e-16 * np.cos(math.pi * normalised)
        fields: dict[str, np.ndarray] = {
            "pH": pH, "pe": np.full_like(pH, -2.5), "pressure_Pa": pressure,
            "porosity": porosity, "gas_saturation": gas_saturation,
            "water_kg": water_kg, "temperature_C": temperature,
            "minerals_mol": minerals, "dissolved_element_mol": dissolved,
            "solid_element_mol": solid,
        }
        fields.update(inlet)
        fields["_faces_qx"] = qx[:, :, :-1][..., None] if qx.ndim == 3 else qx
        # face fluxes in native ZYX storage: qz(nz-1,ny,nx), qy(nz,ny-1,nx), qx(nz,ny,nx-1)
        flux = qx / max(1e-30, float(np.max(np.abs(qx)))) * 2.6e-16
        fields["_faces"] = {
            "qx": flux[:, :, :-1],
            "qy": np.transpose(flux, (0, 2, 1))[:, :-1, :],
            "qz": np.transpose(flux, (2, 1, 0))[:-1, :, :],
        }
        return fields

    # ------------------------------------------------------------------- write
    def _write_vti(self, path: Path, fields: dict[str, np.ndarray]) -> None:
        import pyvista as pv

        n = self.n
        grid = pv.ImageData(dimensions=(n + 1, n + 1, n + 1))
        grid.spacing = (self.spacing, self.spacing, self.spacing)
        grid.origin = self.origin
        component_names = {
            "minerals_mol": ("mineral_{}_mol", self.minerals),
            "dissolved_element_mol": ("dissolved_element_{}_mol", self.elements),
            "solid_element_mol": ("solid_element_{}_mol", self.elements),
        }
        for key, array in fields.items():
            if key.startswith("_"):
                continue
            if array.ndim == 3:
                grid.cell_data[key] = np.ascontiguousarray(array).ravel(order="F")
            elif array.ndim == 4:
                template, names = component_names.get(
                    key, (key + "[{}]", [str(i) for i in range(array.shape[-1])]))
                for comp in range(array.shape[-1]):
                    name = template.format(names[comp]) if "{}" in template else template
                    grid.cell_data[name] = np.ascontiguousarray(
                        array[..., comp]).ravel(order="F")
        path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(str(path))

    def _write_npz(self, path: Path, fields: dict[str, np.ndarray]) -> None:
        payload: dict[str, np.ndarray] = {}
        for key, array in fields.items():
            if key.startswith("_"):
                continue
            payload[key] = array
        payload["mineral_names"] = np.asarray(self.minerals)
        payload["element_names"] = np.asarray(self.elements)
        payload["gas_names"] = np.asarray(["H2O", "CO2", "CH4", "H2S", "N2", "O2"])
        np.savez_compressed(path, **payload)

    def _write_faces(self, path: Path, faces: dict[str, np.ndarray]) -> None:
        np.savez_compressed(path, **faces)

    def _manifest(self) -> dict[str, Any]:
        artifacts: list[dict[str, Any]] = []
        for path in sorted(self.fields_dir.glob("*")):
            if path.is_file():
                artifacts.append({
                    "path": str(path.relative_to(self.run_dir)),
                    "kind": "field",
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                })
        return {
            "schema": "frreact.desktop-sandbox/1",
            "project_id": self.request.get("project_id"),
            "run_id": self.run_id,
            "scenario_id": self.request.get("scenario_id"),
            "run_type": "synthetic-demo",
            "title": self.request.get("title") or "合成演示计算",
            "status": "RUNNING" if not self._cancel() else "FAILED",
            "solver_version": "Synthetic demo solver (NOT scientific)",
            "software_version": "FRReact Desktop preview",
            "creation_time": utc_now(),
            "output_directory": str(self.run_dir),
            "artifacts": artifacts,
            "parameters": {
                "schedule": {
                    "grid": self.n,
                    "stages": [
                        {"fluid": stage.fluid, "temperature_C": stage.temperature_C,
                         "duration_s": stage.duration_s}
                        for stage in self.stages
                    ],
                },
                "synthetic": True,
                "disclaimer": "演示数据，不得用于科研结论",
            },
        }

    # ------------------------------------------------------------------- run
    def run(self) -> str:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._log(f"synthetic solver start grid={self.n} stages={len(self.stages)}")
        self._progress("准备合成演示求解器", 0.02)
        total_steps = max(1, len(self.stages))
        start = int(self.state.get("stage_index", 0))
        for index in range(start, len(self.stages)):
            if self._cancel():
                self._finish(RunStatus.FAILED, "用户取消")
                return "failed"
            if index > start and self._pause():
                self.state["stage_index"] = index
                self._save_checkpoint()
                self._finish(RunStatus.PAUSED, "用户请求暂停")
                return "paused"
            stage = self.stages[index]
            self._log(f"stage {index + 1}/{len(self.stages)} fluid={stage.fluid} "
                      f"T={stage.temperature_C:.1f}C duration_s={stage.duration_s:g}")
            self._progress(f"阶段 {stage.fluid} · {stage.temperature_C:.0f} °C", 0.05 + 0.85 * index / total_steps)
            # simulate the stage in three sub-steps so pause works mid-stage
            for substep in range(3):
                if self._pause() and not (index == start and substep == 0):
                    self.state["stage_index"] = index
                    self._save_checkpoint()
                    self._finish(RunStatus.PAUSED, "用户请求暂停")
                    return "paused"
                fields = self._fields_for_stage(index, stage, (substep + 1) / 3)
                time.sleep(0.15)  # keep the UI responsive; no real compute
                self.state["time_s"] = float(self.state.get("time_s", 0.0)) + stage.duration_s / 3
            stage_key = stage.fluid.replace(" ", "_")
            vti = self.fields_dir / f"{stage_key}.vti"
            npz = self.fields_dir / f"{stage_key}.npz"
            faces = self.fields_dir / f"{stage_key}-faces.npz"
            self._write_vti(vti, fields)
            self._write_npz(npz, fields)
            self._write_faces(faces, fields["_faces"])
            self.state["stage_index"] = index + 1
            self.state["step"] = int(self.state.get("step", 0)) + 1
            self.state["pH"] = float(np.mean(fields["pH"]))
            self.state["mineral_inventory"] = [
                float(fields["minerals_mol"][..., m].mean()) for m in range(len(self.minerals))]
            self._save_checkpoint()
            self._log(f"stage {stage.fluid} written: {vti.name}, {npz.name}, {faces.name}")
            cumulative = sum(s2.duration_s for s2 in self.stages[:index + 1])
            self._register_stage_fields(stage, vti, npz, faces, cumulative)
        manifest = self._manifest()
        manifest["status"] = "COMPLETED"
        (self.run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        self._finish(RunStatus.COMPLETED, "")
        self._log("synthetic solver completed")
        self._progress("合成演示计算完成", 1.0)
        return "completed"

    def _register_stage_fields(self, stage: StageSpec, vti: Path, npz: Path,
                               faces: Path, time_s: float = 0.0) -> None:
        from .fields import inspect_field_set

        for path in (vti, faces):
            info = inspect_field_set(path, stage=stage.fluid, deep=False)
            if not info.keys:
                continue
            field_set = FieldSet(
                id=stable_id("fld", self.run_id, str(path)), run_id=self.run_id,
                name=path.name,
                title=f"{stage.fluid} · {'VTI' if path.suffix == '.vti' else '面通量'}",
                path=str(path), format=info.format, stage=stage.fluid,
                time_s=time_s, shape=info.shape, origin=info.origin, spacing=info.spacing,
                meta={"spacing_evidence": info.spacing_evidence,
                      "origin_evidence": info.origin_evidence, "synthetic": True},
            )
            self.catalog.upsert_field_set(field_set)
            for descriptor in info.descriptors():
                descriptor.field_set_id = field_set.id
                self.catalog.upsert_variable(descriptor)

    def _finish(self, status: RunStatus, reason: str) -> None:
        manifest = self._manifest()
        manifest["status"] = status.value
        manifest["error"] = reason or None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        params = self.catalog.run_params(self.run_id)
        params["actual_resources"] = {
            "elapsed_s": round(time.time() - self._started_at, 3),
            "grid": self.n,
            "stages": len(self.stages),
            "solver": "Synthetic demo solver (NOT scientific)",
            "finished": utc_now(),
        }
        self.catalog.execute(
            "UPDATE runs SET status=?, error=?, accepted_s=?, updated=?, output_dir=?,"
            " manifest_path=?, params_json=? WHERE id=?",
            (status.value, reason, self.state.get("time_s"),
             utc_now(), str(self.run_dir), str(self.run_dir / "run_manifest.json"),
             json.dumps(params, ensure_ascii=False), self.run_id))
        self.catalog.audit("synthetic_run", "run", self.run_id,
                           {"status": status.value, "reason": reason})


def execute_synthetic_run(catalog: Catalog, run_id: str, request: dict[str, Any],
                          project_dir: Path, *, progress: ProgressFn | None = None,
                          pause_requested: PauseFn | None = None,
                          cancelled: CancelFn | None = None) -> str:
    solver = SyntheticSolver(catalog, run_id, request, project_dir,
                             progress=progress, pause_requested=pause_requested,
                             cancelled=cancelled)
    return solver.run()
