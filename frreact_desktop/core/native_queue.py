"""Persistent native-window queue for the Qt desktop application.

The queue lets a user stage several real native windows (different projects,
packages or step controls) and let a single worker start them one after another.
State lives in ``var/runtime/native-queue.json``; every item links to the catalog
run id, isolated workspace and the real native ledger written by the engine.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .catalog import Catalog
from .object_model import utc_now
from .production_runner import NativeWindowRunner, NativeWindowSpec

ROOT = Path(__file__).resolve().parents[2]
QUEUE_PATH = ROOT / "var" / "runtime" / "native-queue.json"


def spec_to_dict(spec: NativeWindowSpec) -> dict:
    data = asdict(spec)
    data["package"] = str(spec.package)
    data["workspace"] = str(spec.workspace) if spec.workspace else None
    return data


def spec_from_dict(data: dict) -> NativeWindowSpec:
    return NativeWindowSpec(
        project_id=data["project_id"], package=Path(data["package"]),
        duration_s=float(data["duration_s"]), max_step_s=float(data["max_step_s"]),
        run_id=data.get("run_id") or "",
        stop_after_accepted=int(data.get("stop_after_accepted") or 1),
        initial_step_s=float(data.get("initial_step_s") or 0.8),
        min_step_s=float(data.get("min_step_s") or 0.1),
        acceptance_mode=data.get("acceptance_mode") or "research_exploration",
        coupling_strategy=data.get("coupling_strategy") or "strict_iterative",
        target_inlet_m3_s=data.get("target_inlet_m3_s"),
        workspace=Path(data["workspace"]) if data.get("workspace") else None,
        title=data.get("title") or "")


class NativeQueue:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or QUEUE_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        if not self.path.is_file():
            return {"schema": "frreact.native-window-queue/1", "items": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"schema": "frreact.native-window-queue/1", "items": []}
        data.setdefault("items", [])
        return data

    def _save(self, data: dict) -> None:
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def list(self) -> list[dict]:
        return list(self._load()["items"])

    def add(self, spec: NativeWindowSpec, *, note: str = "") -> dict:
        data = self._load()
        item = {
            "id": f"q{len(data['items']) + 1:04d}-{utc_now().replace(':', '').replace('-', '')}",
            "status": "queued", "created": utc_now(), "updated": utc_now(),
            "note": note, "spec": spec_to_dict(spec), "run_id": "", "workspace": "",
        }
        data["items"].append(item)
        self._save(data)
        return item

    def update(self, item_id: str, **changes) -> dict | None:
        data = self._load()
        for item in data["items"]:
            if item["id"] == item_id:
                item.update(changes)
                item["updated"] = utc_now()
                self._save(data)
                return item
        return None

    def next_queued(self) -> dict | None:
        for item in self._load()["items"]:
            if item.get("status") == "queued":
                return item
        return None

    def submit_next(self, catalog: Catalog, *, publish: bool = True) -> dict:
        item = self.next_queued()
        if item is None:
            return {"ok": False, "message": "队列中没有等待的任务"}
        spec = spec_from_dict(item["spec"])
        self.update(item["id"], status="running")
        runner = NativeWindowRunner(catalog)
        result = runner.submit(spec, publish=publish)
        if result.get("run_id"):
            row = catalog.get_run(result["run_id"])
            workspace = row["output_dir"] if row else ""
            self.update(item["id"],
                        status="paused" if result.get("ok") and
                        (result.get("progress") or {}).get("state") == "paused_at_checkpoint"
                        else ("completed" if result.get("ok") else "failed"),
                        run_id=result["run_id"], workspace=workspace)
        else:
            self.update(item["id"], status="failed")
        return {"ok": bool(result.get("ok")), "item": item["id"], "result": result}
