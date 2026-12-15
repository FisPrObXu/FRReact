"""Experimental generic A0 builder for the Qt desktop.

A brand-new A-end structure package only carries geometry/labels.  Turning it
into an executable native package needs the class-level model configuration
(porosity, finite mineral inventory, hydraulics, fluids, thermodynamic basis).
The shared initialization module already rebuilds the *spatial* side of a
package from a label volume while inheriting those class parameters from a
template package; this module exposes that validated path as a small,
project-scoped service with explicit inputs.

It is deliberately marked experimental: the template package defines the class
ids/mineral basis/fluid recipe, so a new sample may only be built when its label
classes are compatible with the template.  The builder runs in the analysis
environment with the production runtime on PYTHONPATH, exactly like the native
window runner, and writes a progress JSON next to the destination package.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .object_model import utc_now
from .production_runner import ROOT, DRIVER_DIR, RUNTIME_PARTS

BUILDER = DRIVER_DIR / "initial_state.py"
DEFAULT_TEMPLATE = ROOT / "var/qualified-ct/a0-template"
BUILD_ROOT = ROOT / "research" / "_runtime" / "a0-builds"
ANALYSIS_PYTHON = ROOT / "var/runtime/analysis/venv/bin/python"


@dataclass(frozen=True)
class A0BuildSpec:
    project_id: str
    template_package: Path
    labels: Path
    shape_zyx: tuple[int, int, int]
    label: str = ""
    coordinate_frame: Path | None = None

    def destination(self) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in self.project_id)
        return BUILD_ROOT / f"{safe}-{utc_now().replace(':', '').replace('-', '')}"


def probe(spec: A0BuildSpec) -> dict:
    problems: list[str] = []
    if not BUILDER.is_file():
        problems.append(f"构建脚本缺失：{BUILDER}")
    template = Path(spec.template_package)
    try:
        payload = json.loads((template / "a0-input.json").read_bytes())
        config = payload["parameters"]["config"]["chemistry"]
        if (payload["schema"] != "frreact.a0-input/1" or not config["mineral_order"]
                or set(config["equilibrium_phases"]) != set(config["mineral_order"])
                or config.get("dissolve_only_phases") or config.get("kinetic_phases")
                or not (template / "database.dat").is_file()):
            raise ValueError("需使用已声明全部矿相参加双向平衡的输入模板")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        problems.append(f"A0 输入预检未通过：{template} · {exc}")
    labels = Path(spec.labels)
    if not labels.is_file():
        problems.append(f"A 端标签文件不存在：{labels}")
    else:
        expected = int(spec.shape_zyx[0]) * int(spec.shape_zyx[1]) * int(spec.shape_zyx[2])
        if labels.stat().st_size != expected:
            problems.append(
                f"标签体积大小 {labels.stat().st_size} 字节与声明形状 "
                f"{spec.shape_zyx}（{expected} 字节）不一致")
    if spec.coordinate_frame is not None:
        try:
            frame = json.loads(spec.coordinate_frame.read_bytes())
            if (tuple(frame["shape_zyx"]) != spec.shape_zyx or frame["axis_order"] != "ZYX"
                    or frame["length_unit"] != "m"):
                raise ValueError("坐标必须覆盖标签形状并使用 ZYX 轴和米")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            problems.append(f"CT 坐标预检未通过 · {exc}")
    if not ANALYSIS_PYTHON.is_file():
        problems.append(f"分析环境 Python 不存在：{ANALYSIS_PYTHON}")
    destination = spec.destination()
    if not str(destination.resolve()).startswith(str(BUILD_ROOT.resolve())):
        problems.append("构建目的目录必须位于 research/_runtime/a0-builds 下")
    try:
        import phreeqcrm  # noqa: F401
        geochemistry = True
    except Exception:  # noqa: BLE001
        geochemistry = False
    return {
        "ok": not problems, "problems": problems, "builder": str(BUILDER),
        "template": str(template), "labels": str(labels), "shape_zyx": list(spec.shape_zyx),
        "destination": str(destination),
        "analysis_python": str(ANALYSIS_PYTHON),
        "geochemistry_in_ui_env": geochemistry,
        "note": "构建在分析环境+生产运行路径下执行，模板定义类级参数；标签类别需与模板兼容。",
    }


def build(spec: A0BuildSpec, *, timeout_s: int = 3600) -> dict:
    audit = probe(spec)
    if not audit["ok"]:
        return {"ok": False, "audit": audit, "message": "；".join(audit["problems"])}
    destination = Path(audit["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(part) for part in (ROOT, *RUNTIME_PARTS))
    env.setdefault("OMP_NUM_THREADS", "1")
    command = [str(ANALYSIS_PYTHON), "-B", str(BUILDER), str(destination),
               "--template", str(spec.template_package),
               "--labels", str(spec.labels),
               "--shape", *(str(int(v)) for v in spec.shape_zyx)]
    if spec.coordinate_frame is not None:
        command.extend(("--coordinate-frame", str(spec.coordinate_frame)))
    progress = {"schema": "frreact.a0-build/1", "state": "submitting",
                "project_id": spec.project_id, "label": spec.label,
                "command": command, "destination": str(destination),
                "started_at": utc_now(), "finished_at": None, "returncode": None,
                "log_tail": ""}
    log_path = destination / "build.log"
    progress_path = destination / "build-progress.json"
    progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    try:
        with log_path.open("wb") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, timeout=timeout_s, check=False)
        returncode = completed.returncode
    except subprocess.TimeoutExpired:
        returncode = -9
    package = destination / "package"
    progress.update({
        "state": "completed" if returncode == 0 and package.is_dir() else "failed",
        "returncode": returncode, "finished_at": utc_now(),
        "package": str(package) if package.is_dir() else "",
        "log_tail": _tail(log_path, 4000),
    })
    progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    return {"ok": progress["state"] == "completed", "audit": audit,
            "progress": progress, "destination": str(destination)}


def status(destination: str | Path) -> dict:
    path = Path(destination) / "build-progress.json"
    if not path.is_file():
        return {"found": False, "destination": str(destination)}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["found"] = True
    return data


def _tail(path: Path, limit: int) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - limit))
        return handle.read().decode("utf-8", "replace")
