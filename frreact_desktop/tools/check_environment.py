#!/usr/bin/env python3
"""Environment check for FRReact Desktop (read-only, no scientific side effects)."""
from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYDEPS = Path(os.environ.get("FRREACT_PYDEPS", str(ROOT / ".pydeps")))
for path in (str(ROOT), str(PYDEPS)):
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ.setdefault("FRREACT_DESKTOP_HOME", str(ROOT))
os.environ.setdefault("FRREACT_PYDEPS", str(PYDEPS))


def _module_missing(names: tuple[str, ...]) -> list[str]:
    import importlib.util

    return [name for name in names if importlib.util.find_spec(name) is None]


def _reexec_with_desktop_python() -> None:
    """Re-exec with the validated research venv when invoked as /usr/bin/python3.

    Direct execution via ``#!/usr/bin/env python3`` must not silently check the
    wrong system interpreter.  The research venv provides VTK/NumPy/Matplotlib/
    PyVista; ``.pydeps`` provides PySide6.
    """
    required = ("PySide6", "vtk", "numpy", "matplotlib")
    if not _module_missing(required):
        return
    if os.environ.get("FRREACT_ENV_REEXEC") == "1":
        return
    candidates = [
        os.environ.get("FRREACT_PYTHON", ""),
        str(ROOT / ".venv-desktop" / "bin" / "python"),
        str(ROOT.parent / 'var' / 'runtime/analysis' / "venv" / "bin" / "python"),
        "./var/runtime/analysis/venv/bin/python",
    ]
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        # Do not resolve symlinks here: a venv python is commonly a symlink to
        # /usr/bin/python3; executing the venv path activates its site-packages.
        if str(Path(candidate)) == str(Path(sys.executable)):
            continue
        env = dict(os.environ)
        env["FRREACT_ENV_REEXEC"] = "1"
        env["PYTHONPATH"] = f"{ROOT}:{PYDEPS}" + (
            f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
        os.execve(candidate, [candidate, str(Path(__file__).resolve()),
                              *sys.argv[1:]], env)
    print("! 当前解释器缺少桌面依赖，且未找到科研 venv；"
          "请检查 ./var/runtime/analysis/venv", file=sys.stderr)


_reexec_with_desktop_python()

OK = "✓"
WARN = "!"
FAIL = "✗"
problems: list[str] = []
warnings: list[str] = []


def line(status: str, label: str, detail: str = "") -> None:
    print(f"{status} {label:<32} {detail}")
    if status == FAIL:
        problems.append(label)
    elif status == WARN:
        warnings.append(label)


def check_python() -> None:
    version = sys.version_info
    line(OK if version >= (3, 10) else FAIL, "Python",
         f"{version.major}.{version.minor}.{version.micro} ({sys.executable})")


def check_module(name: str, required: bool = True) -> None:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "")
        line(OK, f"Python 模块 {name}", str(version))
    except Exception as exc:  # noqa: BLE001
        line(FAIL if required else WARN, f"Python 模块 {name}", str(exc))


def check_display() -> None:
    wslg = Path("/mnt/wslg").is_dir()
    display = os.environ.get("DISPLAY", "")
    wayland = os.environ.get("WAYLAND_DISPLAY", "")
    if wslg:
        line(OK, "WSLg", "检测到 /mnt/wslg")
    else:
        line(WARN, "WSLg", "当前发行版未提供 /mnt/wslg")
    if display:
        socket_ok = Path(f"/tmp/.X11-unix/X{display.split(':')[-1]}").exists()
        line(OK if socket_ok else WARN, "X11 DISPLAY", display + ("" if socket_ok else "（套接字不可见）"))
    else:
        line(WARN, "X11 DISPLAY",
             "未设置（使用 ./scripts/frreact-desktop 一键启动；或 source scripts/start_local_display.sh）")
    if wayland:
        line(OK, "Wayland", wayland)
    local_socket = Path("/tmp/.X11-unix/X99")
    if local_socket.exists():
        line(OK, "本地开发显示 :99", "可用")


def check_paths() -> None:
    from frreact_desktop import paths

    paths.ensure_dirs()
    layout = paths.describe_layout()
    catalog = paths.CATALOG_PATH
    try:
        catalog.parent.mkdir(parents=True, exist_ok=True)
        probe = catalog.parent / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
        line(OK, "桌面数据目录可写", str(paths.VAR_DIR))
    except OSError as exc:
        line(FAIL, "桌面数据目录", str(exc))
    registry = paths.database_registry_path()
    line(OK if registry.is_file() else WARN, "数据库登记表", str(registry))
    for label, roots in (("本地项目存储", paths.local_project_roots()),
                         ("外部项目存储", paths.external_project_roots()),
                         ("实验计划目录", paths.campaign_roots())):
        existing = [str(p) for p in roots if p.is_dir()]
        line(OK if existing else WARN, label, ", ".join(existing) if existing else "未发现")
    free = shutil.disk_usage(str(ROOT))
    line(OK if free.free > 2 * 2**30 else WARN, "可用磁盘",
         f"{free.free / 2**30:.1f} GB / {free.total / 2**30:.1f} GB")


def check_remote_viewer() -> None:
    # The viewer uses X11. os.kill(pid, 0) can terminate a Windows process.
    if os.name == "nt":
        return
    pid_file = ROOT / "var" / "run" / "viewer.pid"
    url_file = ROOT / "var" / "run" / "viewer.url"
    if not pid_file.is_file():
        return
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
    except (OSError, ValueError):
        return
    line(OK, "本地临时显示查看器", f"运行中（PID {pid}）；./scripts/frreact-desktop --status")


def check_campaign() -> None:
    from frreact_desktop.core.governance import ResourceProbe

    budget = ResourceProbe().budget()
    if budget.campaign_active:
        line(WARN, "生产计算", f"运行中：{budget.campaign_note}（桌面端只读）")
    else:
        line(OK, "生产计算", "未检测到运行中的生产任务")
    line(OK, "资源", f"{budget.cores_total} 核，{budget.memory_available_gb:.0f} GB 可用")


def check_catalog() -> None:
    from frreact_desktop.core.catalog import Catalog

    try:
        catalog = Catalog()
        summary = catalog.summaries()
        line(OK, "SQLite 科研目录", f"{catalog.path}")
        line(OK if summary["runs"] else WARN, "已索引对象",
             f"项目 {summary['projects']} · 运行 {summary['runs']} · "
             f"场数据 {summary['field_sets']} · 变量 {summary['variables']}")
    except Exception as exc:  # noqa: BLE001
        line(FAIL, "SQLite 科研目录", str(exc))


def check_solver() -> None:
    mpiexec = shutil.which("mpiexec")
    line(OK if mpiexec else WARN, "MPI 启动器", mpiexec or "未找到（正式计算由生产环境提供）")
    try:
        output = subprocess.run([sys.executable, "-c",
                                 "import phreeqcrm; print(phreeqcrm.__version__)"],
                                capture_output=True, text=True, timeout=10)
        detail = (output.stdout or output.stderr).strip().splitlines()
        line(OK if output.returncode == 0 else WARN, "PhreeqcRM",
             detail[-1] if detail else "")
    except Exception as exc:  # noqa: BLE001
        line(WARN, "PhreeqcRM", str(exc))


def main() -> int:
    print("FRReact Desktop 环境检查")
    print("=" * 72)
    from frreact_desktop.core.version import APP_VERSION, CATALOG_SCHEMA_VERSION

    check_python()
    line(OK, "程序版本", f"{APP_VERSION} · 目录 schema {CATALOG_SCHEMA_VERSION}")
    for module in ("PySide6", "vtk", "numpy", "matplotlib", "PIL"):
        check_module(module, required=True)
    check_module("pyvista", required=False)
    check_display()
    check_remote_viewer()
    for tool in ("xwininfo", "curl"):
        path = shutil.which(tool)
        line(OK if path else WARN, f"本地查看器工具 {tool}", path or "未找到")
    check_paths()
    check_catalog()
    check_campaign()
    check_solver()
    print("=" * 72)
    if problems:
        print(f"失败项 {len(problems)}：" + "、".join(problems))
        return 1
    if warnings:
        print(f"警告项 {len(warnings)}：" + "、".join(warnings))
    print("核心环境可用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
