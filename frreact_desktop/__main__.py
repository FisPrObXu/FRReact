"""Shared Qt application and command dispatch for the native Windows entry."""
import os
from pathlib import Path
import runpy
import sys


def main():
    args = sys.argv[1:]
    if os.name == "nt":
        root = Path(__file__).resolve().parents[1]
        # The embedded interpreter also lists these paths in its ._pth file.
        # Keep source installs usable without changing Python globally.
        core = root / "frreact_core"
        for folder in (core, core / "windows_runtime"):
            if str(folder) not in sys.path:
                sys.path.append(str(folder))
        if args[:1] in (["desktop"], ["qt"]):
            args.pop(0)
            if args[:1] == ["--native"]:
                args.pop(0)
        elif args and not args[0].startswith("-"):
            command = args.pop(0)
            if command in ("python", "py"):
                import subprocess
                python = Path(sys.executable).with_name("python.exe")
                return subprocess.call([str(python), "-X", "utf8", "-B", *args])
            if command == "verify":
                script = root / "examples/quickstart/check_methods.py"
                sys.argv = [str(script), *args]
                runpy.run_path(str(script), run_name="__main__")
                return 0
            tools = {"chemistry": "chemistry", "exchange": "exchange",
                     "check-model": "model_decisions", "check-input": "ct_experiment",
                     "test": "run_desktop_tests"}
            if command == "native":
                if args[:1] == ["rm-ht"]:
                    args.pop(0)
                    tool = "rm_ht"
                elif args and args[0].startswith("gem-"):
                    tool = "gem_ct"
                else:
                    tool = "ct_execution"
            elif command in tools:
                tool = tools[command]
            else:
                raise SystemExit(f"frreact: unknown command {command!r}")
            if command == "test":
                os.chdir(root)
                os.environ["QT_QPA_PLATFORM"] = "offscreen"
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[name] = "1"
            sys.argv = [f"frreact {command}", *args]
            runpy.run_module(f"frreact_desktop.tools.{tool}", run_name="__main__")
            return 0
    from .ui.app import main as desktop
    return desktop(args)


if __name__ == "__main__":
    raise SystemExit(main())
