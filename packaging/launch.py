#!/usr/bin/python3
"""Per-user installer for the same bin/frreact tree on Ubuntu."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ARCHIVE = Path("/usr/share/frreact/FRReact.tar.gz")
TARGET = Path.home() / ".local/share/frreact"


def unpack(payload, destination):
    with tarfile.open(fileobj=BytesIO(payload), mode="r:gz") as bundle:
        names = set()
        for info in bundle.getmembers():
            path = Path(info.name)
            if (not info.isfile() or not path.parts or path.parts[0] != "FRReact"
                    or ".." in path.parts or path in names):
                raise ValueError("Invalid or duplicate archive entry")
            names.add(path)
        bundle.extractall(destination, filter="data")
    root = destination / "FRReact"
    if not (root / "bin/frreact").is_file() or not (root / "frreact_desktop/ui/en.json").is_file():
        raise ValueError("Incomplete FRReact installation")
    return root


def install(payload, expected, check=False):
    if sha256(payload).hexdigest() != expected:
        raise ValueError("FRReact package checksum mismatch")
    if sys.version_info < (3, 12):
        raise SystemExit("Install Ubuntu 24.04 or later with Python 3.12+ and python3-venv.")
    if check:
        with tempfile.TemporaryDirectory() as tmp:
            root = unpack(payload, Path(tmp))
            subprocess.run([root / "bin/frreact", "--help"], check=True, stdout=subprocess.DEVNULL)
        print("FRReact archive and entry point OK", expected)
        return
    if os.geteuid() == 0:
        raise SystemExit("Start FRReact as your regular Linux user.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (TARGET.parent / ".frreact-setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not TARGET.exists() and not TARGET.is_symlink():
            with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
                root = unpack(payload, Path(tmp))
                (root / ".package").write_text(expected)
                root.rename(TARGET)
        stamp = TARGET / ".package"
        if TARGET.is_symlink() or not stamp.is_file() or stamp.read_text() != expected:
            raise SystemExit(f"Preserving existing installation at {TARGET}. Back it up before upgrading.")
        ready = TARGET / ".installed"
        if not ready.is_file():
            env = TARGET / "var/runtime/analysis/venv"
            python = env / "bin/python"
            # Use the distro venv, or a user-supplied pip when ensurepip is absent.
            import importlib.util
            if importlib.util.find_spec("ensurepip"):
                subprocess.run([sys.executable, "-m", "venv", env], check=True)
                pip = [python, "-m", "pip"]
            elif importlib.util.find_spec("pip"):
                subprocess.run([sys.executable, "-m", "venv", "--without-pip", env], check=True)
                pip = [sys.executable, "-m", "pip", "--python", python]
            else:
                raise SystemExit("Install python3-venv in Ubuntu and rerun the installer.")
            subprocess.run([*pip, "install", "--ignore-installed", "--only-binary=:all:", "-r",
                            TARGET / "frreact_desktop/requirements-desktop.txt"], check=True)
            subprocess.run([python, "-I", "-c", "import PySide6.QtWidgets, vtk, numpy, matplotlib, scipy, PIL; "
                            "import mpi4py; mpi4py.rc.initialize = False; from mpi4py import MPI"],
                           check=True)
            isolated = {k: v for k, v in os.environ.items()
                        if k != "PYTHONPATH" and not k.startswith("FRREACT_")}
            # Publish the generated table only after a complete build. Retrying a
            # failed dependency install must not leave a half-written database.
            database = TARGET / "frreact_core/geochemistry/runtime_assets/databases/component_ht"
            if not database.exists():
                database.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=database.parent) as folder:
                    generated = Path(folder) / database.name
                    subprocess.run([TARGET / "bin/frreact", "python", "frreact_core/tools/build_pygcc_components.py",
                                    generated, "--speq-only"], cwd=TARGET, env=isolated, check=True)
                    generated.rename(database)
            subprocess.run([TARGET / "bin/frreact", "chemistry", "ht", "--source", "PyGCC_SPEQ23",
                            "--temperature", "300", "--pressure-mpa", "18.6", "--minerals", "OH-"],
                           cwd=TARGET, env=isolated, check=True, stdout=subprocess.DEVNULL)
            subprocess.run([TARGET / "bin/frreact", "desktop", "--version"], cwd=TARGET,
                           env=isolated, check=True)
            ready.write_text(expected)
        print("FRReact installed at", TARGET, flush=True)


def main():
    args = sys.argv[1:]
    install(ARCHIVE.read_bytes(), ARCHIVE.with_suffix(".sha256").read_text().strip(), args == ["--check"])
    if args not in (["--check"], ["--install"]):
        os.chdir(TARGET)
        os.execv("bin/frreact", ["bin/frreact", *args])


if __name__ == "__main__":
    main()
