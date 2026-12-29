"""Build Ubuntu and Windows x64 release payloads from the same allowlist."""
import gzip
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.0"
OUT = ROOT / ("dist/FRReact-" + VERSION)


def check_metadata(files):
    """Keep the release, application and installers in sync before publication."""
    markers = {
        "frreact_desktop/core/version.py": f'APP_VERSION = "{VERSION}"',
        "frreact_core/ctpro_version.py": f'VERSION = "{VERSION}"',
        "CITATION.cff": f'version: "{VERSION}"',
        "README.md": f"FRReact {VERSION}</h1>",
        "RELEASE_NOTES.md": f"# FRReact {VERSION}",
        "packaging/Setup.cs": f'AssemblyInformationalVersion("{VERSION}")',
        "packaging/Entry.cs": f'AssemblyInformationalVersion("{VERSION}")',
        "packaging/build-windows.ps1": f"FRReact-{VERSION}'",
    }
    for name, expected in markers.items():
        if expected.encode() not in files[name]:
            raise ValueError(f"FRReact version mismatch in {name}")
    pins = files["packaging/windows-x64.lock"].decode("ascii").splitlines()
    if (not pins or not pins[0].endswith("-embed-amd64.zip")
            or not all(re.fullmatch(r"[0-9a-f]{64} https://(?:www\.python\.org|files\.pythonhosted\.org)/\S+", p)
                       for p in pins) or len({p.split("/")[-1] for p in pins}) != len(pins)):
        raise ValueError("Invalid Windows runtime manifest")


def inputs():
    manifest = ROOT / "packaging/sources.txt"
    if not manifest.exists():
        sys.path.insert(0, str(ROOT / "release"))
        from desktop_sources import collect
        return collect()
    files = {"packaging/sources.txt": manifest.read_bytes()}
    for name in manifest.read_text().splitlines():
        path = ROOT / name
        if not path.is_relative_to(ROOT) or path.resolve() != path or not path.is_file():
            raise ValueError(name)
        files[name] = path.read_bytes()
    return files


def payload(files):
    raw = BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar, zipfile.ZipFile(OUT / "FRReact-source.zip", "w") as z:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo("FRReact/" + name)
            info.mode = 0o755 if name == "bin/frreact" or name.endswith((".sh", "/frreact-desktop")) else 0o644
            info.size = len(data)
            tar.addfile(info, BytesIO(data))
            entry = zipfile.ZipInfo(info.name)
            entry.external_attr = (0o100000 | info.mode) << 16
            z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    return gzip.compress(raw.getvalue(), compresslevel=6, mtime=0)


def deb(files, blob):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "frreact"
        def put(name, data, mode=0o644):
            target = base / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(mode)

        put("DEBIAN/control", f"""Package: frreact
Version: {VERSION}
Section: science
Priority: optional
Architecture: amd64
Maintainer: FRReact <noreply@github.com>
Depends: python3 (>= 3.12), python3-venv, openmpi-bin, libgl1, libegl1, libxkbcommon-x11-0, libxcb-cursor0, libxcb-icccm4, libxcb-keysyms1, libxcb-shape0, libxcb-xinerama0, libxcb-render-util0, libsm6, libxrender1, libfontconfig1, libdbus-1-3
Description: FRReact desktop (per-user Python dependencies on first run)
""".encode())
        put("usr/bin/frreact", files["packaging/launch.py"], 0o755)
        put("usr/share/frreact/FRReact.tar.gz", blob)
        put("usr/share/frreact/FRReact.tar.sha256", sha256(blob).hexdigest().encode())
        put("usr/share/doc/frreact/copyright", files["LICENSE"] + b"\n" + files["LICENSES.md"])
        put("usr/share/pixmaps/frreact.png", files["frreact_desktop/assets/FRReact.png"])
        put("usr/share/applications/frreact.desktop", b"""[Desktop Entry]
Type=Application
Name=FRReact
Exec=/usr/bin/frreact desktop
Icon=frreact
Terminal=true
Categories=Science;Education;
""")
        subprocess.run(["dpkg-deb", "--root-owner-group", "-Zgzip", "--build", str(base),
                        str(OUT / "FRReact-ubuntu-amd64.deb")], check=True)


if __name__ == "__main__":
    files = inputs()
    check_metadata(files)
    OUT.mkdir(parents=True, exist_ok=True)
    blob = payload(files)
    (OUT / "FRReact.tar.gz").write_bytes(blob)
    print(len(files), "published inputs, payload SHA256", sha256(blob).hexdigest())
    deb(files, blob)
