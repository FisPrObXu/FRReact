"""Read-only, exact T/P PhreeqcRM assets. Never add them to the ambient registry."""
from __future__ import annotations

import json
from pathlib import Path

from .. import paths


def directory() -> Path:
    return paths.database_assets_dir() / "high_temperature"


def is_fixed_table(path: Path, digest: str) -> bool:
    """Catch a renamed copy as well as an installed table."""
    root = directory()
    if path.resolve().is_relative_to(root.resolve()):
        return True
    with path.open("rb") as stream:
        if stream.readline(128).startswith((b"# FRReact RESEARCH ONLY | PyGCC",
                                           b"# FRReact continuous HT slice |")):
            return True
    return next(root.glob(f"*/{digest}/ASSET_MANIFEST.json"), None) is not None


class PointTables:
    def __init__(self, root: Path | None = None):
        self.root = (root or directory()).resolve()
        index = json.loads((self.root / "index.json").read_bytes())
        if index["schema"] != "frreact.hot-tables/1" or index["pygcc"] != "1.5.4":
            raise ValueError("Unsupported fixed T/P table index")
        self.rows = {}
        self.targets = None
        for entry in index["entries"]:
            src, t, p = entry["source"], entry["temperature_C"], entry["pressure_MPa"]
            role = "frozen_reference" if src == "frreact_ht" else "pygcc_research"
            key = (src, t, p)
            if (src not in {"frreact_ht", "llnl", "thermoddem_v1_10", "phreeqc_dat", "pitzer"}
                    or entry["role"] != role or key in self.rows
                    or entry["id"] != f"{src}_{t:g}C_{p:.2f}MPa"):
                raise ValueError("Invalid or duplicate fixed T/P table")
            if role == "frozen_reference":
                phases = tuple(entry["phases"])
                if len(set(phases)) != 23 or (self.targets and self.targets != phases):
                    raise ValueError("Inconsistent reference phases")
                self.targets = phases
            self.rows[key] = entry
        if not self.targets:
            raise ValueError("Missing reference phase list")

    def read(self, source: str, temperature_C: float, pressure_MPa: float):
        """Return metadata and a parsed file only for an exact, verified node."""
        from .databases import parse_phreeqc_database

        entry = self.rows.get((source, temperature_C, pressure_MPa))
        if not entry:
            raise ValueError("No table at this exact temperature and pressure")
        ident, digest = entry["id"], entry["sha256"]
        expected = Path(source) / digest / (ident + ".dat")
        path = self.root / expected
        manifest = path.with_name("ASSET_MANIFEST.json")
        if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or entry["path"] != expected.as_posix() or path.resolve() != path
                or manifest.is_symlink() or json.loads(manifest.read_bytes()) != entry):
            raise ValueError(f"Invalid path or manifest for {ident}")
        db = parse_phreeqc_database(path)
        if db.sha256 != digest or len(db.minerals) != entry["phase_count"]:
            raise ValueError(f"Invalid digest or phase count for {ident}")
        if source == "frreact_ht":
            if set(db.minerals) != {s.replace(",", "_") for s in self.targets}:
                raise ValueError("Invalid reference phase mapping")
        else:
            missing = [s for s in self.targets if s not in db.minerals]
            if missing != entry["unmatched"]:
                raise ValueError("Incorrect list of missing phases")
        return entry, db
