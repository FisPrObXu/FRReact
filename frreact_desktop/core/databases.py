"""Thermodynamic database registry, PHREEQC database parsing and compatibility.

FRReact already ships ``database_registry.json`` with SHA-256, elements, aqueous
species and mineral phases per database.  The desktop Database Manager registers
those plus user-supplied PHREEQC-compatible ``*.dat`` files, and refuses to
silently substitute minerals or component bases.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import Catalog
from .high_temperature import is_fixed_table
from .object_model import DatabaseRef, sha256_file, scientific_hash, slugify

KEYWORDS = {
    "SOLUTION_MASTER_SPECIES", "SOLUTION_SPECIES", "PHASES", "EXCHANGE_MASTER_SPECIES",
    "EXCHANGE_SPECIES", "SURFACE_MASTER_SPECIES", "SURFACE_SPECIES", "RATES", "END",
    "PITZER", "SIT", "ELEMENTS", "LLNL_AQUEOUS_MODEL_PARAMETERS", "NAMED_EXPRESSIONS",
    "ISOTOPES", "ISOTOPE_RATIOS", "CALCULATE_VALUES", "SOLUTION_MODEL",
    "GAS_BINARY_PARAMETERS", "MEAN_GAMMAS", "REFERENCES",
}


@dataclass
class CompatibilityReport:
    database_name: str
    database_sha256: str
    required: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    case_insensitive: list[str] = field(default_factory=list)
    substituted: list[str] = field(default_factory=list)
    ok: bool = True

    def as_text(self) -> str:
        if self.ok:
            return f"{self.database_name}：所需 {len(self.required)} 个矿物相全部存在"
        return (f"{self.database_name}：缺少 {len(self.missing)} 个矿物相 — "
                + "、".join(self.missing[:10]))


def normalise_mineral(name: str) -> str:
    """Normalise a mineral name for *exact* comparison."""
    text = str(name).lower()
    for token in ("(alpha)", "(low)", "(natur)", "(biogenic)", "alpha-", "beta-"):
        text = text.replace(token, "")
    return re.sub(r"[^a-z0-9]", "", text)


def mineral_base_name(name: str) -> str:
    """Strip polymorph/definition qualifiers, e.g. ``Muscovite(ordered)``."""
    text = re.sub(r"\([^)]*\)", "", str(name).lower())
    text = re.sub(r"\b(alpha|beta|low|high|ordered|disordered|natural|natur|biogenic|"
                  r"synthetic|amorphous)\b", "", text)
    return re.sub(r"[^a-z0-9]", "", text)


def parse_phreeqc_database(path: str | Path) -> DatabaseRef:
    """Parse enough of a PHREEQC database to register and compare it."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    elements: list[str] = []
    minerals: list[str] = []
    species: list[str] = []
    section = ""
    version = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if not version:
                match = re.search(r"(?:Thermoddem|LLNL|phreeqc|wateq|minteq)[^\n,]*",
                                  stripped, re.IGNORECASE)
                if match:
                    version = match.group(0).strip("# ").strip()
            continue
        upper = stripped.split()[0].upper() if stripped.split() else ""
        if upper in KEYWORDS and not line[:1].isspace():
            section = upper
            continue
        if section == "ELEMENTS":
            token = stripped.split()[0]
            if token not in elements:
                elements.append(token)
        elif section == "SOLUTION_MASTER_SPECIES":
            token = stripped.split()[0]
            element = re.match(r"[A-Z][a-z]?", token)
            if element and element.group(0) not in elements:
                elements.append(element.group(0))
        elif section == "PHASES":
            # FRReact's native projections write the mass-action equation
            # flush left as well. Its formula is not a second phase name.
            if not line[:1].isspace() and "=" not in stripped.partition("#")[0] and not stripped.startswith("-"):
                token = stripped.split()[0]
                if token and token not in minerals:
                    minerals.append(token)
        elif section in ("SOLUTION_SPECIES", "PITZER", "SIT"):
            if "=" in stripped and len(stripped.split()[0]) < 40:
                left, _, right = stripped.partition("=")
                candidate = right.strip().split()[0] if right.strip() else ""
                candidate = candidate.rstrip(";,")
                if candidate and re.match(r"^[A-Za-z][A-Za-z0-9+\-().]*$", candidate):
                    if candidate not in species:
                        species.append(candidate)
    if not version:
        version = f"用户数据库 · {path.stem}"
    return DatabaseRef(
        id=stable_id_for_database(path),
        name=path.stem,
        title=path.name,
        filename=path.name,
        sha256=sha256_file(path),
        version=version,
        engine="phreeqc",
        source_path=str(path),
        elements=elements[:400],
        minerals=minerals[:4000],
        species=species[:6000],
        registered=True,
        meta={"parsed": True, "line_count": len(lines),
              "schema": "frreact.database-file/1"},
    )


def stable_id_for_database(path: Path) -> str:
    return f"db_{slugify(path.stem, 'database')}_{sha256_file(path)[:8]}"


def fingerprint(path: str | Path) -> str:
    return scientific_hash({"path": str(path), "sha256": sha256_file(path)})


def compatibility_for(database: dict[str, Any] | None,
                      minerals: list[str]) -> CompatibilityReport:
    """Compare required minerals against a database's registered phases.

    Exact names first; otherwise the same base name with a different polymorph
    or definition is reported as an explicit substitution (never silent), and
    only genuinely absent minerals are "missing".
    """
    if not database:
        return CompatibilityReport(database_name="", database_sha256="",
                                   required=[m for m in minerals if m], ok=False)
    available = database.get("minerals") or []
    lookup = {normalise_mineral(name): name for name in available}
    base_lookup: dict[str, list[str]] = {}
    for candidate in available:
        base_lookup.setdefault(mineral_base_name(candidate), []).append(candidate)
    report = CompatibilityReport(
        database_name=str(database.get("name") or database.get("id") or ""),
        database_sha256=str(database.get("sha256") or ""),
        required=[m for m in minerals if m],
    )
    for mineral in report.required:
        key = normalise_mineral(mineral)
        if key in lookup:
            report.present.append(mineral)
            if lookup[key] != mineral:
                report.case_insensitive.append(f"{mineral} → {lookup[key]}")
            continue
        candidates = base_lookup.get(mineral_base_name(mineral), [])
        if candidates:
            report.present.append(mineral)
            report.substituted.append(
                f"{mineral} → {candidates[0]}（名称/定义不同，需科研确认）")
        else:
            report.missing.append(mineral)
    report.ok = not report.missing
    return report


def requires_ht_adapter(database_id):
    """A general PHREEQC file picker cannot load a source model or a grid."""
    from frreact_core.geochemistry.continuous_ht import PRIMARY, PARENTS
    return database_id == PRIMARY or database_id in PARENTS


def register_continuous(catalog):
    """The catalog stores the continuous source identity, never one pressure slice."""
    from frreact_core.geochemistry import continuous_ht as ht
    if not (ht.HOME / "index.json").is_file():
        return 0
    entries = []
    for name in (ht.PRIMARY, *ht.PARENTS):
        path, row, _ = ht.verified(name)
        primary = name == ht.PRIMARY
        entries.append(DatabaseRef(
            id=name, name=name, title=name, filename=path.name, sha256=row["sha256"],
            version="SUPCRTBL · 23" if primary else "PyGCC 1.5.4",
            source_path=str(path), elements=row["elements"], species=row["species"],
            minerals=row["minerals"], registered=True,
            meta=dict(schema="frreact.continuous-ht/1", parent=row["parent"],
                      parent_sha256=row["parent_sha256"], temperature_C=[225,340],
                      pressure_MPa=[17,20] if primary else [17.70,18.68])))
    with catalog.transaction():
        for entry in entries:
            catalog.upsert_database(entry)
    return len(entries)


class DatabaseManager:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def list(self) -> list[dict[str, Any]]:
        rows = []
        for row in self.catalog.list_databases():
            item = dict(row)
            for key in ("elements", "minerals", "species"):
                import json

                item[key] = json.loads(item.get(f"{key}_json") or "[]")
            rows.append(item)
        from frreact_core.geochemistry.continuous_ht import PRIMARY, PARENTS
        return sorted(rows, key=lambda r: 0 if r["id"] == PRIMARY else 1 if r["id"] in PARENTS else 2)

    def get(self, database_id: str) -> dict[str, Any] | None:
        for row in self.list():
            if row["id"] == database_id:
                return row
        return None

    def register_file(self, path: str | Path) -> DatabaseRef:
        database = parse_phreeqc_database(path)
        if is_fixed_table(Path(path), database.sha256):
            raise ValueError("Use the registered continuous HT source or the fixed T/P references.")
        self.catalog.upsert_database(database)
        self.catalog.audit("register_database", "database", database.id,
                           {"sha256": database.sha256, "path": str(path)})
        return database

    def compatibility(self, database_id: str,
                      minerals: list[str]) -> CompatibilityReport:
        return compatibility_for(self.get(database_id), minerals)

    def compare(self, database_a: str, database_b: str) -> dict[str, Any]:
        first = self.get(database_a) or {}
        second = self.get(database_b) or {}
        set_a = {normalise_mineral(m) for m in first.get("minerals", [])}
        set_b = {normalise_mineral(m) for m in second.get("minerals", [])}
        elements_a = set(first.get("elements", []))
        elements_b = set(second.get("elements", []))
        return {
            "a": first.get("name", database_a), "b": second.get("name", database_b),
            "only_a_minerals": sorted(set_a - set_b)[:200],
            "only_b_minerals": sorted(set_b - set_a)[:200],
            "common_minerals": len(set_a & set_b),
            "only_a_elements": sorted(elements_a - elements_b),
            "only_b_elements": sorted(elements_b - elements_a),
            "sha_a": first.get("sha256", ""), "sha_b": second.get("sha256", ""),
        }
