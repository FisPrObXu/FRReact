"""Runtime paths for the FRReact desktop application.

The desktop package now lives inside the main FRReact checkout, so the main
checkout is the application home and the single research data root.  Two kinds
of locations exist:

* *owned state* (catalog, caches, logs, user projects) lives under the main
  checkout (``var/`` and ``research/``);
* *registered storage* (frozen production runtimes, original A-end archives,
  thermodynamic databases) may stay where the scientific pipelines already
  keep it.  It is reached through explicit registrations in each
  ``research/<project>/project.json`` instead of being copied or hidden behind
  competing data roots.

Environment overrides are kept for tests and portable installs.
"""
from __future__ import annotations

import os
from pathlib import Path

# frreact_desktop/paths.py -> FRReact/ (the main checkout)
FRREACT_HOME = Path(__file__).resolve().parents[1]


RUNTIME_HOME = Path(os.environ.get("FRREACT_RUNTIME_ROOT") or FRREACT_HOME).resolve()


def entry_point(root: Path = FRREACT_HOME) -> Path:
    """Use an explicit executable name so Qt never opens the Linux script on Windows."""
    return root / "bin" / ("frreact.exe" if os.name == "nt" else "frreact")


DESKTOP_HOME = Path(
    os.environ.get("FRREACT_DESKTOP_HOME") or FRREACT_HOME
).resolve()


VAR_DIR = Path(
    os.environ.get("FRREACT_DESKTOP_VAR") or DESKTOP_HOME / "var"
)
CATALOG_DIR = VAR_DIR / "catalog"
LOG_DIR = VAR_DIR / "log"
CACHE_DIR = VAR_DIR / "cache"

# Single research data root: one directory per sample project, direct IDs.
RESEARCH_ROOT = Path(
    os.environ.get("FRREACT_RESEARCH_ROOT") or RUNTIME_HOME / "research"
)

PROJECTS_DIR = Path(
    os.environ.get("FRREACT_DESKTOP_PROJECTS") or RESEARCH_ROOT
)
TEMPLATE_DIR = Path(
    os.environ.get("FRREACT_DESKTOP_TEMPLATES") or DESKTOP_HOME / "templates"
)
REFERENCE_DIR = DESKTOP_HOME / "reference"

CATALOG_PATH = Path(
    os.environ.get("FRREACT_DESKTOP_CATALOG")
    or CATALOG_DIR / "frreact_catalog.sqlite"
)


def frreact_source_root() -> Path:
    """Root of the FRReact checkout (read-only for the desktop app)."""
    return Path(os.environ.get("FRREACT_SOURCE_ROOT") or RUNTIME_HOME).resolve()


def _env_roots(name: str, defaults: list[Path]) -> list[Path]:
    raw = os.environ.get(name)
    if raw is not None:
        # an explicitly empty variable disables the scan of those stores
        return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]
    return defaults


def local_project_roots() -> list[Path]:
    """Read-only project stores inside the checkout.

    The unified research root is authoritative. Other stores are opt-in.
    """
    if os.environ.get("FRREACT_LOCAL_STORES") is not None:
        return _env_roots("FRREACT_LOCAL_STORES", [])
    return [RESEARCH_ROOT]


def external_project_roots() -> list[Path]:
    """Research stores on mounted volumes, e.g. /mnt/e/FRReact-Research.

    Only ``<store>/projects`` directories are used.  Discovery never writes to
    them.
    """
    # External / archive stores are opt-in (FRREACT_EXTERNAL_STORES) so that the
    # default view only contains the current research root.
    default: list[Path] = []
    return _env_roots("FRREACT_EXTERNAL_STORES", default)


def campaign_roots() -> list[Path]:
    """Registered production campaign roots (read-only discovery)."""
    if os.environ.get("FRREACT_CAMPAIGNS") is not None:
        return _env_roots("FRREACT_CAMPAIGNS", [])
    roots = [RESEARCH_ROOT / "_runtime" / "campaigns", VAR_DIR / "run"]
    runtime_runs=RUNTIME_HOME / "var" / "run"
    if RUNTIME_HOME != FRREACT_HOME and runtime_runs not in roots:
        roots.append(runtime_runs)
    legacy = frreact_source_root() / "ctpro_projects" / "campaigns"
    if not roots[0].is_dir() and legacy.is_dir():
        roots.append(legacy)
    return [root for root in roots if root.is_dir()]


def database_registry_path() -> Path:
    return Path(
        os.environ.get("FRREACT_DATABASE_REGISTRY")
        or frreact_source_root()
        / "frreact_core"
        / "geochemistry"
        / "runtime_assets"
        / "database_registry.json"
    )


def database_assets_dir() -> Path:
    return Path(
        os.environ.get("FRREACT_DATABASE_ASSETS")
        or frreact_source_root() / "frreact_core" / "geochemistry" / "runtime_assets" / "databases"
    )


def ensure_dirs() -> None:
    for directory in (VAR_DIR, CATALOG_DIR, LOG_DIR, CACHE_DIR,
                      RESEARCH_ROOT, PROJECTS_DIR, TEMPLATE_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def describe_layout() -> dict[str, str]:
    return {
        "frreact_home": str(FRREACT_HOME),
        "desktop_home": str(DESKTOP_HOME),
        "var": str(VAR_DIR),
        "catalog": str(CATALOG_PATH),
        "projects": str(PROJECTS_DIR),
        "research_root": str(RESEARCH_ROOT),
        "local_stores": ", ".join(str(p) for p in local_project_roots()),
        "external_stores": ", ".join(str(p) for p in external_project_roots()),
        "campaigns": ", ".join(str(p) for p in campaign_roots()),
        "database_registry": str(database_registry_path()),
    }
