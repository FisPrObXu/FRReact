"""Version and catalog-schema compatibility policy.

The desktop code, the SQLite catalog and the scientific projects evolve
independently.  The catalog records its schema version in SQLite's
``user_version`` pragma.  A catalog newer than the application is refused instead
of being silently rewritten, because a schema mismatch could hide or corrupt
scientific metadata.  Catalogs are always rebuildable: the safe recovery is to
move the old catalog aside and rescan the read-only research stores.
"""
from __future__ import annotations

APP_VERSION = "0.3.28"
CATALOG_SCHEMA_VERSION = 1
PROJECT_FORMAT_VERSION = 1


def describe() -> dict[str, object]:
    return {
        "app_version": APP_VERSION,
        "catalog_schema": CATALOG_SCHEMA_VERSION,
        "project_format": PROJECT_FORMAT_VERSION,
    }
