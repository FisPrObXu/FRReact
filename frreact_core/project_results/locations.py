"""Resolve historical workspace paths while preserving immutable receipt bytes."""
import os
try:
    from frreact_core.locations import asset_path
except ModuleNotFoundError:
    from locations import asset_path
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
LEGACY_ROOT = Path('./FRLBM')


def recorded_path(value):
    path = Path(value)
    origins = (WORKSPACE, LEGACY_ROOT, LEGACY_ROOT.with_name('FRReact'),
               *(Path(v) for v in os.environ.get('FRREACT_PREVIOUS_ROOTS','').split(os.pathsep) if v))
    # A pinned worker may itself live inside the original research workspace.
    for origin in sorted(origins, key=lambda p: len(p.parts), reverse=True):
        if origin.is_absolute() and path.is_relative_to(origin):
            relative=path.relative_to(origin)
            projects=os.environ.get('CTPRO_PROJECTS_ROOT')
            if projects and relative.parts[:2]==('ctpro_projects','projects'):
                return Path(projects).expanduser().resolve().joinpath(*relative.parts[2:])
            return asset_path(WORKSPACE / relative)
    return path


def recorded_hashes(entries):
    result = {}
    for name, digest in entries.items():
        path = recorded_path(name)
        if path in result and result[path] != digest:
            raise ValueError(f'Conflicting registered hashes for {path}')
        result[path] = digest
    return result


def comparable_setting(document, key):
    """Compare equivalent receipt locations without changing the saved keys."""
    import json
    value = document.get(key)
    if value is None:
        return json.dumps(None)
    if key == 'data_sha256':
        value = {str(p): v for p,v in recorded_hashes(value).items()}
    elif key == 'initial_screen_sources':
        value = [str(recorded_path(p)) for p in value]
    elif key in ('grid_path','access_path'):
        value = str(recorded_path(value))
    return json.dumps(value, sort_keys=True)
