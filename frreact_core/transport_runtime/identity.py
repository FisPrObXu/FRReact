"""Stable input identity and verified asset resolution."""
from hashlib import sha256
import json
from pathlib import Path
from frreact_core.locations import asset_path
from transport_runtime.contract import ROOT, sha256_file
def fingerprint(value):
    return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def study_asset(value):
    # Worker ranks change into private scratch directories before preflight.
    return asset_path(ROOT/Path(value))


def evidence(item):
    path=study_asset(item['path'])
    if not path.is_file() or sha256_file(path)!=item['sha256']:
        raise ValueError(f'Unavailable or changed evidence {path}')
    return path

