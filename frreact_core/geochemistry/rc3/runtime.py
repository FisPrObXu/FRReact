"""Resolve the verified RC3 engine without changing stable worker imports."""
import importlib.util
import json
from pathlib import Path

from solver_build_identity import digest


def engine_sha256():
    return digest(Path(importlib.util.find_spec('phreeqcrm._phreeqcrm').origin))


def candidate_runtime(root, expected=None, *, runtime_directory=None):
    root=Path(root)
    candidate=(Path(runtime_directory).resolve() if runtime_directory
               else (root.parent/'var/runtime/native-build/v192rc3/phreeqcrm_runtime' if root.name=='frreact_core' else root/'build/v192rc3/phreeqcrm_runtime'))
    receipt=candidate/'runtime_manifest.json'
    if not receipt.is_file():
        return None
    doc=json.loads(receipt.read_text())
    if doc['schema']!='ctpro-rc3-phreeqcrm-runtime/1':
        raise ValueError('unknown RC3 native runtime receipt')
    package=candidate/'phreeqcrm'
    names={'__init__.py','phreeqcrm.py','yamlphreeqcrm.py',doc['extension']}
    if set(doc['files'])!=names or any(Path(n).name!=n for n in names) or not doc['extension'].startswith('_phreeqcrm.'):
        raise ValueError('invalid RC3 native runtime artifact list')
    if any(digest(package/n)!=sha for n,sha in doc['files'].items()):
        raise ValueError('RC3 native runtime checksum mismatch')
    if expected is not None and doc['files'][doc['extension']]!=expected:
        return None
    return candidate
