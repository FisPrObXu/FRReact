"""Keep legacy source fingerprints distinct from a reproducible build identity."""
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def select_solver(root, stable):
    choice = os.getenv('CTPRO_V192_CANDIDATE')
    relative = {'1':'build/v192/bin/ctpro_rock3d','rc2':'build/v192rc2/bin/ctpro_rock3d'}.get(choice,stable)
    return root.parent/'var/runtime/native-build'/Path(relative).relative_to('build')


def build_identity(root, solver):
    manifest=solver.parent.parent/'build_manifest.json'
    out={'source_file_sha256':digest(root/'source'/'ctpro_rock3d.cpp'),
         'build_input_digest':None,'binary_sha256':digest(solver) if solver.is_file() else None,
         'manifest':None,'verified':False}
    if manifest.is_file():
        data=json.loads(manifest.read_text())
        out.update(build_input_digest=data['build_input_digest'],manifest=str(manifest.relative_to(root.parent)),
                   manifest_sha256=digest(manifest),verified=data['binary_sha256']==out['binary_sha256'] and
                   data['source_file_sha256']==out['source_file_sha256'] and all(digest(str(p).replace('/ctpro_flow/', '/frreact_core/'))==v for p,v in data['direct_input_files'].items()))
    return out
