"""Project-relative, content-hash dependency invalidation (never rewrite history)."""
from pathlib import Path
import json,hashlib


def file_hash(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()


def invalidations(project_dir):
 p=Path(project_dir)/'results/artifact_invalidations.json'
 return json.loads(p.read_text()) if p.is_file() else {'invalidations':[]}


def artifact_validity(project_dir, artifact_path=None, sha256=None):
 project=Path(project_dir).resolve()
 if artifact_path is not None:
  path=Path(artifact_path)
  if not path.is_absolute():path=project/path
  if path.is_file() and sha256 is None:sha256=file_hash(path)
 matches=[r for r in invalidations(project).get('invalidations',[]) if sha256 and r.get('sha256')==sha256]
 return {'valid':not matches,'issues':matches,'reason':'; '.join(r['reason'] for r in matches) or None}


def figure_validity(project_dir, figure_manifest):
 """Evaluate only this figure's declared source hashes, never sibling figures."""
 issues=[]
 for source in figure_manifest.get('data_sources') or []:
  if isinstance(source,dict) and source.get('sha256'):
   issues.extend(artifact_validity(project_dir,sha256=source['sha256'])['issues'])
 return _result(issues)


def _result(issues):
 unique={json.dumps(row,sort_keys=True):row for row in issues}
 issues=list(unique.values())
 return {'valid':not issues,'issues':issues,'reason':'; '.join(sorted({r['reason'] for r in issues})) or None}


def run_validity(project_dir,manifest):
 project=Path(project_dir);direct=[];figures={}
 run=project/'results'/manifest['run_id']
 paths=[]
 for a in manifest.get('artifacts',[]):
  if a.get('path'):paths.append(run/a['path'])
 for name in ('fields/m0_velocity.npz','fields/m0_face_fluxes.npz'):
  if (run/name).is_file():paths.append(run/name)
 for p in paths:direct.extend(artifact_validity(project,p)['issues'])
 # A copied figure may be the only surviving reference to an invalidated field.
 # Its pinned data-source hash is sufficient; never open historical absolute paths.
 for p in sorted((run/'figures').glob('*/figure_manifest.json')):
  try:fm=json.loads(p.read_text())
  except (OSError,ValueError):continue
  figures[fm.get('figure_id') or p.parent.name]=figure_validity(project,fm)
 issues=direct+[row for state in figures.values() for row in state['issues']]
 return {**_result(issues),'direct_artifacts':_result(direct),'figures':figures,
         'invalidated_figures':[fid for fid,state in figures.items() if not state['valid']]}
