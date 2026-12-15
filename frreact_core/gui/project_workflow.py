"""Small read-only project workflow context for the existing workbench."""
from pathlib import Path
import hashlib,json


def _sha(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for part in iter(lambda:stream.read(1<<20),b''):h.update(part)
 return h.hexdigest()


def basic_context(project,store):
 project=Path(project);active_path=project/'model/flow_assignment.json'
 active=json.loads(active_path.read_text()) if active_path.is_file() else {}
 basic=None
 for run in store.list_runs(project.name):
  if run.get('run_type')!='basic_analysis':continue
  path=store.run_dir(project.name,run['run_id'])/'diagnostics/basic_structure.json'
  if not path.is_file():continue
  data=json.loads(path.read_text())
  problems=[]
  for relative,expected in data.get('input_hashes',{}).items():
   source=(project/relative).resolve()
   if project.resolve() not in source.parents or not source.is_file() or _sha(source)!=expected:problems.append(relative)
  basic={'run_id':run['run_id'],'status':'STALE_INPUT' if problems else run['status'],
         'valid':not problems and run['status']=='COMPLETED',
         'changed_inputs':problems,'path':f"results/{run['run_id']}/diagnostics/basic_structure.json",
         'parameters':data if not problems else None}
  break
 return {'imported':(project/'input/import_receipt.json').is_file(),
         'basic_analysis':basic,'can_analyze':(project/'input/import_receipt.json').is_file(),
         'can_run_existing_assignment':bool(active.get('effective')),
         'active_assignment':{'path':'model/flow_assignment.json','sha256':_sha(active_path)} if active_path.is_file() else None,
         'flow_requires_explicit_model':True,
         'next_action':'basic_analysis' if basic is None or not basic['valid'] else ('create_M0_baseline' if not active.get('effective') else 'run_or_create_independent_extended_scenario')}
