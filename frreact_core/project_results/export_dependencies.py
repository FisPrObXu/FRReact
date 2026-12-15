"""Project-relative dependency closure. Missing explicit files reject export."""
from __future__ import annotations
import hashlib,json,shutil
from pathlib import Path

ROI_STRUCTURE_LEDGER = "diagnostics/roi_structure.json"

def _sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()

def roi_structure_dependencies(ledger):
    """Resolve the recorded ROI artifacts against their producing run."""
    from .store import _safe_name

    source = ledger['source_run_id']
    if _safe_name(source, 'ROI source run ID') != source:
        raise ValueError('noncanonical ROI source run ID')
    artifacts = {row['path']: row['sha256'] for row in ledger['sources']}
    if set(artifacts) != {'fields/roi.npz', 'diagnostics/roi_geometry.json'}:
        raise ValueError('ROI structure ledger lacks its two registered inputs')
    resolved = {f'results/{source}/{name}': digest for name, digest in artifacts.items()}
    if ledger.get('mask_basis') == 'SELECTED_ATTENUATION_CLASSES':
        segmentation = ledger['segmentation_run_id']
        if _safe_name(segmentation, 'segmentation run ID') != segmentation:
            raise ValueError('noncanonical segmentation run ID')
        artifacts = {row['path']:row['sha256'] for row in ledger['segmentation_artifacts']}
        if set(artifacts) != {'fields/segmentation.npz','diagnostics/segmentation.json'}:
            raise ValueError('missing registered attenuation inputs')
        resolved.update({f'results/{segmentation}/{name}':digest for name,digest in artifacts.items()})
    return resolved


HISTORY_SCENE = 'diagnostics/event_scene.json'


def _registered_run_id(value):
    from .store import _safe_name

    if not isinstance(value, str) or _safe_name(value, 'dependency run ID') != value:
        raise ValueError('noncanonical dependency run ID')
    return value


def v250_run_links(manifest):
    """Read explicit run links outside the legacy source_run_id convention."""
    scenario = manifest.get('scenario_id')
    if scenario == 'v250_project_pipeline':
        outputs = manifest.get('pipeline_outputs') or {}
        linked = [entry['run'] for entry in outputs.values()]
        if (plan := manifest.get('pipeline_plan')) is not None:
            linked.append(plan)
    elif scenario == 'v250_continuous_supply':
        linked = [window['run'] for window in manifest.get('windows', [])]
        for replay in manifest.get('recovery_history',[]):
            linked.extend(replay[k] for k in ('source','child') if replay.get(k))
        parent = manifest.get('parameters', {}).get('schedule', {}).get('restart_run')
        if parent:
            linked.append(parent)
    elif scenario == 'v250_g1_event_experiment':
        parent = manifest.get('parameters', {}).get('event_settings', {}).get('restart_run')
        linked = [parent] if parent else []
    elif scenario == 'v250_darcy_event_history':
        owner = manifest.get('parameters', {}).get('project_pipeline_job')
        linked = [] if owner is None else [owner]
    else:
        linked = []
    return {_registered_run_id(value) for value in linked}


def feedback_checkpoint_ledger(relative):
    """Recognize the two persisted v2.5 ledgers that name feedback children."""
    return (relative == 'diagnostics/history_result.json'
            or (relative.startswith('fields/stage-') and relative.endswith('/ledger.json')))


def feedback_history_links(ledger):
    """Return the linked feedback run IDs and the referenced face hashes."""
    links = {}
    for stage in ledger.get('stages', [ledger]):
        checkpoint = stage.get('feedback_checkpoint') or {}
        if (child := checkpoint.get('flow_run')) is not None:
            links.setdefault(_registered_run_id(child), None)
        for row in [stage.get('hydraulics'), *stage.get('hydraulic_intervals', [])]:
            if not row or row.get('source_kind') != 'periodic_native_solve':
                continue
            child = _registered_run_id(row['flow_run'])
            digest = row['face_array_sha256']
            if links.get(child) not in (None, digest):
                raise ValueError('Conflicting native face hashes for one feedback run')
            links[child] = digest
    return links


def history_scene_dependencies(scene):
    """Resolve a scene's selected stage files against the originating history run."""
    if 'stage_sources' not in scene:
        return {}  # Older scenes already pin their archived fields in the run manifest.
    run = _registered_run_id(scene['source_run'])
    stages = scene['stage_sources']
    if not isinstance(stages, list) or not stages:
        raise ValueError('history scene is missing its registered stage sources')
    dependencies = {}
    indices = []
    for row in stages:
        index = row['stage_index']
        if type(index) is not int or index < 0 or index in indices:
            raise ValueError('invalid or repeated history scene stage')
        indices.append(index)
        for role, filename in (('ledger', 'ledger.json'), ('state', 'state.npz')):
            path = f'fields/stage-{index:02d}/{filename}'
            source = row[role]
            if source['path'] != path:
                raise ValueError('history scene source does not match the registered stage')
            dependencies[f'results/{run}/{path}'] = source['sha256']
    if indices != scene['rendered_stage_indices']:
        raise ValueError('history scene source stages differ from the rendered stages')
    return dependencies


def collect_dependencies(project,run_id,*,portable=False):
 project=Path(project).resolve()
 files=set();visited=set();runs=set();missing=set();external=set();standalone=set()
 prefixes=('input/','model/','results/','settings/') if portable else ('input/','model/','results/')
 def add_ref(relative,key=''):
  parts=Path(relative).parts
  if len(parts)>=3 and parts[0]=='results':
   source_manifest=project/'results'/parts[1]/'run_manifest.json'
   source_field=key in ('field','flux','flow_field','face_flux','source_field','source_flux') or parts[2] in ('fields','tables','solver')
   if source_manifest.is_file() or source_field:add_run(parts[1])
   else:standalone.add(relative)  # pre-store audit evidence is a file, never a source computation run
  add(project/relative)
 def scan(v,owner,key=''):
  if isinstance(v,dict):
   for k,x in v.items():
    if k.startswith(prefixes):add_ref(k,k)
    if k=='source' and isinstance(x,list) and isinstance(v.get('run_id'),str):
     source_run=v['run_id']
     # A source bundle declares paths relative to its producing run.
     x=[({**entry,'path':f"results/{source_run}/{entry['path']}"}
         if isinstance(entry,dict) and isinstance(entry.get('sha256'),str)
         and isinstance(entry.get('path'),str)
         and entry['path'].startswith(('fields/','tables/','diagnostics/','metadata/','figures/','solver/'))
         else entry) for entry in x]
    if k=='qualification_artifact' and isinstance(x,dict):
     run=v.get('run_id')
     relative=x.get('path')
     if isinstance(run,str) and isinstance(relative,str) and relative.startswith('diagnostics/'):
      # A directional ledger cites a diagnostic owned by the flow run in this row.
      x=x|{'path':f'results/{run}/{relative}'}
    scan(x,owner,k)
  elif isinstance(v,list):
   for x in v:scan(x,owner,key)
  elif isinstance(v,str) and v:
   if v.startswith(prefixes):add_ref(v,key)
   elif key.endswith('run_id') and (key!='run_id' or (portable and (project/'results'/v/'run_manifest.json').is_file())):add_run(v)
   elif v.startswith(('fields/','tables/','diagnostics/','metadata/','figures/','analysis/','solver/')):add(owner/v)
   elif v.startswith(str(project)+'/'):
    p=Path(v)
    if key not in ('project_path','output_directory','recorded_output_directory','destination') and p.is_file():add(p)
   elif v.startswith('/') and (key in ('source_package','path')
                              or (portable and key in ('database_path','database_file','binary_path','checkpoint_path'))):
    external.add(v)
 def add(p):
  p=Path(p).resolve()
  if project not in p.parents:raise ValueError(f'dependency escapes project: {p}')
  if not p.exists():missing.add(p.relative_to(project).as_posix());return
  if p.is_dir():
   for c in p.rglob('*'):
    if c.is_file() and (not portable or not c.name.endswith('.lock')):add(c)
   return
  files.add(p)
  if p.suffix!='.json' or p in visited:return
  visited.add(p)
  # Native ledger JSON holds numeric state and embedded historical series, not
  # project paths. Its containing manifest pins the exact bytes independently.
  parts=p.relative_to(project).parts
  if portable and parts[0]=='results':
   if (len(parts)==5 and parts[2]=='metadata'
       and (parts[3]=='full_domain_checkpoint' or parts[3].startswith('savepoint-'))
       and parts[4] in ('ledger.json','history.json')):return
   if (len(parts)==4 and parts[2]=='diagnostics'
       and parts[3] in ('outlet_breakthrough.json','mineral_history.json')):return
  try:obj=json.loads(p.read_text())
  except (ValueError,UnicodeError):return
  owner=project/'results'/parts[1] if len(parts)>2 and parts[0]=='results' else project
  if owner!=project and p==owner/ROI_STRUCTURE_LEDGER:
   for relative in roi_structure_dependencies(obj):add_ref(relative)
   obj={k:v for k,v in obj.items() if k not in ('sources','segmentation_artifacts')}
  if owner!=project and p==owner/HISTORY_SCENE:
   for relative in history_scene_dependencies(obj):add_ref(relative)
   obj={k:v for k,v in obj.items() if k!='stage_sources'}
  if owner!=project and feedback_checkpoint_ledger(p.relative_to(owner).as_posix()):
   for child in sorted(feedback_history_links(obj)):add_run(child)
  if owner!=project and p==owner/'run_manifest.json':
   for linked in sorted(v250_run_links(obj)):add_run(linked)
  if owner!=project and p==owner/'native_lbm/readback.json' and obj.get('vtm'):
   # The archived native probe records its VTM relative to the copied solver bundle.
   relative=Path(obj['vtm'])
   if (relative.is_absolute() or '..' in relative.parts or not relative.parts
       or relative.parts[0]!='solver' or relative.suffix!='.vtm'):
    raise ValueError('invalid archived native VTM reference')
   native=owner/'native_lbm'/relative
   obj={**obj,'vtm':native.relative_to(project).as_posix()}
  scan(obj,owner)
 def add_run(rid):
  from .store import _safe_name
  if portable and _safe_name(rid,'dependency run ID') != rid:raise ValueError('noncanonical dependency run ID')
  if rid in runs:return
  runs.add(rid)
  manifest=project/'results'/rid/'run_manifest.json'
  if not manifest.is_file():missing.add(manifest.relative_to(project).as_posix());return
  add(project/'results'/rid)
 add(project/'project.json')
 if (project/'input').exists():add(project/'input')
 if (project/'results/artifact_invalidations.json').exists():add(project/'results/artifact_invalidations.json')
 add_run(run_id)
 if missing:raise ValueError('export has missing project dependencies: '+', '.join(sorted(missing)))
 return sorted(files),sorted(runs),sorted(external),sorted(standalone)


def export_dependencies(project,run_id,destination):
 project=Path(project).resolve();destination=Path(destination)
 files,runs,external,standalone=collect_dependencies(project,run_id)
 entries=[];target=destination/'project'
 for src in sorted(files):
  rel=src.relative_to(project);out=target/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,out)
  entries.append({'path':rel.as_posix(),'sha256':_sha(out),'size_bytes':out.stat().st_size})
 manifest={'schema':'ctpro-project-dependency-bundle/1.0','project_id':project.name,'selected_run_id':run_id,'included_runs':sorted(runs),'project_root':'project','resolution':'project-relative; historical absolute paths are provenance only','external_provenance_not_required':sorted(external),'standalone_results_evidence':sorted(standalone),'files':entries}
 destination.mkdir(parents=True,exist_ok=True);(destination/'dependency_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
 return {'manifest':'dependency_bundle/dependency_manifest.json','project_root':'dependency_bundle/project','included_runs':sorted(runs),'file_count':len(entries),'total_bytes':sum(e['size_bytes'] for e in entries)}
