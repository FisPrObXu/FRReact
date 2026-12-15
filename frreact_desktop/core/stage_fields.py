"""Publish derived fields alongside the two accepted states that define an interval."""
import json
import numpy as np
from .object_model import FieldSet, VariableDescriptor, stable_id
from .accepted_fields import digest


def stage_source(study):
    directory = study/'analysis'
    proof = directory/'verified.json'
    if not proof.is_file():
        return None
    record = json.loads(proof.read_bytes())
    index = directory/'manifest.json'
    if digest(index)!=record['manifest_sha256']:
        return None
    manifest = json.loads(index.read_bytes())
    if manifest['study_sha256']!=digest(study/'study.json'):
        return None
    return directory, manifest, record['manifest_sha256']


def history_source(folder,job):
    """The manifest covers a prefix of the sample's published, cold-verified endpoints."""
    directory=folder/'analysis'
    index=directory/'manifest.json'
    if not index.is_file():
        return None
    try:
        signature=digest(index)
        manifest=json.loads(index.read_bytes())
        n=manifest['verified_stages']
        task=manifest['task']
        if (digest(index)!=signature or not 1<=n<=len(job['endpoints']) or manifest['A0']!=job['a0']
                or any(task[k]!=job[k] for k in ('id','stages','scenario_sha256','target_s'))
                or digest(folder/'adaptive-plan.json')!=manifest['plan_sha256']
                or manifest['publications']!=[digest(folder/'milestones'/f'stage-{i}-published.json')
                                               for i in range(1,n+1)]
                or (n==len(task['stages']) and digest(folder/'readback.json')!=manifest['readback_sha256'])):
            return None
        return directory,manifest|dict(derived=manifest['files']),signature
    except (OSError,KeyError,ValueError,TypeError):
        return None


def register_stage(catalog, run, source, package, job, marker, initial, original):
    """Use only verified outputs. Keep native fields available during a recomputation."""
    stage = marker['stage']
    field_id = stable_id('fld', run, 'stage-change', str(stage))
    cached = catalog.get_field_set(field_id)

    def unavailable():
        if cached:
            catalog.execute("UPDATE field_sets SET meta_json=json_set(meta_json,'$.source_unavailable',1) WHERE id=?",
                            (field_id,))

    if not source or not marker['cold_verified']:
        return unavailable()
    directory, manifest, signature = source
    name = f"{job['id']}-{stage}.npz"
    path = directory/name
    expected = manifest['derived'].get(name)
    if (not expected or not path.is_file() or digest(path)!=expected or manifest['A0']!=job['a0']
            or job['database_sha256']!=package['database_sha256']):
        return unavailable()
    if cached:
        meta = json.loads(cached['meta_json'])
        if (not meta.get('source_unavailable') and meta['sha256']==expected and cached['path']==str(path)
                and meta['stage_start']==initial and meta['stage_end']==marker['checkpoint']
                and meta.get('label_mapping')==package['grid'].get('geohistory_input',{}).get('label_mapping')
                and meta['analysis_sha256']==signature):
            return field_id

    native = catalog.get_field_set(original)
    shape = tuple(json.loads(native['shape_json']))
    geometry = json.loads(native['meta_json'])
    views = {}
    for i,phase in enumerate(package['model']['phases']):
        views[f'stage_{phase}_mol'] = dict(member='stage_mol',component=i,unit='mol',
            domain='mineral',label=f'{phase} · 阶段净变化')
    for key,label,unit,domain in [
            ('stage_porosity','阶段孔隙率变化','m³/m³','pore'),
            ('stage_throat_fill_m3','阶段孔喉占用体积变化','m³','pore'),
            ('end_pressure_Pa','阶段末水相绝对压力','Pa','hydraulics')]:
        views[key] = dict(member=key,unit=unit,domain=domain,label=label)
    for axis in 'xyz':
        for prefix,label in [('stage','阶段净变化'),('end','阶段末重算'),('last_applied','末步实际输运')]:
            key = f'{prefix}_q{axis}_m3_s'
            views[key] = dict(member=key,positive_face=axis,unit='m³/s',domain='hydraulics',
                              label=f'{label} · +{axis} 内面有向流量')
    with np.load(path,allow_pickle=False) as data:
        if (str(data['start'])!=initial or str(data['checkpoint'])!=marker['checkpoint']
                or data['phase'].tolist()!=list(package['model']['phases'])
                or data['stage_mol'].shape!=(*shape[::-1],len(data['phase']))
                or not np.array_equal(data['spacing_xyz_m'],json.loads(native['spacing_json']))):
            return unavailable()
    start = sum(s['duration_s'] for s in job['stages'][:stage-1])
    unit, scale = ('年',31557600) if job.get('kind')=='geohistory' else ('天',86400)
    label = f"阶段变化 · {marker['fluid']} · 第 {start/scale:g}–{marker['elapsed_s']/scale:g} {unit}"
    meta = dict(stage_start=initial,stage_end=marker['checkpoint'],analysis_sha256=signature,
                database_sha256=package['database_sha256'],npz_views=views,axis_order='ZYX',sha256=expected,
                direction=geometry['direction'],coordinate_evidence=geometry['coordinate_evidence'])
    if 'label_mapping' in geometry:
        meta['label_mapping'] = geometry['label_mapping']
    with catalog.transaction():
        catalog.upsert_field_set(FieldSet(id=field_id,run_id=run,name=label,title=label,stage=label,
            time_s=marker['elapsed_s'],path=str(path),format='npz',shape=shape,
            spacing=json.loads(native['spacing_json']),origin=json.loads(native['origin_json']),meta=meta))
        for key,view in views.items():
            catalog.upsert_variable(VariableDescriptor(key=key,label=view['label'],unit=view['unit'],
                domain=view['domain'],shape=shape,field_set_id=field_id,native=False,
                source=f"{path}::{view['member']}"),run_id=run)
    return field_id


def native_history_source(study, folder, job):
    """Verify the derivative prefix against this request's immutable publication receipts."""
    key = job['id']
    directory = study/'analysis'/key
    index = directory/'manifest.json'
    if not index.is_file():
        return None
    raw = index.read_bytes()
    manifest = json.loads(raw)
    task = manifest['task']
    n = manifest['verified_stages']
    if (manifest['schema'] != 'frreact.native-ct-analysis/1'
            or key != 'ct-'+folder.parent.name or digest(folder/'adaptive-plan.json') != manifest['plan_sha256']
            or not 1 <= n == len(manifest['markers']) <= len(job['endpoints'])
            or manifest['A0'] != job['a0'] or task['route'] != 'native-ct'
            or task['input_sha256'] != folder.parent.name
            or any(task[k] != job[k] for k in ('id', 'sample', 'target_s'))
            or manifest['publications'] != [digest(folder/'milestones'/f'verified-{i}.json')
                                             for i in range(1, n+1)]):
        raise ValueError('原生端点分析与项目或阶段凭据不符')
    for i, marker in enumerate(manifest['markers']):
        point = job['endpoints'][i]
        if (not point['cold_verified'] or marker['native_fluid'] != point['native_fluid']
                or marker['fluid'] != point['fluid']
                or any(point[k] != marker[k] for k in ('stage','checkpoint','checkpoint_sha256','elapsed_s'))):
            raise ValueError('分析阶段与原生冷读回不匹配')
    from hashlib import sha256
    return directory, manifest | dict(derived=manifest['files']), sha256(raw).hexdigest()
