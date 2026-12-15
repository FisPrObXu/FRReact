"""Bind reaction checkpoint to graph, boundary schedule and transport clock."""
import hashlib
import json
from pathlib import Path
import numpy as np
from solver_build_identity import digest



def project_resume_inputs(store, project_id, run_id):
    """Resolve the parent run and verify its published restart inputs."""
    parent=store.run_dir(project_id,run_id)
    manifest=store.read_manifest(project_id,run_id)
    if manifest.get('software_version')!='1.9.2-RC3' or manifest.get('status') not in ('COMPLETED','FAILED'):
        raise ValueError('not a finalized project-owned RC3 checkpoint')
    entries={row['path']:row['sha256'] for row in manifest.get('artifacts',[])}
    relatives=('scenario/scenario_input.json','scenario/checkpoint/manifest.json')
    files=[]
    for relative in relatives:
        path=(parent/relative).resolve()
        if not path.is_relative_to(parent) or not path.is_file():
            raise ValueError(f'project checkpoint input missing: {relative}')
        expected=entries.get(relative)
        if expected is None and manifest['status']=='COMPLETED':
            raise ValueError(f'completed checkpoint input is not registered: {relative}')
        if expected is not None and digest(path)!=expected:
            raise ValueError(f'published checkpoint input changed: {relative}')
        files.append(path)
    scenario,receipt=files
    expected=manifest.get('parameters',{}).get('scenario_snapshot_sha256')
    if expected is not None and digest(scenario)!=expected:
        raise ValueError('checkpoint scenario does not match its registered input')
    return receipt.parent,json.loads(scenario.read_text()),manifest


def transport_identity(transport, *, until_s=None):
    g=transport.grid
    h=hashlib.sha256()
    for key in ('fine_to_chem','water_m3','internal_from','internal_to','internal_q_m3_s','diffusion_endpoints',
                'diffusion_m3_s','boundary_cell','boundary_face','boundary_fine_zyx','boundary_outward_q_m3_s'):
        a=np.ascontiguousarray(getattr(g,key))
        h.update(key.encode());h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes())
    schedule=transport.schedule
    if until_s is not None:
        schedule={face:[row | {'end_s':min(row['end_s'],until_s)} for row in rows
                        if row['start_s']<until_s] for face,rows in schedule.items()}
    h.update(json.dumps({'duration':transport.duration,'schedule':schedule,
                         'recipes':{k:v.tolist() for k,v in transport.recipes.items()}},sort_keys=True,allow_nan=False).encode())
    if hasattr(transport,'backend_identity'):
        h.update(json.dumps(transport.backend_identity,sort_keys=True).encode())
    return h.hexdigest()


def save(out,module,transport,concentration,incoming,outgoing,step,history=None,*,native_precision=False,native_file_io=False):
    p=Path(out);p.mkdir(exist_ok=False)
    if module.time<0 or module.time>transport.duration:raise ValueError('checkpoint time outside schedule')
    file_options={'file_native':True} if native_file_io else {}
    module.checkpoint(p/'native',include_native_precision=native_precision,**file_options)
    f=p/'transport.npz'
    np.savez_compressed(f,concentration=concentration,incoming=incoming,outgoing=outgoing)
    meta=dict(transport_identity=transport_identity(transport),transport_prefix_sha256=transport_identity(transport,until_s=module.time),transport_sha256=digest(f),
              native_receipt_sha256=digest(p/'native'/'checkpoint.json'),
              time_s=float(module.time),step=int(step))
    if history is not None:
        f=p/'history.json';f.write_text(json.dumps(history,allow_nan=False)+'\n')
        meta['history_sha256']=digest(f)
    (p/'manifest.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    return meta


def restore(path,module,transport, *, allow_future_schedule_branch=False, native_file_io=False):
    p=Path(path)
    m=json.loads((p/'manifest.json').read_text())
    expected=dict(transport_identity=transport_identity(transport),transport_sha256=digest(p/'transport.npz'),
                  native_receipt_sha256=digest(p/'native'/'checkpoint.json'))
    if allow_future_schedule_branch:
        expected.pop('transport_identity')
        expected['transport_prefix_sha256']=transport_identity(transport,until_s=m['time_s'])
    if any(m.get(k)!=v for k,v in expected.items()):raise ValueError('transport checkpoint identity mismatch')
    with np.load(p/'transport.npz',allow_pickle=False) as a:
        x={k:a[k] for k in ('concentration','incoming','outgoing')}
    shapes={'concentration':(module.n,len(module.components)), 'incoming':(len(module.components),),'outgoing':(len(module.components),)}
    if any(x[k].shape!=v or not np.isfinite(x[k]).all() for k,v in shapes.items()):raise ValueError('transport checkpoint array mismatch')
    if m['time_s']!=json.loads((p/'native'/'checkpoint.json').read_text())['time_s'] or not 0<=m['time_s']<=transport.duration:
        raise ValueError('checkpoint clock mismatch')
    if 'history_sha256' in m:
        h=p/'history.json'
        if digest(h)!=m['history_sha256']:raise ValueError('checkpoint history checksum mismatch')
        x['history']=json.loads(h.read_text())
    file_options={'file_native':True} if native_file_io else {}
    module.restore(p/'native',**file_options)
    return x|{'time_s':m['time_s'],'step':m['step']}
