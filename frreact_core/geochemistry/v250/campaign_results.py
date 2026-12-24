"""Read native and historical saved states and the faces applied during transport."""
from hashlib import sha256
import csv
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
import re
from xml.etree import ElementTree as ET
import base64
import struct
import zipfile

import numpy as np

from project_results.store import sha256_file
from project_results.workflow import local_file
from visualization.flow_paths import integrate_streamlines
from . import g1_checkpoint, g1_fields, g1_progress

YEAR=31557600
KEY=re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}')
ROOT=Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(path.read_bytes())


def campaign(reg,name):
    if not KEY.fullmatch(name):
        raise ValueError('无效的队列名称')
    folder=reg.store.root.parent/'campaigns'/name
    settings=read(folder/'campaign.json')
    if settings['project']!=reg.project_id or settings['schema']!='frreact.supply-campaign/1':
        raise ValueError('连续供液队列与项目不一致')
    return folder,settings,read(folder/'queue.json')


def waiting_for_compute_slot(state, branch, lock_path):
    """Identify the campaign executor actually blocked on the shared Linux/WSL flock."""
    if state.get('branch') != branch or state.get('state') != 'RUNNING' or not state.get('executor_pid'):
        return False
    import psutil
    pid = state['executor_pid']
    try:
        if psutil.Process(pid).create_time() != state.get('executor_created'):
            return False
        stat = lock_path.stat()
        device = f'{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}'
        for line in Path('/proc/locks').read_text().splitlines():
            if line.split()[1:7] == ['->', 'FLOCK', 'ADVISORY', 'WRITE', str(pid), device]:
                return True
    except (OSError, psutil.Error):
        pass
    return False


def publications(folder, settings, state):
    path=folder/'milestones/index.json'
    try:
        index=read(path)
    except FileNotFoundError:
        return {}
    if (index['schema'],index['project'],index['campaign'])!=(
            'frreact.campaign-milestones/1',settings['project'],settings['name']):
        raise ValueError('空间结果索引与供液计划不一致。')
    return {branch: row['snapshots'] for branch,row in index['histories'].items()
            if row['run'] and row['run']==state['runs'].get(branch)}


def catalog(reg, *, include_windows=True, name=None):
    result=[]
    for dirname in sorted((reg.store.root.parent/'campaigns').glob('*/campaign.json')):
        if name is not None and dirname.parent.name!=name:
            continue
        if read(dirname)['project']!=reg.project_id:
            continue
        folder,settings,state=campaign(reg,dirname.parent.name)
        published=publications(folder,settings,state)
        cases=[]
        for branch,plan in settings['plans'].items():
            steps=plan['stages']
            case=dict(branch=branch,fluids=[s['fluid'] for s in steps],target_s=sum(s['duration_s'] for s in steps),
                      accepted_s=0.,windows=[],state='QUEUED')
            run=state['runs'].get(branch)
            if run:
                project=Path(settings['store'])/reg.project_id/'results'
                row=read(local_file(project,Path(run)/'run_manifest.json'))
                if include_windows:
                    end=0.
                    for i,w in enumerate(row.get('windows',[])):
                        end+=w['accepted_s']
                        case['windows'].append(dict(index=i,checkpoint=w['run'],stage=w['stage'],time_s=end))
                    if end!=row['accepted_s']:
                        raise ValueError('计划累计时间与窗口登记不一致')
                case.update(run=run,state=row['status'],accepted_s=row['accepted_s'],checkpoint=row.get('last_checkpoint'))
                if row['status'] in ('PAUSED','QUEUED') and waiting_for_compute_slot(
                        state, branch, reg.store.root/'v250_native_compute.lock'):
                    case['state']='WAITING_FOR_COMPUTE_SLOT'
                if include_windows:
                    case.update(g1_progress.supply(project,row))
                else:
                    # Per-step progress is atomically committed after the native checkpoint.
                    # A missing sidecar leaves the last registered batch available.
                    child=row.get('active_child')
                    progress=g1_progress.read(project/child/'fields/g1_native') if child else None
                    if progress and progress['recovery_stage'] and progress['first_s']==row['accepted_s']:
                        case.update(progress_s=progress['end_s'],recovery_run=child,recovery_stage=progress['recovery_stage'])
                    else:
                        case.update(progress_s=case['accepted_s'],recovery_run=case['checkpoint'],recovery_stage=None)
                case.update(recoverable=bool(case['recovery_run']),error=row.get('error'),
                            stop_reason=row.get('stop_reason'))
                case['charge_mode']='strict' if row.get('charge_replay') else 'regular'
            case['published']=[dict(time_s=s['time_s'],checkpoint=s['source']['checkpoint'])
                               for s in published.get(branch,[]) if s['time_s']<=case['accepted_s']]
            ready={s['time_s'] for s in case['published']}
            end=0.
            case['pending_stage_end_s']=[]
            for step in steps:
                end+=step['duration_s']
                if end<=(case.get('progress_s') or case['accepted_s']) and end not in ready:
                    case['pending_stage_end_s'].append(end)
            cases.append(case)
        result.append(dict(name=settings['name'],release=settings['release'],model=settings['model'],
                           state=state['state'],observed_at=state.get('observed_at'),cases=cases,
                           peak_rss_bytes=state.get('peak_rss_sum_bytes'),mpi_ranks=len(state.get('last_mpi_sample',[])),
                           error=state.get('error')))
    return result


def checked_native(results,run):
    folder=local_file(results,Path(run)/'run_manifest.json').parent
    row=read(folder/'run_manifest.json')
    if row.get('scientific_validation')==g1_checkpoint.ACCEPTED and row['status']=='COMPLETED':
        native=folder/'fields/g1_native'
        registered={v['path']:v['sha256'] for v in row['artifacts']}
        docs=[]
        digests=[]
        for name in ('result.json','configuration.json'):
            path=local_file(native,name)
            digest=sha256_file(path)
            if digest!=registered.get('fields/g1_native/'+name):
                raise ValueError('窗口的原生登记已变化')
            docs.append(read(path))
            digests.append(digest)
        return native,dict(stages=g1_checkpoint.stages(docs[0]),source_sha256=digests[0],
                           configuration_sha256=digests[1]),*docs
    if row.get('scientific_validation')!=g1_checkpoint.HISTORICAL:
        raise ValueError('窗口尚无可恢复的原生状态')
    audit=local_file(folder,'fields/g1_audit/audit.json')
    registered=next(r for r in row['artifacts'] if r['path']=='fields/g1_audit/audit.json')
    if sha256_file(audit)!=registered['sha256']:
        raise ValueError('窗口独审登记已变更')
    proof=read(audit)
    native=folder/'fields/g1_native'
    for name,key in [('result.json','source_sha256'),('configuration.json','configuration_sha256')]:
        if sha256_file(local_file(native,name))!=proof[key]:
            raise ValueError('窗口源码记录与独审身份不同')
    return native,proof,read(native/'result.json'),read(native/'configuration.json')


def load_spatial_field(native,row):
    folder=native if row.get('mode')==g1_checkpoint.MODE else native.parent/'g1_audit'
    path=local_file(folder,Path(row['field_path']).name)
    if sha256_file(path)!=row['field_sha256']:
        raise ValueError('空间数组与检查点不匹配')
    return path


def initial_fields(spec,cfg):
    owner = Path(os.environ.get('FRREACT_RESEARCH_ROOT', ROOT)).resolve()
    path=local_file(owner,spec['reference_vti'])
    if sha256_file(path)!=spec['reference_sha256'] or not any(
            sha256_file(Path(p)/'independent_audit.json')==spec['initial_audit_sha256'] for p in cfg['initial_screen_sources']):
        raise ValueError('A0 三维库存未绑定本计划的独审初态')
    shape=tuple(cfg['transport_shape'])
    fields={}
    for item in ET.parse(path).findall('.//CellData/DataArray'):
        key=item.attrib['Name']
        if 'net_from_A0' in key or 'last_actual_interval' in key:
            continue
        if item.attrib['type'] not in ('Float64','Float32') or item.attrib['format']!='binary':
            raise ValueError('A0 场格式未登记')
        payload=base64.b64decode(item.text)
        n=struct.unpack_from('<I',payload)[0]
        if n!=len(payload)-4:
            raise ValueError('初态 VTI 字节数不符')
        fields[key]=np.frombuffer(payload,offset=4,dtype='<f8' if item.attrib['type']=='Float64' else '<f4').reshape(shape)
    return fields


def full_faces(faces,drive):
    shape=tuple(n+int(i==0) for i,n in enumerate(faces[0].shape))
    div=np.zeros(shape)
    complete=[]
    for i,q in enumerate(faces):
        lo=[slice(None)]*3;hi=lo.copy();lo[i]=slice(None,-1);hi[i]=slice(1,None)
        div[tuple(lo)]+=q
        div[tuple(hi)]-=q
        sizes=[(0,0)]*3;sizes[i]=(1,1)
        complete.append(np.pad(q,sizes))
    moved=np.moveaxis(complete[drive],drive,0)
    moved[0]=np.take(div,0,axis=drive)
    moved[-1]=-np.take(div,-1,axis=drive)
    return complete


def cell_velocity(full,spacing):
    """Cell-centred Darcy flux in local XYZ from signed ZYX faces and ZYX spacings."""
    v=[]
    for i,f in enumerate(full):
        area=np.prod(np.delete(spacing,i))
        axial=np.moveaxis(f,i,0)
        v.append(np.moveaxis((axial[:-1]+axial[1:])/(2*area),0,i))
    return np.stack(v[::-1],axis=-1)


def reconstruct(faces,permeability,spacing,axis,mu,drop):
    drive='zyx'.index(axis)
    full=full_faces(faces,drive)
    area=np.prod(np.delete(spacing,drive))
    k=np.moveaxis(permeability,drive,0)
    q=np.moveaxis(full[drive],drive,0)
    half=mu*spacing[drive]/(2*area*k)
    steps=q[1:-1]*(half[1:]+half[:-1])
    pressure=np.empty_like(k)
    pressure[-1]=q[-1]*half[-1]
    pressure[:-1]=pressure[-1]+np.cumsum(steps[::-1],axis=0)[::-1]
    scale=max(abs(drop),np.finfo(float).tiny)
    mismatch=float(np.max(np.abs(pressure[0]+q[0]*half[0]-drop))/scale)
    p=np.moveaxis(pressure,0,drive)
    # Recover pressure along the forcing axis and check all transverse edges independently.
    for i in range(3):
        k=np.moveaxis(permeability,i,0); area=np.prod(np.delete(spacing,i))
        predicted=np.moveaxis(faces[i],i,0)*mu*spacing[i]/(2*area)*(1/k[1:]+1/k[:-1])
        mismatch=max(mismatch,float(np.max(abs(np.diff(np.moveaxis(p,i,0),axis=0)+predicted))/scale))
    if mismatch>1e-7:
        raise ValueError(f'实际通量重建的水力压力与压差不符 ({mismatch:.3g})')
    return full,cell_velocity(full,spacing),p,mismatch


def window_at(windows,index,time_s):
    """Locate a batch using its accepted clock. An exact native update is selected separately."""
    if not windows:
        raise ValueError('该方案还没有已保存窗口。')
    if time_s is None:
        initial=index=='initial'
        wi=0 if initial else len(windows)-1 if index=='latest' else int(index)
        if not 0<=wi<len(windows):
            raise ValueError(f'所选窗口超出已保存范围（0 至 {len(windows)-1}）。')
        return wi,initial,None
    if index not in (None,'latest'):
        raise ValueError('请选择按批次或按物理时刻读回。')
    t=float(time_s)
    if not math.isfinite(t) or t<0:
        raise ValueError('所选时刻须为非负有限秒数。')
    if t==0:
        return 0,True,None
    ends=np.cumsum([w['accepted_s'] for w in windows],dtype=np.float64)
    wi=int(np.searchsorted(ends,t))
    if wi==len(ends):
        raise ValueError(f'所选时刻超过已保存终点 {ends[-1]/YEAR:.12g} 年。')
    return wi,False,t


def update_at(accepted,initial,time_s):
    if not accepted:
        raise ValueError('窗口没有接受的原生更新。')
    if time_s is None:
        return accepted[0 if initial else -1]
    for step in accepted:
        if step['geologic_clock']['end_s']==time_s:
            return step
    # Include the previous batch endpoint when the requested time is in its first interval.
    times=[accepted[0]['geologic_clock']['start_s'],*[r['geologic_clock']['end_s'] for r in accepted]]
    if times[0]<time_s<times[-1]:
        pos=int(np.searchsorted(times,time_s))
        raise ValueError(f'此时刻未保存原生更新。相邻保存时刻为 {times[pos-1]:.17g} 秒和 {times[pos]:.17g} 秒。')
    raise ValueError('窗口登记与原生更新时钟不一致。')


def phase_from_field(field):
    if isinstance(field,str) and field.startswith('mineral_') and field.endswith('_mol'):
        return field[len('mineral_'):-len('_mol')].removesuffix('_change_from_A0')
    return None


def mineral_history(rows, phase, meta, initial_stock, selected_stock):
    """Whole-rock mineral changes at saved updates between A0 and the displayed state."""
    points = [dict(stage='A0', time_s=0., fluid=None, temperature_C=None,
                   net_from_A0_mol=0., field_sha256=meta['initial_sha256'])]
    end = meta['field_time_s']
    for row in rows:
        if points[-1]['time_s'] == end:
            break
        stop = row['end_s']
        amount = row['cumulative_mineral_changes_mol'][phase]
        if (row['start_s'] != points[-1]['time_s'] or not row['start_s'] < stop <= end
                or not math.isfinite(amount)):
            raise ValueError('矿物库存序列的时钟或库存无效。')
        points.append(dict(stage=row['stage'], time_s=stop, fluid=row['fluid'],
                           temperature_C=row['temperature_C'], net_from_A0_mol=amount,
                           field_sha256=row['field_sha256']))
    last = points[-1]
    if (last['time_s'], last['stage'], last['field_sha256']) != (
            end, meta['field_stage'], meta['state_field_sha256']):
        raise ValueError('矿物历史未到达所选的已保存空间状态。')
    if (selected_stock.shape != initial_stock.shape or not np.isfinite(selected_stock).all()
            or not np.isfinite(initial_stock).all()):
        raise ValueError('矿物库存的空间范围或格点值无效。')
    differences = (selected_stock-initial_stock).ravel()
    measured = math.fsum(differences)
    # The native auditor sums the same cell differences sequentially down the cell axis.
    # Bound the reduction roundoff by the sum of absolute cell differences.
    neps = differences.size*np.finfo(float).eps
    bound = neps/(1-neps)*math.fsum(abs(differences))
    if abs(measured-last['net_from_A0_mol']) > bound:
        raise ValueError('所选格点库存与整域库存变化不一致。')
    amounts = [p['net_from_A0_mol'] for p in points]
    return dict(phase=phase, initial_stock_mol=math.fsum(initial_stock.ravel()),
                selected_stock_mol=math.fsum(selected_stock.ravel()), cellwise_change_mol=measured,
                min_index=amounts.index(min(amounts)), max_index=amounts.index(max(amounts)), points=points)


def endpoint(reg,name,branch,index='latest',*,time_s=None,history_field=None):
    folder,settings,state=campaign(reg,name)
    if branch not in state['runs']:
        raise ValueError('方案尚未登记')
    run=state['runs'][branch]
    results=Path(settings['store'])/reg.project_id/'results'
    schedule=read(local_file(results,Path(run)/'run_manifest.json'))
    windows=schedule['windows']
    wi,initial,target=window_at(windows,index,time_s)
    checkpoint=windows[wi]['run']
    native,ledger,native_result,cfg=checked_native(results,checkpoint)
    accepted=[s for s in native_result['stages'] if s.get('state')=='ACCEPTED']
    selected=update_at(accepted,initial,target)
    saved=ledger.get('verified_stages') or ledger['stages']
    entries={r['stage']:r for r in saved}
    row=entries[selected['stage']]
    if row['start_s']!=selected['geologic_clock']['start_s'] or row['end_s']!=selected['geologic_clock']['end_s']:
        raise ValueError('原生状态与检查点时钟不一致。')
    spec=read(folder/'spatial.json')
    a0=initial_fields(spec,cfg)
    timed=[s for s in accepted if s['geologic_clock']['end_s']<=selected['geologic_clock']['start_s']]
    if timed:
        before=entries[timed[-1]['stage']]
        with np.load(load_spatial_field(native,before)) as data:
            liquid_before=data['liquid_volume_m3']
    elif cfg.get('restart'):
        prior=cfg['restart']
        parent=Path(prior['parent'])
        if not parent.resolve().is_relative_to(results.resolve()):
            raise ValueError('非本实验的水力父态')
        prev,proof,_,_=checked_native(results,parent.parent.parent.name)
        if (proof['source_sha256']!=prior['parent_result_sha256']
                or proof['configuration_sha256']!=prior['parent_config_sha256']):
            raise ValueError('水力输入父态版本冲突')
        item=next(r for r in (proof.get('verified_stages') or proof['stages']) if r['stage']==prior['stage'])
        with np.load(load_spatial_field(prev,item)) as data:
            liquid_before=data['liquid_volume_m3']
    else:
        liquid_before=a0['liquid_volume_m3']
    grid_file=Path(cfg['grid_path'])
    rock_file=next(Path(p) for p in cfg['data_sha256'] if Path(p).name==spec['hydraulic_configuration'])
    if any(sha256_file(p)!=cfg['data_sha256'][str(p)] for p in (grid_file,rock_file)):
        raise ValueError('参考物性文件与运行时身份不一致')
    rock=read(rock_file)
    with np.load(grid_file) as grid:
        bulk=grid['bulk_m3']
        initial_liquid=grid['water_m3']
        reference=np.exp(np.einsum('g,gzyx->zyx',np.log([rock['classes'][str(i)]['K_m2'] for i in grid['class_ids']]),grid['by_class_m3']/bulk))
    def material_K(liquid):
        if np.any((liquid<=0)|(liquid>bulk+4*np.spacing(bulk))):
            raise ValueError('格点液相体积超出冻结物性模型范围')
        return reference*(np.minimum(liquid,bulk)/initial_liquid)**cfg['hydraulic_feedback']['exponent']
    applied_k=material_K(liquid_before)
    details=selected['boundary_transport']
    face_ref=details['faces']
    face_path=local_file(native,face_ref['archive'])
    if sha256_file(face_path)!=face_ref['sha256']:
        raise ValueError('输运使用的面通量归档已变更')
    keys=('qz','qy','qx')
    with np.load(face_path) as f:
        q=[f[k] for k in keys]
        face_arrays={k:f[k] for k in f.files}
    fingerprint=sha256()
    for array in q:
        fingerprint.update(np.ascontiguousarray(array,dtype='<f8').tobytes())
    if fingerprint.hexdigest()!=face_ref['signed_face_sha256']:
        raise ValueError('有向净通量身份不一致')
    shape=tuple(cfg['transport_shape'])
    spacing=np.asarray(reg.spacing)*np.asarray(reg.shape[::-1])/np.asarray(shape[::-1])
    hydro=rock['hydraulics']
    drop=details['hydraulic_feedback']['equivalent_pressure_drop_Pa']
    full,velocity,pressure,err=reconstruct(q,applied_k,spacing[::-1],hydro['axis'],hydro['viscosity_Pa_s'],drop)
    if initial:
        fields=a0.copy()
        for feed in cfg['inlet_sources']['labels']:
            fields.setdefault('inlet_'+feed+'_kg',np.zeros(shape))
    else:
        data_path=load_spatial_field(native,row)
        fields,_,_=g1_fields.read_fields(native,selected,data_path,cfg,grid_path=grid_file)
        with np.load(data_path) as data:
            fields.update({k:data[k] for k in ('liquid_volume_m3','temperature_C')})
            fields.update({'gas_'+str(g)+'_mol':data['gas_mol'][...,j] for j,g in enumerate(data['gas_names'])})
    for key,value in a0.items():
        if key.startswith('mineral_') and key.endswith('_mol') and key in fields:
            fields[key[:-4]+'_change_from_A0_mol']=fields[key]-value
    fields['porosity_change_from_A0']=fields['porosity']-a0['porosity']
    fields['pore_volume_m3']=fields['porosity']*bulk
    fields['gas_volume_m3']=fields['pore_volume_m3']-fields['liquid_volume_m3']
    fields['effective_K_state_m2']=material_K(fields['liquid_volume_m3'])
    fields['effective_K_applied_m2']=applied_k
    fields['Darcy_hydraulic_gauge_Pa']=pressure
    fields['Darcy_velocity_m_s']=velocity
    fields['Darcy_speed_m_s']=np.linalg.norm(velocity,axis=-1)
    for k,f in zip(keys,full,strict=True):
        face_arrays['full_'+k]=f
    first_center=np.asarray(reg.origin)
    direction=np.array(reg.coordinates().get('direction') or np.eye(3)).reshape(3,3)
    corner=first_center-direction@(.5*np.array(reg.spacing))
    for key in list(fields):
        if key.startswith('inlet_') and key.endswith('_kg'):
            fields[key+'_per_kg_water']=fields[key]/fields['water_kg']
    stat=selected['workers']
    info=dict(run=run,branch=branch,window=wi,checkpoint=checkpoint,field_stage='A0' if initial else selected['stage'],
              field_time_s=0. if initial else row['end_s'],applied_interval=selected['geologic_clock'],
              state_field_sha256=spec['reference_sha256'] if initial else row['field_sha256'],
              applied_temperature_C=row['temperature_C'],
              cumulative_imposed_inlet_m3=0. if initial else row.get('cumulative_nominal_inlet_m3'),
              cumulative_inlet_solvent_per_initial_dry_rock=0. if initial else row.get('cumulative_actual_inlet_solvent_to_initial_dry_rock_kg_per_kg'),
              applied_faces_sha256=face_ref['sha256'],signed_face_sha256=fingerprint.hexdigest(),
              source_audit_sha256=sha256_file(native.parent/'g1_audit/audit.json') if 'verified_stages' in ledger else None,
              source_checkpoint_sha256=ledger['source_sha256'],initial_sha256=spec['reference_sha256'],
              material_model=settings['model'],release=next((t['from_release'] for t in settings.get('checkpoint_transitions',[])
                  if wi<t['windows_before'][branch]),settings['release']),grid_zyx=shape,geometry_zyx=reg.shape,
              spacing_xyz_m=spacing.tolist(),low_corner_xyz_m=corner.tolist(),direction=direction.tolist(),
              axis=hydro['axis'],pressure_drop_Pa=drop,flow_m3_s=details['inward_volume_m3_s'],
              pressure_reconstruction_relative_error=err,
              rank_cells=[w['accepted_locally'] for w in stat],mpi_size=cfg['MPI_ranks'],
              chemistry_slowest_rank_s=max(w['wall_s'] for w in stat),
              hydraulic_wall_s=details['hydraulic_feedback']['solve_and_face_build_wall_s'],
              transport_wall_s=details['transport_wall_s'])
    if history_field is not None:
        phase = phase_from_field(history_field)
        key = f'mineral_{phase}_mol'
        if not phase or key not in fields or key not in a0 or phase not in row['cumulative_mineral_changes_mol']:
            raise ValueError('请选择原生检查点记录的矿物库存或其相对初态变化。')
        if 'stages' in ledger:
            segments=[saved]
            for w in reversed(windows[:wi]):
                _,prior_ledger,_,_=checked_native(results,w['run'])
                segments.append(prior_ledger.get('verified_stages') or prior_ledger['stages'])
                if 'verified_stages' in prior_ledger:
                    break
            saved=[r for segment in reversed(segments) for r in segment]
        info['mineral_history'] = mineral_history(saved, phase, info, a0[key], fields[key])
    return fields,face_arrays,info


def streamline_seeds(shape,axis):
    drive='zyx'.index(axis)
    transverse=[i for i in range(3) if i!=drive]
    layout=[np.unique(np.linspace(1,shape[i]-2,6).round().astype(int)) for i in transverse]
    seeds=np.zeros((len(layout[0])*len(layout[1]),3),int)
    seeds[:,transverse]=np.stack(np.meshgrid(*layout,indexing='ij'),axis=-1).reshape(-1,2)
    return seeds


def paths(fields,meta):
    shape=np.array(meta['grid_zyx'])
    seeds=streamline_seeds(shape,meta['axis'])
    # Integrate on physical local axes; transform the path to world XYZ on export.
    spacing=np.asarray(meta['spacing_xyz_m'])
    r=integrate_streamlines(fields['Darcy_velocity_m_s'],np.ones(tuple(shape),bool),spacing,spacing*.5,
                            axis=meta['axis'],direction=1,seed_zyx=seeds)
    return dict(points_roi_xyz_m=r['points_xyz_m'].tolist(),offsets=r['offsets'].tolist(),records=r['records'],
                seeds_zyx=seeds.tolist(),definition='Instantaneous Darcy streamlines of the archived applied faces; RK2 in coarse-cell velocities')


def _units(name):
    if name.endswith('_per_kg_water'):
        return 'kg/kg water'
    if name in ('porosity', 'porosity_change_from_A0', 'gas_saturation') or name.endswith('_fraction'):
        return 'm³/m³'
    suffixes = {'_mol':'mol', '_kg':'kg', '_m3':'m³', '_m2':'m²',
                '_m_s':'m/s', '_Pa':'Pa', '_C':'°C'}
    return next((unit for suffix,unit in suffixes.items() if name.endswith(suffix)), '1')


def _comparison_states(reg,name,branch,window,field,other_branch,other_window,time_s,other_time_s,
                       with_history=False):
    history = {'history_field':field} if with_history and phase_from_field(field) else {}
    first, _, info = endpoint(reg, name, branch, window,time_s=time_s,**history)
    second = second_info = None
    if other_branch is not None:
        second, _, second_info = endpoint(reg,name,other_branch,'latest' if other_window is None else other_window,time_s=other_time_s)
        for key in ('grid_zyx','low_corner_xyz_m','spacing_xyz_m','direction','initial_sha256','material_model'):
            if info[key] != second_info[key]:
                raise ValueError('两个结果的坐标、岩石初态或物性模型不同')
    elif other_time_s is not None or other_window is not None:
        raise ValueError('请选择参照方案。')
    options = sorted(k for k,value in first.items() if value.ndim==3 and (second is None or k in second))
    if field not in options:
        raise ValueError('所选状态没有此标量场。请选择可比较的已接受结果。')
    if not np.isfinite(first[field]).all() or second is not None and not np.isfinite(second[field]).all():
        raise ValueError('原生场含未定义值，请使用原数组导出')
    return first,info,second,second_info,options


def comparison(reg, name, branch, window, field, other_branch=None, other_window=None, with_paths=False,
               *,time_s=None,other_time_s=None,with_difference=False,with_history=False):
    """Give both states identical units, seeds, geometry and a common absolute colour scale."""
    first,info,second,second_info,options=_comparison_states(reg,name,branch,window,field,other_branch,other_window,time_s,other_time_s,with_history)
    def payload(values, meta):
        scalar = values[field]
        return dict(meta=meta,values=scalar.ravel().tolist(),
                    streamlines=paths(values,meta) if with_paths else None)
    lower,upper=float(first[field].min()),float(first[field].max())
    if second is not None:
        lower=min(lower,float(second[field].min()))
        upper=max(upper,float(second[field].max()))
    answer=dict(options=options,field=field,unit=_units(field),range=[lower,upper],
                primary=payload(first,info),comparison=payload(second,second_info) if second is not None else None)
    if with_difference:
        if second is None:
            raise ValueError('差值需要两个已保存状态。')
        delta=first[field]-second[field]
        limit=float(np.abs(delta).max())
        answer['difference']=dict(values=delta.ravel().tolist(),range=[-limit,limit])
    return answer


def _vtk_array(parent, name, array, components=1):
    data=np.asarray(array)
    integer=data.dtype.kind in 'iu'
    buffer=np.ascontiguousarray(data, dtype='<i8' if integer else '<f8').tobytes()
    attrs=dict(type='Int64' if integer else 'Float64',format='binary',
               NumberOfComponents=str(components))
    if name:
        attrs['Name']=name
    entry=ET.SubElement(parent,'DataArray',attrs)
    entry.text=base64.b64encode(struct.pack('<Q',len(buffer))+buffer).decode('ascii')


def _published_vtk_array(entry):
    if entry.attrib['format']!='binary':
        raise ValueError('已发布空间数组格式不受支持。')
    data=base64.b64decode(entry.text)
    size,=struct.unpack_from('<Q',data)
    if size!=len(data)-8:
        raise ValueError('已发布空间数组长度不符。')
    return np.frombuffer(data,dtype={'Float64':'<f8','Int64':'<i8'}[entry.attrib['type']],offset=8)


def published_scene(reg,name,branch,time_s,field,with_paths=False):
    folder,settings,state=campaign(reg,name)
    matches=publications(folder,settings,state).get(branch,[])
    saved=next((row for row in matches if row['time_s']==float(time_s)),None)
    if saved is None:
        raise ValueError('所选时间尚无完整发布的空间结果。')
    archive=local_file(folder/'milestones',saved['archive'])
    if sha256_file(archive)!=saved['archive_sha256']:
        raise ValueError('已发布空间包与登记指纹不一致。')
    with zipfile.ZipFile(archive) as package:
        meta=json.loads(package.read('fields.json'))
        if (meta['branch']!=branch or meta['run']!=state['runs'][branch] or meta['field_time_s']!=saved['time_s']
                or any(meta[key]!=value for key,value in saved['source'].items())):
            raise ValueError('已发布空间包的来源或时钟不一致。')
        cells=ET.fromstring(package.read('cells.vti'))
        scalars={v.attrib['Name']:v for v in cells.findall('.//CellData/DataArray')
                 if v.attrib.get('NumberOfComponents')=='1'}
        if field not in scalars:
            raise ValueError('所选已发布状态没有此标量场。')
        data=_published_vtk_array(scalars[field])
        if data.size!=math.prod(meta['grid_zyx']) or not np.isfinite(data).all():
            raise ValueError('已发布空间场和网格不一致。')
        tracks=None
        track_meta=meta.pop('streamlines')
        if with_paths:
            vtp=ET.fromstring(package.read('streamlines.vtp'))
            xyz=_published_vtk_array(vtp.find('.//Points/DataArray')).reshape(-1,3)
            offsets=np.cumsum([0]+[r['point_count'] for r in track_meta['records']])
            if offsets[-1]!=len(xyz):
                raise ValueError('已发布流线与种子记录不一致。')
            coordinates=np.linalg.solve(meta['direction'],(xyz-meta['low_corner_xyz_m']).T).T
            tracks=dict(track_meta,points_roi_xyz_m=coordinates.tolist(),offsets=offsets.tolist())
    return dict(options=sorted(scalars),field=field,unit=meta['units'][field],
                range=[float(data.min()),float(data.max())],primary=dict(meta=meta,values=data.tolist(),streamlines=tracks))


def cells_vti(fields, meta):
    nz,ny,nx=meta['grid_zyx']
    ext=f'0 {nx} 0 {ny} 0 {nz}'
    vtk=ET.Element('VTKFile',type='ImageData',version='1.0',byte_order='LittleEndian',header_type='UInt64')
    orientation=np.asarray(meta['direction'])
    image=ET.SubElement(vtk,'ImageData',WholeExtent=ext,Origin=' '.join(map(str,meta['low_corner_xyz_m'])),
                        Spacing=' '.join(map(str,meta['spacing_xyz_m'])),
                        Direction=' '.join(map(str,orientation.ravel())))
    attributes={'Scalars':'porosity' if 'porosity' in fields else next(iter(fields))}
    if 'Darcy_velocity_m_s' in fields:
        attributes['Vectors']='Darcy_velocity_m_s'
    cell=ET.SubElement(ET.SubElement(image,'Piece',Extent=ext),'CellData',**attributes)
    for key,field in fields.items():
        if field.shape==(nz,ny,nx,3):
            _vtk_array(cell,key,field@orientation.T,3)
        elif field.shape==(nz,ny,nx):
            _vtk_array(cell,key,field)
        else:
            raise ValueError(f'场 {key} 的坐标支撑与登记网格不同')
    return ET.tostring(vtk,encoding='utf-8',xml_declaration=True)


def paths_vtp(scene, meta):
    coordinates=np.asarray(scene['points_roi_xyz_m'])@np.asarray(meta['direction']).T+meta['low_corner_xyz_m']
    offsets=np.asarray(scene['offsets'],dtype=np.int64)
    # Preserve seeds at stagnation as VTK vertices. A polyline requires at least two points.
    single=np.flatnonzero(np.diff(offsets)==1)
    lines=np.flatnonzero(np.diff(offsets)>1)
    vtk=ET.Element('VTKFile',type='PolyData',version='1.0',byte_order='LittleEndian',header_type='UInt64')
    piece=ET.SubElement(ET.SubElement(vtk,'PolyData'),'Piece',NumberOfPoints=str(len(coordinates)),
                        NumberOfVerts=str(len(single)),NumberOfLines=str(len(lines)),NumberOfStrips='0',NumberOfPolys='0')
    _vtk_array(ET.SubElement(piece,'Points'),None,coordinates,3)
    for kind,selected in (('Verts',single),('Lines',lines)):
        group=ET.SubElement(piece,kind)
        connectivity=[np.arange(offsets[i],offsets[i+1],dtype=np.int64) for i in selected]
        _vtk_array(group,'connectivity',np.concatenate(connectivity) if len(selected) else np.empty(0,dtype=np.int64))
        _vtk_array(group,'offsets',np.cumsum(np.diff(offsets)[selected],dtype=np.int64))
    _vtk_array(ET.SubElement(piece,'CellData'),'seed_id',np.r_[single,lines])
    return ET.tostring(vtk,encoding='utf-8',xml_declaration=True)


def export_difference(reg,name,branch,window,field,other_branch,other_window,*,time_s=None,other_time_s=None):
    if not other_branch:
        raise ValueError('请选择比较差值的参照方案。')
    first,primary,second,reference,_=_comparison_states(reg,name,branch,window,field,other_branch,other_window,time_s,other_time_s)
    receipt=dict(operation='primary minus reference, cell by cell',field=field,unit=_units(field),
                 primary=primary,reference=reference)
    cells=cells_vti({'difference_'+field:first[field]-second[field]},primary)
    out=BytesIO()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('difference.vti',cells)
        z.writestr('comparison.json',json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False))
    return out.getvalue()


def export_mineral_history(reg,name,branch,window,field,*,time_s=None):
    _,_,meta = endpoint(reg,name,branch,window,time_s=time_s,history_field=field)
    history = meta['mineral_history']
    stream = StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(('branch','phase','stage','time_s','fluid','temperature_C','initial_stock_mol',
                     'net_from_A0_mol','field_sha256','checkpoint','source_audit_sha256','source_checkpoint_sha256'))
    for row in history['points']:
        writer.writerow((branch,history['phase'],row['stage'],row['time_s'],row['fluid'],row['temperature_C'],
                         history['initial_stock_mol'],row['net_from_A0_mol'],row['field_sha256'],
                         meta['checkpoint'],meta['source_audit_sha256'],meta.get('source_checkpoint_sha256')))
    return stream.getvalue().encode('utf-8')


def export(reg, name, branch, window, kind, *,time_s=None):
    fields,faces,meta=endpoint(reg,name,branch,window,time_s=time_s)
    if kind=='vti':
        return cells_vti(fields,meta)
    if kind!='zip':
        raise ValueError('请选择 VTI 或包含面通量与流线的 ZIP')
    return endpoint_bundle(fields,faces,meta)


def endpoint_bundle(fields,faces,meta):
    receipt=dict(**meta,units={k:_units(k) for k in fields},
                 velocity='Darcy discharge per full face area. VTI vectors are in world XYZ.',
                 faces='Interior signed, positive and negative fluxes are copied from the accepted transport archive, in m³/s. Full exterior normal faces follow the recorded fixed-discharge and no-flow boundaries.',
                 pressure='Darcy_hydraulic_gauge_Pa is relative to the outlet. pressure_Pa is the absolute local chemistry/storage pressure.',
                 time_basis='State at field_time_s and steady faces actually used over applied_interval. At A0 the hydraulic field is that of the first applied supply interval.')
    return flow_bundle(cells_vti(fields,meta),faces,fields,meta,receipt)


def flow_bundle(cell_data,faces,fields,meta,receipt):
    tracks=paths(fields,meta)
    raw=BytesIO()
    np.savez_compressed(raw,**faces)
    receipt=dict(receipt,streamlines=dict(definition=tracks['definition'],seeds_zyx=tracks['seeds_zyx'],records=tracks['records']))
    out=BytesIO()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        z.writestr('cells.vti',cell_data)
        z.writestr('applied_faces.npz',raw.getvalue(),compress_type=zipfile.ZIP_STORED)
        z.writestr('streamlines.vtp',paths_vtp(tracks,meta))
        z.writestr('fields.json',json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False))
    return out.getvalue()
