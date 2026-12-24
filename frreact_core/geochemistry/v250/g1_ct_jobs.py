"""Run existing native D1/D2 sealed research on a registered five-year B state."""
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from project_results.store import _path_lock,sha256_file
from project_results.workflow import local_file

from . import g1_archive,g1_events,g1_fields,g1_regional_archive,g1_source_receipt,project_pipeline


SCENARIO='v250_g1_ct_sealed'
PROJECT='Example-CT'
REFERENCE='Example_day_B_5yr_01/extension'


def _read(path):
    return json.loads(path.read_bytes())


def r4_b_parent(db,project,row):
    """Find a complete native B run whose exact assets are registered."""
    settings=row['parameters'].get('event_settings',{})
    if (row['scenario_id']!=g1_events.SCENARIO or row['status']!='COMPLETED'
            or row.get('scientific_validation')!='AUDITED_EVENT_WINDOW'
            or row.get('model_duration_s')!=5.*31557600.
            or settings.get('event')!='B_supply' or settings.get('a0_mode')!=g1_events.R4_MODE):
        return None
    owner=db.run_dir(project,row['run_id'])
    cfg,result,audit=(local_file(owner,key) for key in
        ('fields/g1_native/configuration.json','fields/g1_native/result.json','fields/g1_audit/audit.json'))
    hashes={key:sha256_file(path) for key,path in zip(('configuration','result','audit'),(cfg,result,audit),strict=True)}
    registered={member['path']:member['sha256'] for member in row['artifacts']}
    manifest,proof,native=(_read(path) for path in (cfg,audit,result))
    last=proof['verified_stages'][-1]
    if (any(registered.get(path.relative_to(owner).as_posix())!=signature
            for path,signature in zip((cfg,result,audit),hashes.values(),strict=True))
            or hashes['result']!=proof['source_sha256']
            or hashes['configuration']!=proof['configuration_sha256']
            or (proof['execution_status'],last['fluid'],last['end_s'])!=('COMPLETE','B',5.*31557600.)
            or native['stages'][-1]['stage']!=last['stage']
            or manifest['geometry']!=project or manifest['phase_profile']!='brothers_r4_e19'
            or manifest['transport_shape']!=[25]*3):
        raise ValueError('R4 五年 B 原生阶段或已登记的独立审核发生变化')
    return cfg.parent,dict(kind='r4_native_five_year_b',run=row['run_id'],sha256=hashes)


def parent_runs(db,project,case):
    if project!=PROJECT:
        return []
    result=[]
    for row in db.list_runs(project,verify_dependencies=False):
        archive=row['parameters'].get('event_archive') if row['status']=='COMPLETED' else None
        if archive and archive.get('location')==REFERENCE:
            result.append(dict(run=row['run_id'],title=row['title']))
        elif row['scenario_id']==SCENARIO and row.get('science_status')=='RESEARCH_GATES_PASSED' and row['status']=='COMPLETED':
            result.append(dict(run=row['run_id'],title=row['title']+' · 已审核续接',
                               model=row['parameters']['ct_plan']['settings']['model']))
        elif r4_b_parent(db,project,row) is not None:
            result.append(dict(run=row['run_id'],title='R4-E19 · 五年 B 原生末态'))
    return result


def preview(db,project,settings,*,case,launcher,runtime,python,root):
    if project!=PROJECT or not launcher or runtime is None:
        raise ValueError('此 CT 研究入口需要已登记的 Example 项目、MPI 和 PhreeqcRM')
    if not isinstance(settings,dict) or set(settings)!={'model','parent_run','seconds','substeps'}:
        raise ValueError('提供研究结构、五年 B 任务、历时和输运步数')
    mode,seconds,steps=settings['model'],settings['seconds'],settings['substeps']
    if mode not in ('D1','D2'):
        raise ValueError('请选择 D1 或 D2 的 CT 研究结构')
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<=0.:
        raise ValueError('封闭历时须为有限的正秒数')
    if type(steps) is not int or not 4<=steps<=64 or steps%2:
        raise ValueError('同终点对照需要 4–64 个偶数输运步')
    parent_id=settings['parent_run']
    row=db.read_manifest(project,parent_id)
    restart=None
    start=157788000.
    if row['scenario_id']==SCENARIO and row['status']=='COMPLETED':
        if row.get('science_status')!='RESEARCH_GATES_PASSED' or row['parameters']['ct_plan']['settings']['model']!=mode:
            raise ValueError('续接需要相同结构并通过时间误差和守恒审核的区域检查点')
        owner=db.run_dir(project,parent_id)
        receipt=local_file(owner,'fields/ct_research/workbench_receipt.json')
        proof=_read(receipt)
        restart=local_file(owner,f'fields/ct_research/{mode}_half2/result.json').parent
        sealed=local_file(owner,f'fields/ct_research/{mode}_same_endpoint.json')
        files=[receipt,sealed,*[local_file(restart,name) for name in
                      ('result.json','configuration.json','network.npz','rock_sr.npz')]]
        recorded={r['path']:r['sha256'] for r in row['artifacts']}
        lineage={p.relative_to(owner).as_posix():sha256_file(p) for p in files}
        if (any(recorded.get(name)!=digest for name,digest in lineage.items())
                or proof['summary_sha256']!=sha256_file(sealed)
                or _read(sealed)['source_result_hashes'].get(str(restart))!=sha256_file(restart/'result.json')
                or not proof['accepted_endpoint_s']==_read(restart/'result.json')['accepted_elapsed_s']):
            raise ValueError('CT 原生续接档案与独立审核回执不同')
        parent=row['parameters']['ct_plan']['parent']
        if parent.get('kind')=='r4_native_five_year_b':
            origin=r4_b_parent(db,project,db.read_manifest(project,parent['run']))
            if origin is None or origin[1]!=parent:
                raise ValueError('R4 五年 B 基准档案发生变化')
            native=origin[0]
        else:
            native,_,_,hashes=g1_archive.verified_source(case,case/parent['location'])
            if hashes!=parent['sha256']:
                raise ValueError('五年 B 基准档案发生变化')
        start=proof['accepted_endpoint_s']
        parent_reference=dict(run=parent_id,files=lineage)
    else:
        origin=r4_b_parent(db,project,row)
        if origin is not None:
            native,parent=origin
        else:
            prior=g1_archive.anchor(case,row)
            if (row['status']!='COMPLETED' or prior is None or prior[0].relative_to(case).as_posix()!=REFERENCE
                    or prior[2]['verified_stages'][-1]['end_s']!=start):
                raise ValueError('请选原生五年 B 或审核通过的同结构区域末态')
            parent=row['parameters']['event_archive']
            native=prior[0]
        parent_reference=None
    if start+seconds/2.==start:
        raise ValueError('该步长低于当前物理时钟的浮点分辨率')
    work=case/'Example_day_postB_ct_regions_01'
    driver=local_file(case,'ct_sealed_window.py')
    audit=local_file(work,'audit_workbench_ct.py')
    paths=(driver,local_file(g1_source_receipt.entrypoint_dir(root),g1_source_receipt.DRIVER),audit,local_file(work,'audit_regions.py'),
           local_file(work,'audit_refinement.py'),local_file(root,'geochemistry/v250/connected_seal.py'),
           local_file(runtime,'runtime_manifest.json'))
    clean=dict(model=mode,parent_run=parent_id,seconds=float(seconds),substeps=steps)
    plan=dict(schema='frlbm.g1-ct-sealed-window/1',project=project,settings=clean,mpi_ranks=30,
        parent=parent,source_hashes={p.name:sha256_file(p) for p in paths},
        prescribed_external_transfer_m3_s=0.,physical_start_s=start,
        scientific_gate='Same physical time and same total transport updates in one step and two halves')
    if parent_reference is not None:
        plan['regional_parent']=parent_reference
    plan['identity']=project_pipeline.identity(plan)
    return (plan,native,driver,audit,restart)


def queue(db,project,settings,identity,**environment):
    plan,*_=preview(db,project,settings,**environment)
    if plan['identity']!=identity:
        raise ValueError('冻结输入变化，请重新预检结构计算')
    for row in db.list_runs(project,verify_dependencies=False):
        if row['scenario_id']==SCENARIO and row['parameters']['ct_plan']['identity']==identity:
            if row['status'] in ('RUNNING','QUEUED','COMPLETED'):
                return row['run_id'],False
    name='Example '+plan['settings']['model']+' 原生封闭对照'
    record=db.create_run(project,scenario_id=SCENARIO,title=name,solver_version='Thermoddem V1.10 / MPI 30',
        parameters=dict(ct_plan=plan),status='QUEUED')
    return record['run_id'],True


def execute(db,project,job,*,case,launcher,runtime,python,root):
    with (_path_lock(db.root/'v250_native_compute',wait_for_slot=True),
          _path_lock(db.root/'v250_reserved_archive_core',wait_for_slot=True)):
        row=db.read_manifest(project,job)
        if row['scenario_id']!=SCENARIO or row['status']!='QUEUED':
            return
        db.update_run(project,job,status='RUNNING',pid=os.getpid())
        try:
            saved=row['parameters']['ct_plan']
            plan,parent,driver,auditor,restart=preview(db,project,saved['settings'],case=case,
                                    launcher=launcher,runtime=runtime,python=python,root=root)
            if plan!=saved:
                raise ValueError('CT 科研任务提交后的冻结输入发生变化')
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(root,root/'gui',runtime,g1_source_receipt.entrypoint_dir(root),case))),
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            folder=db.run_dir(project,job)/'fields/ct_research'
            folder.mkdir()
            mode,seconds,steps=(plan['settings'][k] for k in ('model','seconds','substeps'))
            prefix=[str(launcher),'-n','30','--map-by','core',str(python),'-B',str(driver)]
            for suffix,dt,parts,previous in (('',seconds,steps,restart),('_half1',seconds*.5,steps//2,restart),
                       ('_half2',seconds*.5,steps//2,folder/(mode+'_half1'))):
                run=folder/(mode+suffix)
                command=prefix+[str(run),'--parent',str(parent),'--mode',mode,'--seconds',str(dt),'--substeps',str(parts)]
                if previous is not None:
                    command+=['--region-restart',str(previous)]
                subprocess.run(command,cwd=case,env=env,stdin=subprocess.DEVNULL,check=True)
                if _read(run/'result.json')['status']!='ACCEPTED':
                    raise ValueError(f'{mode+suffix} 原生状态未通过，详情见阶段回执')
            subprocess.run([str(python),'-B',str(auditor),str(folder),mode],cwd=case,env=env,check=True)
            complete(db,project,job)
        except Exception as error:
            db.update_run(project,job,status='FAILED',error=str(error))
            raise


def register_output(db,project,job):
    """Publish the independently audited regional comparison and its native lineage."""
    run=db.run_dir(project,job)
    row=db.read_manifest(project,job)
    mode=row['parameters']['ct_plan']['settings']['model']
    folder=run/'fields/ct_research'
    receipt_path=local_file(folder,'workbench_receipt.json')
    proof=_read(receipt_path)
    table=local_file(folder,mode+'_same_endpoint.json')
    field=local_file(folder,'verified_fields.npz')
    if (proof['model']!=mode or sha256_file(table)!=proof['summary_sha256']
            or sha256_file(field)!=proof['fields_sha256']):
        raise ValueError('结构场与独立审核回执不符')
    with np.load(field,allow_pickle=False) as source:
        values=g1_regional_archive.stage_fields(source,proof['phase_names'])
    volume=folder/'verified_fields.vti'
    g1_fields.write_vti(volume,values,proof['spacing_m'])
    members=[(receipt_path,'diagnostic'),(table,'diagnostic'),(field,'field'),(volume,'field')]
    for branch in (mode,mode+'_half1',mode+'_half2'):
        origin=folder/branch
        result=local_file(origin,'result.json')
        members.append((result,'diagnostic'))
        members.append((local_file(origin,'configuration.json'),'diagnostic'))
        native=_read(result)
        if native['status']!='ACCEPTED':
            raise ValueError('原生状态未在已审核路径上')
        for shard in native['shards']:
            p=local_file(origin,shard['archive'])
            if sha256_file(p)!=shard['sha256']:
                raise ValueError('已审核的 CT 原生分片已变化')
            members.append((p,'native_checkpoint'))
        for name,signature in (('network.npz','network_sha256'),('rock_sr.npz','rock_sr_sha256')):
            p=local_file(origin,name)
            identity=(_read(origin/'configuration.json') if name=='network.npz' else native)[signature]
            if sha256_file(p)!=identity:
                raise ValueError('CT 网络或岩石 Sr 检查点指纹已变化')
            members.append((p,'native_checkpoint'))
    present={member['path'] for member in row.get('artifacts',())}
    db._commit_artifacts(project,job,[
        db._describe_artifact(project,job,path,kind)
        for path,kind in members if path.relative_to(run).as_posix() not in present],replace=False)
    return proof


def complete(db,project,job):
    proof=register_output(db,project,job)
    trial_endpoint=proof['accepted_endpoint_s']
    accepted=trial_endpoint if proof['status']=='RESEARCH_GATES_PASSED' else None
    return db.update_run(project,job,status='COMPLETED',error=None,science_status=proof['status'],
                         model_duration_s=accepted,physical_endpoint_tested_s=trial_endpoint)


def status(db,project,job):
    row=db.read_manifest(project,job)
    if row['scenario_id']!=SCENARIO:
        raise ValueError('请选择 CT 封闭研究任务')
    answer=dict(run=job,status=row['status'],error=row.get('error'),settings=row['parameters']['ct_plan']['settings'],
               science_status=row.get('science_status'))
    if row['status']=='COMPLETED':
        path=db.run_dir(project,job)/'fields/ct_research/workbench_receipt.json'
        proof=_read(path)
        trial_endpoint=proof['accepted_endpoint_s']
        answer.update(trial_endpoint_s=trial_endpoint,
                      accepted_endpoint_s=trial_endpoint if proof['status']=='RESEARCH_GATES_PASSED' else None,
                      failed_scientific_metrics=proof['failed_scientific_metrics'])
    return answer


def fields(db,project,job):
    summary=status(db,project,job)
    if summary['status']!='COMPLETED':
        raise ValueError('CT 三维场需要独立守恒审核')
    run=db.run_dir(project,job)
    row=db.read_manifest(project,job)
    proof_path='fields/ct_research/workbench_receipt.json'
    field_path='fields/ct_research/verified_fields.npz'
    receipts={r['path']:r['sha256'] for r in row['artifacts']}
    paths=[local_file(run,p) for p in (proof_path,field_path)]
    if any(sha256_file(p)!=receipts[p.relative_to(run).as_posix()] for p in paths):
        raise ValueError('CT 科研场指纹已变化')
    proof=_read(paths[0])
    if sha256_file(paths[1])!=proof['fields_sha256']:
        raise ValueError('CT 科研场与独立守恒审核不符')
    with np.load(paths[1],allow_pickle=False) as source:
        variables=g1_regional_archive.stage_fields(source,proof['phase_names'])
    return variables,proof['spacing_m']
