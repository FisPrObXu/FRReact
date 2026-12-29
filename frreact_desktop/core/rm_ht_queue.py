"""PhreeqcRM hydrothermal jobs in the shared CT catalog and compute slot."""
import json
import os
from pathlib import Path
import subprocess

from geochemistry.v250.ct_verification_store import load,hashfile
from geochemistry.v250.gem_system import require,fingerprint,canonical
from .geo_request import store,encode,RUNTIME_HOME,VAR_DIR
from .object_model import Run,ModelRevision,Model,utc_now
from . import gem_queue

ROOT=VAR_DIR.resolve()/'requests/rm-ht'
SOLVER='PETSc + MPI + PhreeqcRM HT'
SERVICE='frreact-ct-rm-ht'


def rows(cat):
    return cat.query("SELECT * FROM runs WHERE solver=? ORDER BY json_extract(params_json,'$.dispatch.priority'),created,id",(SOLVER,))


def dashboard(cat):
    return cat.query("SELECT id,name,status,error,identity_hash,accepted_s,output_dir,solver,params_json,created "
        "FROM runs WHERE solver IN (?,?) ORDER BY CASE status WHEN 'RUNNING' THEN 0 WHEN 'QUEUED' THEN 1 ELSE 2 END,"
        "solver,json_extract(params_json,'$.dispatch.priority'),created,id",
        (SOLVER,gem_queue.SOLVER))


def head(jobs):
    """Keep the active owner, otherwise take the first eligible job in priority order."""
    active=next((r for r in jobs if r['status']=='RUNNING'),None)
    if active is not None:
        return active
    states={r['id']:r['status'] for r in jobs}
    for row in jobs:
        if row['status']=='QUEUED':
            parent=json.loads(row['params_json']).get('dispatch',{}).get('after_success')
            if not parent or states.get(parent)=='COMPLETED':
                return row
    return None


def _write_order(cat,keys,*,start=0):
    for position,key in enumerate(keys,start):
        change=cat.execute("UPDATE runs SET params_json=json_set(params_json,'$.dispatch.priority',?) "
                           "WHERE id=? AND status='QUEUED'",(position,key))
        require(change.rowcount==1,'队列已变化，请刷新后重试')


def move(cat,task,offset,expected,*,source='desktop'):
    """Reorder waiting CT jobs of one engine without dispatching or touching a checkpoint."""
    require(offset in (-1,1),'无效的排队位置')
    with cat.transaction():
        cat.execute('UPDATE runs SET status=status WHERE 0')
        jobs=dashboard(cat)
        row=next((r for r in jobs if r['id']==task),None)
        require(row is not None and row['status']=='QUEUED','只能调整排队中的任务')
        waiting=[r for r in jobs if r['solver']==row['solver'] and r['status']=='QUEUED']
        keys=[r['id'] for r in waiting]
        require(keys==list(expected),'队列已变化，请刷新后重试')
        i=keys.index(task)
        j=i+offset
        require(0<=j<len(keys),'无效的排队位置')
        keys[i],keys[j]=keys[j],keys[i]
        for r in waiting:
            parent=json.loads(r['params_json']).get('dispatch',{}).get('after_success')
            require(parent not in keys or keys.index(parent)<keys.index(r['id']),'须先完成前置任务')
        # Reserve the first priority for a running or interrupted predecessor.
        # It must stay ahead of its dependents if resumed from the desktop.
        dependencies={json.loads(r['params_json']).get('dispatch',{}).get('after_success') for r in waiting}
        predecessor=bool(dependencies.difference(keys).difference({None}))
        _write_order(cat,keys,start=int(predecessor))
        cat.audit('reorder','run',task,dict(source=source,previous=list(expected),order=keys))
        return keys


def resume_series(cat,tasks,*,require_success=False):
    """Order independent runs atomically. Only an explicit dependency requires success."""
    from project_results.store import _path_lock
    from geochemistry.v250.rm_ht_plan import verify
    require(len(tasks)>=2 and len(set(tasks))==len(tasks),'请选择不同的计算任务')
    with _path_lock(ROOT/'control'),gem_queue._restore_on_error() as release,cat.transaction():
        cat.execute('UPDATE runs SET status=status WHERE 0')
        require(not gem_queue.global_pause().exists(),'队列处于全局暂停')
        jobs=rows(cat)
        require(not any(r['status']=='RUNNING' or r['status']=='QUEUED' and r['id'] not in tasks
                        for r in jobs),'队列已变化，请刷新后重试')
        for i,task in enumerate(tasks):
            doc=registered(cat,task)
            verify(doc)
            row=cat.get_run(task)
            require(row['status'] in ('QUEUED','FAILED','PAUSED'),'当前状态不能恢复')
            flag=ROOT/row['identity_hash']/'pause-after-commit'
            if flag.exists():
                release(flag,gem_queue._paused_file(flag))
            parent=tasks[0] if i and require_success else None
            cat.execute("UPDATE runs SET status='QUEUED',updated=?,error='',"
                        "params_json=json_patch(params_json,json_object('dispatch',json_object('after_success',?))) "
                        "WHERE id=?", (utc_now(),parent,task))
            cat.audit('resume','run',task,dict(source='resume-series',previous=row['status'],
                                               series=tasks,after_success=parent))
        _write_order(cat,tasks)
    wake()


def ct_request(cat,task):
    if cat.get_run(task)['solver']==SOLVER:
        return registered(cat,task)
    return gem_queue.registered(cat,task)


def registered(cat,task):
    r=cat.get_run(task)
    require(r and r['solver']==SOLVER,'不是高温 PhreeqcRM 工单')
    key=r['identity_hash']
    root=ROOT/key
    path=root/(key+'.json')
    require(root.resolve()==root and root.parent==ROOT and not path.is_symlink()
            and str(path)==r['manifest_path'] and str(root)==r['output_dir']
            and hashfile(path)==cat.run_params(task)['input']['sha256'],'高温工单位置或摘要已改变')
    d=load(path)
    spec=json.loads(cat.scalar('SELECT spec_json FROM model_revisions WHERE id=?',(r['model_revision_id'],)))
    require(task=='run_'+key[:16] and fingerprint(d)==key and d['revision']==r['model_revision_id']
            and d['database_sha256']==r['database_sha256'] and d['kind']==r['purpose']
            and d['project_id']==r['project_id'] and d['sample_id']==r['sample_id']
            and d['plan']==spec['rm_ht'] and fingerprint(d['plan'])==d['model_sha256'],
            '高温工单模型或数据库不匹配')
    return d


def submit(cat,path,priority):
    from geochemistry.v250.rm_ht_plan import verify
    d=load(path)
    p=verify(d)
    m=p['model']
    key=fingerprint(d)
    task='run_'+key[:16]
    require(path.stem==key and d['kind']=='history' and m['ranks']>0,'Invalid frozen history')
    root=ROOT/key
    target=root/(key+'.json')
    require(root.resolve()==root and not target.is_symlink(),'Invalid work directory')
    label=m['specimen']+' · PhreeqcRM HT'
    db_id = p.get('continuous_ht', {}).get('source', 'PhreeqcRM HT')
    fluids=' / '.join(s['bath'] for s in d['schedule'])
    scope='限定剂量 '+fluids if p.get('experiment') else '持续供水情景'
    if p.get('experiment',{}).get('equilibrium_illite'):
        scope+=' · 24 phases (incl. Illite-Al)'
    title=label+f" · {d['schedule'][-1]['end_s']/31557600:g} yr · {scope} · Ti(IV)"
    project,sample,rid=d['project_id'],d['sample_id'],d['revision']
    model='mdl_rm_ht_'+sample
    if cat.get_run(task):
        require(registered(cat,task)==d,'Existing request differs')
        return task
    if target.exists():
        require(load(target)==d and set(root.iterdir())=={target},'Existing state, refusing new submission')
    else:
        require(not root.exists() or not any(root.iterdir()),'Unregistered state')
        store(target,canonical(d))
    if not cat.scalar('SELECT id FROM models WHERE id=?',(model,)):
        cat.upsert_model(Model(model,label,project_id=project,sample_id=sample))
    if not cat.scalar('SELECT id FROM model_revisions WHERE id=?',(rid,)):
        number=cat.scalar('SELECT coalesce(max(revision),0)+1 FROM model_revisions WHERE model_id=?',(model,))
        spec=dict(name=label,chemistry_engine='PhreeqcRM',transport_backend='PETSc',
                  database_id=db_id,rm_ht=p)
        cat.upsert_revision(ModelRevision(rid,f'r{number:04}',title=label,model_id=model,revision=number,
            spec=spec,content_hash=fingerprint(spec),note=fluids+' · 有限库存 · 含钛水相'))
    params=dict(mpi_ranks=m['ranks'],request=dict(title=title,mpi_ranks=m['ranks'],requested_cores=m['ranks'],
        component_groups=p['flow']['resources']['component_groups']),input=dict(path=str(target),sha256=hashfile(target)),
        dispatch=dict(kind='rm-ht',route='rm-ht',task=task,key=key,priority=priority))
    cat.upsert_run(Run(task,title,project_id=project,sample_id=sample,model_revision_id=rid,kind='production',
        status='QUEUED',purpose=d['kind'],solver=SOLVER,database_id=db_id,
        database_sha256=d['database_sha256'],grid='×'.join(map(str,m['shape_zyx'][::-1])),
        output_dir=str(root),identity_hash=key,manifest_path=str(target),params=params))
    for i,s in enumerate(d['schedule']):
        point=p.get('points',{}).get(s.get('point'),p)['table']
        cat.upsert_run_stage(task,i,dict(fluid=s['bath'],duration_s=s['end_s']-s['start_s'],
            pressure_Pa=point['P_Pa'],temperature_C=point['T_K']-273.15,
            inlet_flow_m3_s=s.get('inlet_flow_m3_s',p['initial']['boundary']['inlet_flow_m3_s'])))
    cat.audit('submit','run',task,dict(input=key))
    registered(cat,task)
    return task


def update(cat,task,root,d,row):
    from .gem_fields import register
    clock=row['accepted_s']
    with cat.transaction():
        cat.execute('UPDATE runs SET accepted_s=?,updated=? WHERE id=?',(clock,utc_now(),task))
        for i,s in enumerate(d['schedule']):
            elapsed=max(0,min(clock,s['end_s'])-s['start_s'])
            cat.execute('UPDATE run_stages SET accepted_s=? WHERE run_id=? AND seq=?',(elapsed,task,i))
            if clock==s['end_s']:
                cat.execute('UPDATE run_stages SET checkpoint=? WHERE run_id=? AND seq=?',(row['checkpoint'],task,i))
    if not clock or any(clock==s['end_s'] for s in d['schedule']):
        tag='A0' if not clock else row['bath']
        if (root/'endpoints'/tag/'manifest.json').exists():
            register(cat,root,tag)


def wake():
    result=subprocess.run(['systemd-run','--user','--collect','--service-type=exec','--unit='+SERVICE,
        '--working-directory='+str(RUNTIME_HOME),str(RUNTIME_HOME/'bin/frreact'),'native','rm-ht','service'],
        capture_output=True,text=True)
    if result.returncode and subprocess.run(['systemctl','--user','is-active','--quiet',SERVICE]).returncode:
        raise ValueError(result.stderr)


def control(cat,task,action,*,source='cli',first=False):
    from project_results.store import _path_lock
    require(action in ('pause','resume'),'未知队列操作')
    require(not first or action=='resume','Only a resumed run may move to the front')
    with _path_lock(ROOT/'control'),gem_queue._restore_on_error() as release,cat.transaction():
        # Acquire SQLite's writer slot before reading the registered request
        # or moving a pause marker. A concurrent commit can invalidate a
        # deferred read snapshot, which SQLite cannot upgrade by waiting.
        cat.execute('UPDATE runs SET status=status WHERE 0')
        registered(cat,task)
        row=cat.get_run(task)
        flag=ROOT/row['identity_hash']/'pause-after-commit'
        previous=row['status']
        if action=='pause':
            require(previous in ('RUNNING','QUEUED','PAUSED'),'只能暂停排队或运行中的工单')
            store(flag,encode(dict(at=utc_now())))
            cat.execute("UPDATE runs SET status='PAUSED',updated=? WHERE id=? AND status='QUEUED'",(utc_now(),task))
        else:
            require(previous in ('PAUSED','QUEUED','FAILED') and not gem_queue.global_pause().exists(),
                    '当前状态不能恢复或队列处于全局暂停')
            if first:
                parent=cat.run_params(task).get('dispatch',{}).get('after_success')
                require(not parent or cat.scalar('SELECT status FROM runs WHERE id=?',(parent,))=='COMPLETED',
                        'The requested predecessor must complete first')
            if flag.exists():
                release(flag,gem_queue._paused_file(flag))
            cat.execute("UPDATE runs SET status='QUEUED',error='',updated=? WHERE id=?",(utc_now(),task))
            if first:
                waiting=[r['id'] for r in rows(cat) if r['status']=='QUEUED' and r['id']!=task]
                _write_order(cat,[task,*waiting])
        cat.audit(action,'run',task,dict(source=source,pid=os.getpid(),previous=previous,first=first))
    if action=='resume':
        wake()
