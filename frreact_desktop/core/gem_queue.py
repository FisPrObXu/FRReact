"""Catalog-backed GEMS3K CT submissions. Qt and bin/frreact use this same queue."""
from copy import deepcopy
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
from geochemistry.v250 import gem_design as gd
from geochemistry.v250 import gem_conditions as conditions
from geochemistry.v250 import gem_numerics,gem_access
from geochemistry.v250.gem_system import require,fingerprint,verified
from geochemistry.v250.ct_verification_store import load,hashfile
from .brothers import ROOT,SAMPLES,DAY,YEAR,build,check_import,ensure_stage_point
from .geo_request import store,encode,RUNTIME_HOME
from .object_model import Run,ModelRevision,Model,utc_now

SOLVER = 'PETSc + MPI + GEMS3K'
SERVICE = 'frreact-ct-gems'
KINDS = ('short','history','low','high')


def period_label(seconds):
    return f'{seconds/3600:g} 小时' if seconds<DAY else f'{seconds/DAY:g} 天'


# A nonzero MPI exit can be local to one CT. Only positive evidence of a common
# resource or runtime problem should hold other independent submissions.
COMMON_FAULT='GEMS 共享运行环境故障'
RUNTIME_ERRORS=('no space left on device','disk quota exceeded','read-only file system',
                'cannot allocate memory','out of memory','error while loading shared libraries',
                'not enough slots available','modulenotfounderror:', 'undefined symbol:',
                'unable to launch the specified application','mpi_init failed')


def failed_message(exc):
    import errno
    shared=isinstance(exc,MemoryError) or (
        isinstance(exc,OSError) and (exc.errno in (errno.ENOSPC,errno.EDQUOT,errno.EROFS,errno.ENOMEM)
                                    or exc.filename=='mpiexec'))
    detail=str(exc) or type(exc).__name__
    if shared or any(s in detail.lower() for s in RUNTIME_ERRORS):
        return COMMON_FAULT+'。修复后恢复原工单。\n'+detail
    return detail


def held_by(jobs):
    return next((j['id'] for j in jobs if j['status']=='FAILED' and
                 (j['error'] or '').startswith(COMMON_FAULT)),None)


def registered(cat,run_id):
    """Open the frozen request without regenerating a native package."""
    run=cat.get_run(run_id)
    require(run and run['solver']==SOLVER,'不是 GEMS3K CT 工单')
    root=Path(run['output_dir'])
    key=run['identity_hash']
    path=root/(key+'.json')
    data=load(path)
    require(root.name==key==fingerprint(data) and run_id=='run_'+key[:16]
            and Path(run['manifest_path'])==path
            and hashfile(path)==cat.run_params(run_id)['input']['sha256']
            and data['revision']==run['model_revision_id'] and data['kind']==run['purpose']
            and data['sample_id']==run['sample_id'] and data['project_id']==run['project_id'],
            '工单摘要、来源或修订不一致')
    spec=json.loads(cat.scalar('SELECT spec_json FROM model_revisions WHERE id=?',(data['revision'],)))
    require(fingerprint(spec)==data['model_sha256'],'原模型修订已变化')
    require(not gd.aqueous_initialization(data['plan']) or data['kind']=='history',
            '水相初始化仅适用于地史计算')
    gem_access.policy(data['plan'])
    if 'mineral_kinetics' in data['plan']:
        from geochemistry.v250 import gem_rates
        gem_rates.policy(data['plan'])
    gem_numerics.coupling_clock(data['plan'],data['kind'],data['schedule'])
    gem_numerics.trace_transport(data['plan'])
    return data


def revision(cat,sample):
    spec = build(sample)
    base = cat.query('SELECT * FROM runs WHERE id=?',(SAMPLES[sample][1],))[0]
    label = spec['name']
    model = 'mdl_gem_'+base['sample_id']
    digest = fingerprint(spec)
    rid = 'rev_'+digest[:16]
    with cat.transaction():
        if not cat.scalar('SELECT id FROM models WHERE id=?',(model,)):
            cat.upsert_model(Model(model,label,project_id=base['project_id'],sample_id=base['sample_id']))
        if not cat.scalar('SELECT id FROM model_revisions WHERE id=?',(rid,)):
            number = cat.scalar('SELECT coalesce(max(revision),0)+1 FROM model_revisions WHERE model_id=?',(model,))
            cat.upsert_revision(ModelRevision(rid,f'r{number:04}',title=label,model_id=model,revision=number,
                spec=spec,content_hash=digest,note='P · SUPCRTBL · G / W / N',meta=dict(source_run=base['id'])))
    return rid


def source_spec(plan):
    model = plan['model']
    sid = model.get('source_id') or 'gems:supcrtbl'
    out = dict(id=sid, branch=model.get('source_branch'),
               fingerprint=model.get('source_fingerprint'),
               capabilities=deepcopy(model.get('source_capabilities')))
    if model.get('source_name') is not None:
        out['name'] = model.get('source_name')
    return out


def compile_window(plan):
    from .gem_source_registry import tp_window,supcrtbl_capabilities,SUPCRTBL_DATABASE
    caps = plan['model'].get('source_capabilities')
    if caps is None:
        if plan['table'].get('database') == SUPCRTBL_DATABASE:
            caps = supcrtbl_capabilities(plan['table'])
        else:
            raise ValueError('数据源未登记 CT 编译温压窗口')
    window = tp_window(caps)
    if window is None:
        raise ValueError('数据源未登记 CT 编译温压窗口')
    return window


def fixed_stages(spec, kind):
    """Resolve the same four-day prescription for the editor and submission."""
    require(kind in ('short','low','high'), '请选择四日方案')
    plan = spec['gem_ct']
    model = plan['model']
    q = plan['initial']['boundary']['inlet_flow_m3_s']
    if kind in ('low','high'):
        require(model['sample']=='55R','流量补充仅限 55R')
        q = 2.8e-16 if kind=='low' else 4.359540915866958e-11
    feeds = ('G','W')
    if gd.generic_model(model):
        feeds = (gd.first_feed_key(model, plan['waters']),
                 gd.initial_water_key(model, plan['waters']))
        require(feeds[0]!=feeds[1], '四日换液需要两个已绑定进液配方')
    rows = []
    for k in feeds:
        matches = [s for s in spec['stages'] if s.get('fluid') == k]
        require(len(matches) <= 1, f'四日换液 {k} 对应多个阶段，请在模型中保留唯一温压')
        point = matches[0] if matches else {}
        rows.append(dict(fluid=k, duration_s=2*DAY, transport_steps=plan['steps'],
                         temperature_C=point.get('temperature_C',spec['temperature_C']),
                         pressure_Pa=point.get('pressure_Pa',spec['pressure_Pa']),
                         inlet_flow_m3_s=q))
    return rows


def prepare(cat,rid,kind,*,stages=None,period_s=None,mineral_access=None,mineral_kinetics=None):
    require(kind in KINDS,'Unknown CT schedule')
    row = cat.query('SELECT v.spec_json,m.sample_id,m.project_id FROM model_revisions v JOIN models m ON '
                    'm.id=v.model_id WHERE v.id=?',(rid,))[0]
    spec = json.loads(row['spec_json'])
    plan = validate(spec)
    model = plan["model"]
    source = cat.scalar("SELECT sample_id FROM runs WHERE id=?",(model["source_run"],))
    if model['sample'] in SAMPLES:
        require(model["source_run"]==SAMPLES[model["sample"]][1] and row["sample_id"] in
                (source,spec["ct_source"]["sample_id"]),"样品与 CT 不符")
    else:
        require(bool(source) and model["source_run"]==spec['source_run']
                and row["sample_id"] in (source,spec["ct_source"]["sample_id"]),"样品与 CT 不符")
    # Pre-registered models refer to the immutable projection, not a desktop import.
    original=load(Path(plan['inputs']['geometry']['path']))['model']['ct_source']
    if spec['ct_source']!=original:
        require(row['sample_id']==spec['ct_source']['sample_id'],'当前模型与 CT 样品不符')
        check_import(cat,spec,row['project_id'])
    schedule = []
    start = 0
    require(stages is None or kind=='history','四日换液使用固定阶段')
    generic = gd.generic_model(model)
    if kind != 'history':
        stages = fixed_stages(spec,kind)
        if kind in ('low','high'):
            q = stages[0]['inlet_flow_m3_s']
            plan['initial']['boundary'].update(inlet_flow_m3_s=q,darcy_m_s=q/model['area_m2'])
    elif stages is None:
        stages = spec['stages']
    default_flow = plan['initial']['boundary']['inlet_flow_m3_s']
    if plan['table'].get('balance_basis'):
        stages = conditions.stage_inputs(dict(spec,gem_ct=plan),stages)[1:]
    seen = set()
    for index,stage in enumerate(stages,1):
        bath = stage.get('fluid')
        where = f"{model['sample']} · 阶段 {index} · {bath}："
        require(bath in plan['waters'],where+'请返回计算体系绑定进液')
        require(bath not in seen,where+'该进液已有同名归档端点，请合并或选择不同配方')
        seen.add(bath)
        duration = stage.get('duration_s')
        require(isinstance(duration,(int,float)) and math.isfinite(duration) and duration>=DAY
                and math.isfinite(start+duration) and start+duration>start,where+'历时至少为一天')
        t=stage.get('temperature_C',spec['temperature_C'])
        p=stage.get('pressure_Pa',spec['pressure_Pa'])
        t0,t1,p0,p1 = compile_window(plan)
        legacy = (t0,t1,p0,p1)==(250.,300.,17e6,20e6)
        require(isinstance(t,(float,int)) and not isinstance(t,bool)
                and isinstance(p,(float,int)) and not isinstance(p,bool)
                and t0<=t<=t1 and p0<=p<=p1,
                where+(('SUPCRTBL 单液相需 250–300 °C，绝压 17–20 MPa') if legacy
                       else f'数据源编译温压需 {t0:g}–{t1:g} °C，绝压 {p0/1e6:g}–{p1/1e6:g} MPa'))
        require(stage.get('transport_steps',plan['steps'])==plan['steps'],where+'输运步数与体系不符')
        q = stage.get('inlet_flow_m3_s',default_flow)
        require(isinstance(q,(float,int)) and math.isfinite(q) and q>0 and math.isfinite(q*duration),
                where+'入口体积流量必须为正且有限')
        if isinstance(duration,float) and duration.is_integer():
            duration = int(duration)
        scheduled = dict(bath=bath,start_s=start,end_s=start+duration)
        if t!=spec['temperature_C'] or p!=spec['pressure_Pa']:
            key=conditions.point_key(plan,float(t),float(p))
            scheduled.update(point=key,temperature_C=float(t),pressure_Pa=float(p))
        if q!=default_flow:
            scheduled['inlet_flow_m3_s']=q
        schedule.append(scheduled)
        start += duration
    require('coupling_clock' not in plan,'耦合步由实验方案指定，请勿写入基础模型')
    if period_s is not None:
        plan['coupling_clock']=gem_numerics.fixed_clock(plan,period_s)
        gem_numerics.coupling_clock(plan,kind,schedule)
    expected_first = (gd.first_feed_key(model, plan['waters'])
                      if generic else 'G')
    require(schedule and schedule[0]['bath']==expected_first,
            f'首段应为 {expected_first}')
    required = {s['point'] for s in schedule if 'point' in s}
    if required:
        plan['points'] = {k:v for k,v in plan.get('points',{}).items() if k in required}
    else:
        plan.pop('points', None)
    verified_points = set()
    for index,s in enumerate(schedule,1):
        key=s.get('point')
        if not key or key in verified_points:
            continue
        try:
            if generic:
                from .gem_ct_generic import ensure_stage_point as ensure_generic_point
                ensure_generic_point(plan,key,s['temperature_C'],s['pressure_Pa'])
            else:
                ensure_stage_point(plan,key,s['temperature_C'],s['pressure_Pa'],ROOT/'systems')
            verified_points.add(key)
        except (ValueError,RuntimeError,OSError,KeyError) as exc:
            raise ValueError(f"{model['sample']} · 阶段 {index} · {s['bath']} 温压体系生成失败 {exc}") from exc
    # Include the linear solver profile in both request and calculation hashes.
    require(plan.keys().isdisjoint({'darcy_gamg', 'static_bath_gamg', 'static_bath_diagonal',
                                    'transient_storage_gamg', 'reference_gamg', 'local_basis', 'trace_transport'}),
            'Solver profiles are assigned during queue preparation')
    profile = gem_numerics.darcy_profile(plan)
    if profile is not None:
        plan['darcy_gamg'] = profile
        plan['static_bath_gamg'] = profile.copy()
        plan['static_bath_diagonal'] = gem_numerics.STATIC_BATH_DIAGONAL
        plan['transient_storage_gamg'] = profile.copy()
        plan['reference_gamg'] = profile.copy()
        plan['local_basis'] = gem_numerics.LOCAL_BASIS
        plan['trace_transport'] = gem_numerics.TRACE_TRANSPORT
    require(plan.keys().isdisjoint({'initialization','mineral_access','mineral_kinetics'}),
            '初始化和矿物接触方案由计算工单指定，请勿写入基础模型')
    if kind == 'history':
        plan['initialization'] = gd.AQUEOUS_INITIALIZATION
    if mineral_access is not None:
        plan['mineral_access'] = deepcopy(mineral_access)
        gem_access.policy(plan)
    if mineral_kinetics is not None:
        from geochemistry.v250 import gem_rates
        plan['mineral_kinetics'] = deepcopy(mineral_kinetics)
        gem_rates.policy(plan)
    return dict(schema='frreact.native-gem-request/1',kind=kind,plan=plan,schedule=schedule,
                revision=rid,sample_id=row['sample_id'],project_id=row['project_id'],model_sha256=fingerprint(spec))


def validate(spec):
    from .brothers import validate_binding
    require(spec.get('gem_ct') and spec['chemistry_engine']=='GEMS3K' and spec['transport_backend']=='PETSc'
            and not any(spec.get(k) for k in ('a0','checkpoint','parent_checkpoint','database_id','native_state')),
            '请先生成独立 GEMS3K CT 体系')
    from . import modeling_decisions as md
    checked = md.check_modeling_issues(spec)
    if not checked.get("ok") or not checked.get("dispatchable"):
        first = [x.get("message") for x in checked.get("errors") or []]
        raise ValueError("建模决策校验未通过，已阻止生成/提交: " + "；".join(first[:4]))
    plan = gd.verify(deepcopy(spec['gem_ct']))
    model = plan['model']
    # Re-check the bound template and registered source identity at queue time.
    from .gem_preflight import verify_ct_source
    verify_ct_source(plan)
    generic = gd.generic_model(model)
    decisions = spec.get('modeling_decisions') or {}
    ds = decisions.get('data_source') if isinstance(decisions, dict) else None
    if isinstance(ds, dict) and ds.get('id'):
        sid = model.get('source_id') or 'gems:supcrtbl'
        branch_mismatch = (ds.get('branch') != model.get('source_branch')
                           if (generic or model.get('source_branch') is not None)
                           else False)
        if ds.get('id') != sid or branch_mismatch:
            raise ValueError('建模决策来源与原生体系来源不一致')
        if generic:
            if ds.get('fingerprint') != model.get('source_fingerprint'):
                raise ValueError('建模决策来源指纹与原生体系不一致')
            if ds.get('capabilities') != model.get('source_capabilities'):
                raise ValueError('建模决策来源能力与原生体系不一致')
        elif (model.get('source_fingerprint')
              and ds.get('fingerprint') not in (None, model['source_fingerprint'])):
            raise ValueError('建模决策来源指纹与原生体系不一致')
    verified(spec['gem_system'])
    require(model['system']==spec['gem_system']['sha256'] and not spec['gas']['enabled']
            and plan['table']['T_K']==spec['temperature_C']+273.15 and plan['table']['P_Pa']==spec['pressure_Pa']
            and model['roi']==spec['ct_source']['roi_id'] and spec['boundary']==plan['initial']['boundary']
            and plan['initial_mol']=={m['name']:m['inventory_mol'] for m in spec['minerals']}
            and all(spec['solutions'][k]['composition']==w['inventory'] for k,w in plan['waters'].items()),
            '模型已更改，请重新生成原生输入')
    validate_binding(spec)
    return plan


def calculation_key(doc):
    """Compare prepared calculations without rebinding an archived run to a new project."""
    plan=deepcopy(doc['plan'])
    for item in (plan,*plan.get('points',{}).values()):
        packages=list(item['systems'].values())
        if 'template' in item:
            packages.append(item['template'])
        for package in packages:
            binding=package['binding']
            require(binding['sha256'] and binding['sha256']==package['identity']['system_sha256'],
                    '原生体系摘要不一致')
            # The containing directory reflects the editor revision. The complete
            # signed listing, files, solver identity and controls remain in the key.
            binding['entry']=Path(binding['entry']).name
    return fingerprint(dict(schema=doc['schema'],kind=doc['kind'],plan=plan,schedule=doc['schedule']))


def existing_run(cat,doc):
    key=fingerprint(doc)
    exact=cat.scalar('SELECT id FROM runs WHERE solver=? AND identity_hash=?',(SOLVER,key))
    if exact:
        require(registered(cat,exact)==doc,'已登记工单与预览不符')
        return exact
    rows=cat.query("SELECT r.id FROM runs r JOIN model_revisions v ON r.model_revision_id=v.id "
                   "WHERE r.solver=? AND r.purpose=? AND json_extract(v.spec_json,'$.gem_ct.model.sample')=? "
                   "ORDER BY r.created,r.id",(SOLVER,doc['kind'],doc['plan']['model']['sample']))
    if rows:
        signature=calculation_key(doc)
        for row in rows:
            original=registered(cat,row['id'])
            if calculation_key(original)==signature:
                return row['id']
    return ''


def submit(cat,rid,kind,*,queued=True,stages=None,expected=None,period_s=None,mineral_access=None,mineral_kinetics=None):
    options = {} if period_s is None else {'period_s': period_s}
    if mineral_access is not None:
        options['mineral_access'] = mineral_access
    if mineral_kinetics is not None:
        options['mineral_kinetics'] = mineral_kinetics
    request = prepare(cat,rid,kind,stages=stages,**options)
    require(expected is None or request==expected,'模型或实验已更改，请重新生成工单')
    key = fingerprint(request)
    run_id = 'run_'+key[:16]
    root = ROOT/key
    path = root/(key+'.json')
    model = request['plan']['model']
    sample_index = (list(SAMPLES).index(model['sample']) if model['sample'] in SAMPLES
                    else len(SAMPLES))
    ordinal = KINDS.index(kind)*10+sample_index
    with cat.transaction():
        if cat.scalar('SELECT id FROM runs WHERE id=?',(run_id,)):
            require(load(path)==request,'工单已存在但输入发生变化')
            return run_id
        existing=existing_run(cat,request)
        if existing:
            return existing
        if path.exists():
            require(load(path)==request,'输入摘要不符')
        else:
            store(path,encode(request))
        duration = '模型阶段'
        if kind=='history' and request['schedule']:
            end = request['schedule'][-1]['end_s']
            duration = f'{end/YEAR:g} yr' if end % YEAR == 0 else f'{end/DAY:g} d'
        title = model['specimen']+' · GEMS3K · '+dict(short='4 d',history=duration,low='Low',high='High')[kind]
        if mineral_access is not None:
            title += f" · τ={request['plan']['mineral_access']['tau_s']/YEAR:g} yr"
        from geochemistry.v250.gem_amr import VERSION as AMR
        if kind=='history' and (mineral_kinetics or {}).get('integrator')==AMR:
            title += ' · 持续供水情景 · 有限库存受限平衡 AMR v'+AMR.rsplit('/',1)[-1]
        elif kind=='history' and 'film_response' in (mineral_kinetics or {}):
            title += ' · 持续供水情景 · NCP-BDF v1'
        elif mineral_kinetics is not None:
            title += " · TST v1"
        if period_s is not None:
            title += f' · 固定 {period_label(period_s)}'
        shape = model.get('shape_zyx')
        require(isinstance(shape,list) and len(shape)==3,'模型网格形状缺失')
        grid = f'{shape[2]}×{shape[1]}×{shape[0]}'
        ranks = model.get('ranks')
        require(type(ranks) is int and ranks > 0,'模型 MPI 进程数缺失')
        resources = (request['plan'].get('flow') or {}).get('resources') or {}
        groups = resources.get('component_groups') or len(model.get('components') or [])
        source_id = model.get('source_id') or 'gems:supcrtbl'
        database_id = 'SUPCRTBL' if source_id=='gems:supcrtbl' else source_id
        source = source_spec(request['plan'])
        cat.upsert_run(Run(run_id,title,project_id=request['project_id'],sample_id=request['sample_id'],
            model_revision_id=rid,kind='production',status='QUEUED' if queued else 'DRAFT',purpose=kind,
            solver=SOLVER,database_id=database_id,database_sha256=request['plan']['table']['sha256'],
            grid=grid,output_dir=str(root),identity_hash=key,manifest_path=str(path),
            params=dict(mpi_ranks=ranks,request=dict(title=title,mpi_ranks=ranks,requested_cores=ranks,
                        component_groups=groups),source=source,
                        input=dict(path=str(path),sha256=hashfile(path)),
                        dispatch=dict(kind='gem-ct',route='gem-ct',task=run_id,key=key,priority=ordinal))))
        for i,s in enumerate(request['schedule']):
            cat.upsert_run_stage(run_id,i,dict(fluid=s['bath'],duration_s=s['end_s']-s['start_s'],
                                pressure_Pa=s.get('pressure_Pa',request['plan']['table']['P_Pa']),
                                inlet_flow_m3_s=s.get('inlet_flow_m3_s',request['plan']['initial']['boundary']['inlet_flow_m3_s']),
                                temperature_C=s.get('temperature_C',request['plan']['table']['T_K']-273.15)))
        cat.audit('submit' if queued else 'draft','run',run_id,dict(input=key))
    return run_id


def wake():
    args = ['systemd-run','--user','--collect','--service-type=exec','--unit='+SERVICE,
            '--working-directory='+str(RUNTIME_HOME),str(RUNTIME_HOME/'bin/frreact'),'native','gem-service']
    result = subprocess.run(args,capture_output=True,text=True)
    if result.returncode and subprocess.run(['systemctl','--user','is-active','--quiet',SERVICE]).returncode:
        raise ValueError(result.stderr)


def global_pause():
    return ROOT.parents[1]/'run/verification-geohistory/pause-after-commit'


def _paused_file(path):
    require(path.is_file() and not path.is_symlink(),'暂停标记丢失或被替换 '+str(path))
    return path.read_bytes()


@contextmanager
def _restore_on_error():
    """Keep concurrent new pause requests, even when a catalog write fails."""
    removed={}
    def release(path,expected):
        require(_paused_file(path)==expected,'暂停标记已变化，请重新核验')
        removed[path]=expected
        path.unlink()
    try:
        yield release
    except BaseException:
        for path,value in reversed(list(removed.items())):
            try:
                with path.open('xb') as out:
                    out.write(value)
            except FileExistsError:
                pass
        raise


def control(cat,run_id,action,*,source='cli'):
    from project_results.store import _path_lock
    require(action in ('pause','resume'),'未知队列操作')
    with _path_lock(ROOT/'control'),_restore_on_error() as release,cat.transaction():
        row=cat.query('SELECT * FROM runs WHERE solver=? AND id=?',(SOLVER,run_id))[0]
        flag=ROOT/row['identity_hash']/'pause-after-commit'
        previous=row['status']
        if action=='pause':
            store(flag,encode(dict(at=utc_now())))
            cat.execute("UPDATE runs SET status='PAUSED',updated=? WHERE id=? AND status='QUEUED'",
                        (utc_now(),run_id))
        else:
            require(previous in ('DRAFT','PAUSED','FAILED','QUEUED'),'工单已完成或正在运行')
            hold=held_by(cat.query("SELECT id,status,error FROM runs WHERE solver=? AND status='FAILED'",(SOLVER,)))
            require(not hold or hold==run_id,'先修复共享运行环境并恢复原工单 '+str(hold))
            require(not global_pause().exists(),'全局暂停中，禁止单独恢复。交接请先核验 gem-check-handoff')
            if flag.exists():
                release(flag,_paused_file(flag))
            changed=cat.execute("UPDATE runs SET status='QUEUED',error='',updated=? WHERE id=? AND status=?",
                                (utc_now(),run_id,previous))
            require(changed.rowcount==1,'工单状态已变化')
        cat.audit(action,'run',run_id,dict(source=source,pid=os.getpid(),previous=previous,
                  current=cat.scalar('SELECT status FROM runs WHERE id=?',(run_id,)),paused=flag.exists()))
    if action=='resume':
        wake()


def handoff(cat,ids):
    """Bind an explicit handoff to the original queue order and all pause receipts."""
    global_flag=global_pause()
    files={global_flag:_paused_file(global_flag)}
    purpose=json.loads(files[global_flag]).get('purpose','')
    require(purpose.startswith('user-handoff-'),'当前暂停不属于用户交接')
    jobs=cat.query("SELECT id,status,error,identity_hash,accepted_s FROM runs WHERE solver=? "
                   "ORDER BY json_extract(params_json,'$.dispatch.priority'),created",(SOLVER,))
    require(ids and len(set(ids))==len(ids) and [j['id'] for j in jobs if j['id'] in ids]==list(ids),
            '工单缺失、重复或顺序与原优先级不符')
    require(not held_by(jobs) and not any(j['status'] in ('RUNNING','QUEUED') for j in jobs),
            '队列另有任务或共享故障')
    receipt=[]
    for job in jobs:
        rid=job['id']
        if rid not in ids:
            continue
        require(job['status']=='PAUSED','工单未暂停 '+rid)
        registered(cat,rid)
        directory=ROOT/job['identity_hash']
        flag=directory/'pause-after-commit'
        files[flag]=_paused_file(flag)
        head=directory/'checkpoints/HEAD.json'
        receipt.append([rid,job['identity_hash'],job['accepted_s'],hashfile(head) if head.exists() else None])
    token=fingerprint([receipt,[v.hex() for v in files.values()]])
    return purpose,token,files


def resume_handoff(cat,ids,expected):
    from project_results.store import _path_lock
    from transport_runtime.slot import SLOT
    from geochemistry.v250.gem_production import check_step_space
    require(handoff(cat,ids)[1]==expected,'交接摘要变化，保留全部暂停标记')
    with _path_lock(ROOT/'queue'),_path_lock(ROOT/'retry'),_path_lock(global_pause().parent/'supervisor'), \
            _path_lock(SLOT),_path_lock(ROOT/'control'),_restore_on_error() as release,cat.transaction():
        purpose,token,files=handoff(cat,ids)
        require(token==expected,'交接摘要变化，保留全部暂停标记')
        for rid in ids:
            check_step_space(ROOT/cat.get_run(rid)['identity_hash'])
            change=cat.execute("UPDATE runs SET status='QUEUED',error='',updated=? WHERE id=? AND status='PAUSED'",
                               (utc_now(),rid))
            require(change.rowcount==1,'工单已变化 '+rid)
            cat.audit('resume','run',rid,dict(source='cli-handoff',pid=os.getpid(),purpose=purpose,
                      receipt=token,previous='PAUSED',current='QUEUED'))
        # Queue consumers are excluded until the transaction commits.
        for path,value in reversed(list(files.items())):
            release(path,value)
    wake()
