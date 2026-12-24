"""Project-owned reaction records and worker calls for archived RC3 models."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from threading import Lock
import uuid

from project_results import ProjectResultStore
from solver_build_identity import digest
from geochemistry.rc3.runtime import candidate_runtime

ROOT=Path(__file__).resolve().parent.parent
RUNTIME=ROOT.parent/'var/runtime'
ANALYSIS=RUNTIME/'analysis/venv/bin/python'
CHEM_ENV=RUNTIME/'chemistry/venv/lib'
POOL=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rc3')
LOCK=Lock()
PENDING={}


def worker(action,pid,source,bundle=None,run=None,resume_from=None):
    from geochemistry.rc3.source import read_verified_source,grid_ledger
    import numpy as np
    st=ProjectResultStore(software_version='1.9.2-RC3')
    s=read_verified_source(st.project_dir(pid),st.run_dir(pid,source))
    if action=='source':
        return dict(domains=s['records'],shape=list(s['active'].shape),source_run_id=s['source_run_id'],
                    inflow_faces=[a+'_'+side for a,q,i in zip('xyz',s['faces'],(2,1,0),strict=True)
                                  for side,ix,sign in [('low',0,1),('high',-1,-1)] if (sign*np.take(q,ix,axis=i)>0).any()])
    if action=='run':
        from geochemistry.rc3.verify_reaction import verify
        return verify(pid,source,run,int(bundle['scenario'].get('steps',48)) if bundle else 48,bundle=bundle,resume_from=resume_from)
    from geochemistry.rc3.verify_reaction import prepare_case
    with prepare_case(bundle,s,bundle['scenario']['duration_s']) as (compiled,_,transport,binding,_catalog):
        g=compiled.grid
        z=g.fine_to_chem.shape[0]//2
        ledger=grid_ledger(s,g,fine_water_m3=compiled.fine_water_m3,
                           diffusivity_m2_s=bundle['scenario'].get('effective_diffusion_m2_s',0.))
        inflow=[]
        for face in sorted(set(g.boundary_face[g.boundary_outward_q_m3_s<0])):
            mask=(g.boundary_face==face)&(g.boundary_outward_q_m3_s<0)
            inflow.append(dict(face=face,voxels_zyx=g.boundary_fine_zyx[mask].tolist(),
                               inflow_m3_s=float(-g.boundary_outward_q_m3_s[mask].sum()),
                               schedule=bundle['boundary_schedule'][face]))
        return dict(grid=ledger,inventory=compiled.inventory_ledger,
                    transport_components=binding['transport_components'],recipes=binding['recipes'],maximum_stable_step_s=transport.stable_dt,
                    slice_zyx_index=z,fine_domain_slice=s['domain'][z].tolist(),chemistry_cell_slice=g.fine_to_chem[z].tolist(),
                    maps=dict(domains=s['domain'].tolist(),chemistry_cells=g.fine_to_chem.tolist(),
                              minerals=compiled.fine_reaction_group_id.tolist(),porewater=compiled.fine_recipe_id.tolist()),
                    reaction_groups=compiled.reaction_groups,recipe_names=compiled.recipe_names,
                    hydraulic_domains=s['records'],inflow=inflow)


def invoke(action,pid,source,bundle=None,run=None,resume_from=None):
    paths=sorted(CHEM_ENV.glob('python*/site-packages'))
    if not ANALYSIS.is_file() or not paths:raise RuntimeError('RC3 needs the local analysis and chemistry runtimes')
    if resume_from is None:
        candidate=candidate_runtime(ROOT)
    else:
        store=ProjectResultStore()
        parent=store.read_manifest(pid,resume_from)
        expected=parent.get('parameters',{}).get('engine_extension_sha256')
        candidate=candidate_runtime(ROOT,expected) if expected is not None else None
    extra_paths=[str(paths[0])]
    if candidate is not None:extra_paths.insert(0,str(candidate))
    command=[str(ANALYSIS),'-Bu','-c',
        'import sys,json;sys.path.extend(["gui",*json.loads(sys.argv[1])]);'
        'from reaction_records import worker; a=json.load(sys.stdin); result=worker(**a);print("RC3_RESULT:"+json.dumps(result,allow_nan=False));'
        'raise SystemExit(result if type(result) is int else 0)',json.dumps(extra_paths)]
    payload=json.dumps(dict(action=action,pid=pid,source=source,bundle=bundle,run=run,resume_from=resume_from),allow_nan=False)
    try:
        res=subprocess.run(command,input=payload,capture_output=True,text=True,cwd=ROOT,timeout=1800 if action=='run' else 90)
    except subprocess.TimeoutExpired as e:
        def captured(x):return x.decode(errors='replace') if isinstance(x,bytes) else (x or '')
        res=subprocess.CompletedProcess(command,124,captured(e.stdout),captured(e.stderr)+'\nRC3 worker exceeded its time limit')
    if action=='run':
        st=ProjectResultStore()
        d=st.run_dir(pid,run,must_exist=False)
        receipt=d/'run_manifest.json'
        if receipt.is_file():
            p=d/'logs'/'rc3_worker.log'
            with p.open('x') as f:f.write(res.stdout+'\n'+res.stderr)
            m=st.read_manifest(pid,run)
            a=m.get('artifacts',[])+[dict(path='logs/rc3_worker.log',sha256=digest(p),size_bytes=p.stat().st_size,kind='execution_log')]
            update={}
            if res.returncode and m['status']=='RUNNING':
                update=dict(status='FAILED',error=(res.stderr or res.stdout)[-2500:])
            st.update_run(pid,run,artifacts=a,warning_review='REQUIRED' if 'not in model' in res.stderr+res.stdout else 'NO_PHASE_MODEL_WARNING_OBSERVED',**update)
    if res.returncode!=0:raise ValueError((res.stderr or res.stdout).strip()[-3500:] or 'RC3 calculation failed')
    return json.loads(next(x[len('RC3_RESULT:'):] for x in reversed(res.stdout.splitlines()) if x.startswith('RC3_RESULT:')))


def read(path,qs):
    st=ProjectResultStore()
    val=lambda k:qs.get(k,[''])[0]
    pid=val('project')
    if path=='projects':
        return dict(projects=sorted(p.name for p in st.root.iterdir() if p.is_dir() and (p/'input/import_receipt.json').is_file()))
    project=st.project_dir(pid)
    if path=='sources':
        items=[]
        for p in (project/'results').glob('*/diagnostics/transport_validation.json'):
            try:
                r=json.loads(p.read_text()); c=r['checks']
                if all(c.get(k) is True for k in ('correction','constant','tracer_conservation','time_refinement','analytic_diffusion')):
                    items.append(p.parent.parent.name)
            except (OSError,ValueError,KeyError):continue
        return dict(sources=sorted(items))
    if path=='source':
        st.run_dir(pid,val('source'))
        return invoke('source',pid,val('source'))
    if path=='catalog':
        from geochemistry.rc3.fluids import database,master_species
        from geochemistry.rc3.phases import catalog
        db=val('db');return dict(analytical_total_names=sorted(master_species(database(db)[0])),phases=sorted(catalog(db)))
    if path=='scenario':
        from geochemistry.rc3.scenario_store import load
        head=project/'settings/geochemistry/scenario.json'
        return {'bundle':load(project) if head.is_file() else None}
    if path=='runs':
        items=[]
        for f in (project/'results').glob('*/run_manifest.json'):
            try:
                m=json.loads(f.read_text())
                if m.get('software_version')!='1.9.2-RC3' or m.get('run_type')!='reactive_transport':continue
                items.append(dict(run_id=f.parent.name,status=m['status'],created=m.get('creation_time','')))
            except (ValueError,OSError,KeyError):continue
        return dict(runs=sorted(items,key=lambda x:x['created'],reverse=True)[:100])
    if path=='result':
        run=val('run');out=st.run_dir(pid,run,must_exist=False)
        with LOCK: job=PENDING.get((pid,run))
        manifest=out/'run_manifest.json'
        if not manifest.is_file():
            if job is None:raise ValueError('unknown RC3 run')
            return dict(status='FAILED' if job.done() else 'QUEUED',error=str(job.exception()) if job.done() else None)
        m=st.read_manifest(pid,run)
        if m.get('software_version')!='1.9.2-RC3':raise ValueError('not an RC3 result')
        f=out/'summary.json'
        return dict(status=m['status'],error=m.get('error'),summary=json.loads(f.read_text()) if f.is_file() else None,
                    artifacts=[a['path'] for a in m.get('artifacts',[])],
                    can_resume=m['status'] in ('COMPLETED','FAILED') and (out/'scenario/checkpoint/manifest.json').is_file())
    raise ValueError('unknown RC3 route')


def write(path,body):
    from geochemistry.rc3.scenario_store import save,load,_check
    st=ProjectResultStore(); pid=body['project_id']; project=st.project_dir(pid)
    bundle=body.get('bundle')
    if path in ('preview','save'):
        _check(bundle); source=bundle['scenario']['transport_run_id']; st.run_dir(pid,source)
        preview=invoke('preview',pid,source,bundle)
        if path=='save':
            # Only the engine receipt is authoritative for this measured value.
            recipes=[r|{'charge_balance_residual_mol':preview['recipes'][r['recipe_id']]['charge_balance_residual_mol']}
                     for r in bundle['fluid_recipes']]
            save(project,bundle|{'fluid_recipes':recipes})
        return preview
    if path in ('submit','resume'):
        parent=None
        if path=='resume':
            parent=body['run_id']
            from geochemistry.rc3.checkpoint import project_resume_inputs
            _,snap,_=project_resume_inputs(st,pid,parent)
        else:snap=load(project)
        _check(snap)
        if path=='submit' and body.get('classification','TEST_ONLY')!=snap['scenario']['classification']:
            raise ValueError('submission classification differs from the saved scenario')
        if not 1<=int(snap['scenario'].get('steps',48))<=1024:raise ValueError('steps must be 1–1024')
        run='rc3_ui_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
        with LOCK:
            if sum(not task.done() for task in PENDING.values())>=4:raise ValueError('RC3 queue full')
            PENDING[pid,run]=POOL.submit(invoke,'run',pid,snap['scenario']['transport_run_id'],snap,run,parent)
        return dict(run_id=run,status='QUEUED')
    raise ValueError('unknown RC3 route')


def artifact(query):
    get=lambda k:query.get(k,[''])[0]
    st=ProjectResultStore(); pid=get('project'); run=get('run'); name=get('name')
    p=st.run_dir(pid,run); m=st.read_manifest(pid,run)
    if m.get('software_version')!='1.9.2-RC3':raise ValueError('not an RC3 result')
    if name in {'mineral_reaction_history.csv','breakthrough_curves.csv'}:
        rel='scenario/'+name
        mime='text/csv; charset=utf-8'
    else:
        formats={'outlet_concentrations.png':'image/png','outlet_concentrations.pdf':'application/pdf',
                 'outlet_concentrations.svg':'image/svg+xml'}
        if name not in formats:raise ValueError('unknown export')
        rel='scenario/figures/outlet_concentrations/'+name
        mime=formats[name]
    expected=next((a['sha256'] for a in m.get('artifacts',[]) if a['path']==rel),None)
    f=(p/rel).resolve()
    if expected is None or p not in f.parents or not f.is_file() or digest(f)!=expected:raise ValueError('missing or changed output')
    return f.read_bytes(),name,mime
