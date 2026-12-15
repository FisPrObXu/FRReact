"""Register finite-window comparisons with their verified native fields."""
from pathlib import Path
from frreact_core.completion_status import STUDY, snapshot
from .stage_fields import register_stage, stage_source, history_source
from .accepted_fields import register_accepted_fields, verified_package, digest
from .object_model import COMPARISON_PROJECT, Experiment, Scenario, Run, stable_id, utc_now
import json


def register_windows(catalog,sample,revision,sample_id,state=None):
    state=state or snapshot()
    if not state:
        return []
    jobs=[j for j in state['jobs'] if j['sample']==sample and j['kind']=='benchmark']
    if not jobs:
        return []
    definition=json.loads((STUDY/'study.json').read_bytes())
    a0=definition['a0']
    experiment=stable_id('exp',COMPARISON_PROJECT,revision,'paired-windows')
    catalog.upsert_experiment(Experiment(id=experiment,project_id=COMPARISON_PROJECT,name='paired-windows',
        title='同起态双后端换液基准',campaign_path=str(STUDY)))
    source=stage_source(STUDY)
    ids=[]
    for job in jobs:
        key=job['id']
        file=Path(job['plan'])
        folder=file.parent
        plan=json.loads(file.read_bytes()) if file.exists() else dict(package=a0['package'],
            package_sha256=a0['package_sha256'],parent=dict(checkpoint=a0['checkpoint'],clock_s=0.,
            checkpoint_sha256=a0['checkpoint_sha256']),schedule=job['stages'])
        package=verified_package(plan)
        scenario=stable_id('scn',experiment,key)
        run=stable_id('run',experiment,key)
        ids.append(run)
        feeds=' → '.join(r['fluid'] for r in job['stages'])
        catalog.upsert_scenario(Scenario(id=scenario,experiment_id=experiment,branch=key,name=key,title=feeds,spec=plan))
        title=f"配对 {job['order']} · {key} · {job['label']} · {job['fluid']} · {job['accepted_clock_s']/86400:g}/{job['target_s']/86400:g} 天"
        if job['attempted_end_s'] is not None:
            title+=f" · 试算至 {job['attempted_end_s']/86400:g} 天"
        if job['reason']:
            title+=' · '+job['reason']
        catalog.upsert_run(Run(id=run,name=key,title=title,project_id=COMPARISON_PROJECT,sample_id=sample_id,
            model_revision_id=revision,scenario_id=scenario,experiment_id=experiment,
            purpose=f"{sample} · {feeds} · {job['execution']}",database_id=package['database_id'],
            database_sha256=package['database_sha256'],status={'RESUMABLE':'PAUSED'}.get(job['state'],job['state']),
            solver=f"{job['backend']} · PhreeqcRM · {job['mpi_ranks']} ranks",source='imported',kind='diagnostic',
            grid='25',output_dir=str(folder),manifest_path=str(file if file.is_file() else STUDY/'study.json'),
            accepted_s=job['accepted_clock_s'],parent_checkpoint=a0['checkpoint'],error=job['reason'],
            params=dict(live=job,physical_plan=plan,mpi_ranks=job['mpi_ranks'],cutoff=state['updated_at']),
            meta=dict(campaign_role='software_benchmark',source_sample=sample,effective_backend=job['effective_backend'],
                      database_package=str(package['path']))))
        register_accepted_fields(catalog,run,plan,package,package['path']/'states',
                                 dict(id=a0['checkpoint'],sha256=a0['checkpoint_sha256']),0.)
        previous=a0['checkpoint']
        for marker in job['endpoints']:
            note=Path(marker['path'])
            native=register_accepted_fields(catalog,run,plan,package,note.parent/'states',
                dict(id=marker['checkpoint'],sha256=marker['checkpoint_sha256']),marker['elapsed_s'],
                archive_source=dict(receipt=str(note),sha256=digest(note)))
            register_stage(catalog,run,source,package,job,marker,previous,native)
            previous=marker['checkpoint']
        if job['accepted_clock_s'] and not any(m['elapsed_s']==job['accepted_clock_s'] for m in job['endpoints']):
            register_accepted_fields(catalog,run,plan,package,folder/'checkpoints',job['recovery_head'],job['accepted_clock_s'])
        for i,stage in enumerate(plan['schedule']):
            marker=next((r for r in job['endpoints'] if r['stage']==i+1),{})
            catalog.upsert_run_stage(run,i,job['stages'][i]|stage|dict(checkpoint=marker.get('checkpoint',''),accepted_s=marker.get('elapsed_s')))
    return ids


def desktop_binding(catalog, reg):
    """Only attach native results to a request whose full frozen identity still matches."""
    origin = reg['record'].get('desktop_origin')
    if not origin:
        return None
    row = catalog.get_run(origin['run_id'])
    if row is None:  # portable catalog rebuild from the immutable registration
        return None
    params = catalog.run_params(row['id'])
    dispatch = params.get('dispatch') or {}
    source = params.get('input') or {}
    if (row['project_id'] != origin['project_id'] or row['model_revision_id'] != origin['model_revision_id']
            or row['identity_hash'] != origin['identity'] or source.get('sha256') != origin['input_sha256']
            or dispatch.get('task') != reg['task']['id'] or dispatch.get('sample') != reg['task']['sample']
            or digest(Path(source['path'])) != origin['input_sha256']):
        raise ValueError('正式计算与已保存的桌面输入、项目或修订身份不符')
    return row, params


def retire_projection(catalog, project, run, key):
    """Hide only the redundant generated project. Preserve field ids and old references."""
    old = catalog.get_run(run)
    if not old or old['project_id'] != project or old['name'] != key or old['source'] != 'imported':
        return
    if json.loads(old['meta_json']).get('campaign_role') != 'geohistory':
        return
    catalog.execute("UPDATE runs SET meta_json=json_set(meta_json,'$.campaign_role','legacy_projection') "
                    "WHERE id=?", (run,))
    if not catalog.scalar("SELECT 1 FROM runs WHERE project_id=? AND id<>?", (project,run)):
        catalog.execute("INSERT OR IGNORE INTO desktop_removed VALUES ('project',?,?,?)",
                        (project,old['title'],utc_now()))
    else:
        catalog.execute("INSERT OR IGNORE INTO desktop_removed VALUES ('run',?,?,?)",
                        (run,old['title'],utc_now()))
    catalog.audit('consolidate_projection','run',run,dict(task=key))


def register_histories(catalog,state,histories):
    """Keep the specimen and native model distinct from solver comparison runs."""
    if not histories:
        return []
    from .object_model import Project, Sample, Model, ModelRevision
    from frreact_core.locations import asset_path
    entries={r['task']['id']:r for r in json.loads((STUDY/'registrations.json').read_bytes())}
    ids=[]
    for job in histories:
        key=job['id']
        reg=entries[key]
        a0=reg['a0']
        sample=job['sample']
        grid=a0['coordinate_frame']
        folder=STUDY/'runs'/key
        file=folder/'adaptive-plan.json'
        plan=json.loads(file.read_bytes()) if file.is_file() else dict(
            package=a0['package'],package_sha256=a0['package_sha256'],schedule=job['stages'],
            parent=dict(checkpoint=a0['checkpoint'],clock_s=0.,checkpoint_sha256=a0['checkpoint_sha256']))
        package=verified_package(plan)
        if package['sha']!=a0['package_sha256'] or package['database_sha256']!=job['database_sha256']:
            raise ValueError('地史样品的模型包或数据库与登记不符')
        shape=tuple(package['grid']['shape_zyx'][::-1])
        resolution=str(shape[0]) if len(set(shape))==1 else '×'.join(map(str,shape))
        project=stable_id('prj',key)
        sid=stable_id('sample',key)
        model=stable_id('model',key)
        revision=stable_id('revision',model,package['sha'])
        experiment=stable_id('exp',revision,'geohistory')
        scenario=stable_id('scn',experiment,job['scenario_sha256'])
        run=stable_id('run',experiment,key)
        title=f'地史应用 · {sample}'
        mapping=package['grid'].get('geohistory_input',{}).get('label_mapping')
        if mapping!=a0.get('label_mapping'):
            raise ValueError('地史登记与模型包的 CT 类别对应关系不一致')
        purpose=f"G → W → N · 观测节点 {job['observation_stage']}"
        if mapping:
            purpose+=' · CT 标签→材料 '+', '.join(f'{k}→{v}' for k,v in
                sorted(mapping['source_to_model'].items(),key=lambda item:int(item[1])))
        binding=desktop_binding(catalog,reg)
        params={}
        projection=None
        extra=dict(source='imported')
        if binding:
            row,params=binding
            projection=(project,run,key)
            project,sid,revision=row['project_id'],row['sample_id'],row['model_revision_id']
            run,experiment,scenario=row['id'],row['experiment_id'],row['scenario_id']
            title=reg['record']['desktop_origin']['title']
            extra=dict(source='desktop', identity_hash=row['identity_hash'],created=row['created'])
        else:
            catalog.upsert_project(Project(id=project,name=key,title=title,store_path=str(folder)))
            catalog.upsert_sample(Sample(id=sid,project_id=project,name=sample,title=sample,
                shape_xyz=tuple(grid['shape_zyx'][::-1]),spacing_m=grid['spacing'],origin_m=grid['origin'],
                source_path=str(asset_path(a0['labels']))))
            catalog.upsert_model(Model(id=model,project_id=project,sample_id=sid,name=key,title=title))
            catalog.upsert_revision(ModelRevision(id=revision,model_id=model,name=key,title=title,
                content_hash=package['sha'],spec=reg['record']))
            catalog.upsert_experiment(Experiment(id=experiment,project_id=project,name=key,title=title,campaign_path=str(folder)))
            catalog.upsert_scenario(Scenario(id=scenario,experiment_id=experiment,branch=key,name=key,title='G → W → N',spec=plan))
        ids.append(run)
        ranks=job.get('mpi_ranks',reg['task']['mpi_ranks'])
        catalog.upsert_run(Run(id=run,name=key,title=f"{title} · {job['fluid']} · {job['accepted_clock_s']/31557600:.7g}/{job['target_s']/31557600:.7g} 年",
            project_id=project,sample_id=sid,model_revision_id=revision,scenario_id=scenario,experiment_id=experiment,
            purpose=purpose,database_id=package['database_id'],
            database_sha256=package['database_sha256'],status={'RESUMABLE':'PAUSED'}.get(job['state'],job['state']),
            solver=f"{job.get('backend','PETSc')} · PhreeqcRM · {ranks} ranks",**extra,kind='production',grid=resolution,
            output_dir=str(folder),manifest_path=str(file if file.is_file() else STUDY/'registrations.json'),
            accepted_s=job['accepted_clock_s'],parent_checkpoint=a0['checkpoint'],error=job['reason'],
            params=dict(params,live=job,physical_plan=plan,mpi_ranks=ranks,cutoff=state['updated_at']),
            meta=dict(campaign_role='geohistory',source_sample=sample,effective_backend=job['effective_backend'],
                      database_package=str(package['path']))))
        register_accepted_fields(catalog,run,plan,package,package['path']/'states',
                                 dict(id=a0['checkpoint'],sha256=a0['checkpoint_sha256']),0.)
        source=history_source(folder,job)
        previous=a0['checkpoint']
        for marker in job['endpoints']:
            note=Path(marker['path'])
            native=register_accepted_fields(catalog,run,plan,package,note.parent/'states',
                dict(id=marker['checkpoint'],sha256=marker['checkpoint_sha256']),marker['elapsed_s'],
                archive_source=dict(receipt=str(note),sha256=digest(note)))
            register_stage(catalog,run,source,package,job,marker,previous,native)
            previous=marker['checkpoint']
        if job['accepted_clock_s'] and not any(m['elapsed_s']==job['accepted_clock_s'] for m in job['endpoints']):
            register_accepted_fields(catalog,run,plan,package,folder/'checkpoints',job['recovery_head'],job['accepted_clock_s'])
        for i,stage in enumerate(plan['schedule']):
            marker=next((r for r in job['endpoints'] if r['stage']==i+1),{})
            catalog.upsert_run_stage(run,i,job['stages'][i]|stage|dict(checkpoint=marker.get('checkpoint',''),accepted_s=marker.get('elapsed_s')))
        if projection:
            retire_projection(catalog,*projection)
    return ids
