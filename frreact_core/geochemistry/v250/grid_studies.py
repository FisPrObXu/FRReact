"""Read project-owned, queued resolution windows through the ordinary workbench result pages."""
from functools import lru_cache

from project_results.store import ProjectResultStore
from project_results.workflow import WorkflowRegistry, local_file
from . import campaign_results, g1_checkpoint, history, project_continuation, project_pipeline


@lru_cache(maxsize=2)
def _progress_registry(root,version,project,identity):
    registry=WorkflowRegistry(ProjectResultStore(root,version),project)
    if g1_checkpoint.file_identity(registry.receipt_path)!=identity:
        raise ValueError('项目导入记录在读取过程中发生变化，请刷新。')
    return registry


def progress_registry(store,project):
    """Reuse the import receipt on status polls. Each call still reads the live run manifests."""
    path=local_file(store.project_dir(project),'input/import_receipt.json')
    return _progress_registry(store.root,store.software_version,project,g1_checkpoint.file_identity(path))


def study(reg, name, *, polling=False):
    if not campaign_results.KEY.fullmatch(name):
        raise ValueError('请选择已登记的网格研究。')
    folder=reg.store.root.parent/'campaigns'/name
    spec=campaign_results.read(folder/'grid_study.json')
    if (spec['schema']!='frreact.project-grid-study/1' or spec['project']!=reg.project_id or
            spec['source_package']!=reg.package or spec['name']!=name):
        raise ValueError('网格研究与所选岩样不一致。')
    store=ProjectResultStore(spec['store'],spec['version'])
    if polling:
        other=reg.verified_copy(store,spec['receipt_sha256'],digest=g1_checkpoint.digest)
    else:
        other=reg.verified_copy(store,spec['receipt_sha256'])
    queue_file=folder/'grid_queue.json'
    queue=campaign_results.read(queue_file) if queue_file.exists() else dict(state='REGISTERING',windows={})
    return other,spec,queue


def result_registry(reg, name, run, *, reaction, reference=None):
    other,_,queue=study(reg,name)
    allowed=set()
    for window in queue['windows'].values():
        job=window['run']
        row=other.store.read_manifest(reg.project_id,job)
        if row['scenario_id']!=project_pipeline.JOB or row['parameters']['configuration_sha256']!=window['configuration_sha256']:
            raise ValueError('网格研究与已登记的计算配置不一致。')
        target=row.get('pipeline_outputs',{}).get('reactions',{}).get('run') if reaction else job
        if target:
            allowed.add(target)
    if run not in allowed or reference and reference not in allowed:
        raise ValueError('请选择此网格研究中已经登记的结果。')
    return other


def saved_readback(window, job, reaction):
    """Return the recorded grid-study result without repeating the native RAW reconstruction."""
    evidence=window.get('evidence') or {}
    proof=evidence.get('material_readback')
    if not proof:
        return None
    job_files={a['path']:a['sha256'] for a in job['artifacts']}
    reaction_files={a['path']:a['sha256'] for a in reaction['artifacts']}
    if (proof['schema']!='frreact.class-physical-readback/1' or job['status']!='COMPLETED'
            or reaction['status']!='COMPLETED' or proof['job']!=job['run_id'] or proof['job']!=window['run']
            or proof['run']!=reaction['run_id'] or evidence['reaction_run']!=proof['run']
            or proof['configuration_sha256']!=job_files.get('diagnostics/project_configuration.json')
            or job['parameters']['configuration_sha256']!=window['configuration_sha256']
            or proof['report_sha256']!=reaction_files.get('diagnostics/history_result.json')
            or proof['report_sha256']!=evidence['report_sha256'] or proof['cells']!=window['cells']
            or [s['stage'] for s in proof['stages']]!=list(range(reaction['completed_stage_index']+1))):
        raise ValueError('保存的网格验证结果与原任务或原生阶段不匹配。')
    summary={k:proof[k] for k in ('cells','classes','recorded_status')}
    summary['stages']=[]
    for stage in proof['stages']:
        item={k:stage[k] for k in ('stage','feed','time_s','max_native_stock_error_mol','max_class_pore_error_m3')}
        item.update(flow=bool(stage.get('flow')),charge_admission=stage.get('charge_admission'))
        summary['stages'].append(item)
    return summary


def catalog(reg):
    studies=[]
    for file in sorted((reg.store.root.parent/'campaigns').glob('*/grid_study.json')):
        if campaign_results.read(file)['project']!=reg.project_id:
            continue
        other,spec,queue=study(reg,file.parent.name,polling=True)
        monitor_file=file.parent/'grid_monitor.json'
        monitor=campaign_results.read(monitor_file) if monitor_file.is_file() else {}
        windows=[]
        for side,window in queue['windows'].items():
            row=other.store.read_manifest(reg.project_id,window['run'])
            child=row.get('pipeline_outputs',{}).get('reactions',{}).get('run')
            record=other.store.read_manifest(reg.project_id,child) if child else {}
            stage=record.get('completed_stage_index') if record.get('scenario_id')==history.RUN else None
            endpoint=project_continuation.status_json(other,child,record,f'fields/stage-{stage:02d}/ledger.json') if stage is not None else {}
            work=window.get('evidence',{}).get('parallel_chemistry')
            if not work and stage is not None:
                work=project_continuation.chemistry_work(other,child,record,stage)
            active_ranks=None
            if work and work.get('backend')=='mpi' and work.get('workers'):
                active_ranks=sum(w['successful_updates']>0 for w in work['workers'])
            proof=proof_error=None
            try:
                proof=saved_readback(window,row,record)
            except (ValueError,KeyError,TypeError):
                proof_error='保存的网格验证结果与任务记录不符，请检查原任务。'
            sample=window
            if (queue['state']=='RUNNING' and str(queue.get('side'))==side
                    and str(monitor.get('side'))==side and monitor.get('run')==window['run']
                    and monitor.get('seen','')>=queue.get('observed_at','')
                    and (row['status']=='RUNNING' or 'window_wall_s' not in window)):
                sample=monitor
            performance=window.get('evidence',{}).get('class_performance')
            storage_s=(sum(u['total_wall_s'] for u in performance['post_reaction_storage'])
                       if performance else None)
            windows.append(dict(side=int(side),factor=window['factor'],job=window['run'],status=row['status'],
                worker_version=window.get('worker_version',spec['version']),
                reaction=child if stage is not None else None,completed_s=endpoint.get('time_s'),
                completed_stage=endpoint.get('stage'),error=record.get('error') or row.get('error'),
                peak_rss_bytes=sample.get('peak_tree_rss_bytes'),wall_s=sample.get('window_wall_s'),
                sample_at=sample.get('seen'),
                actual_chemistry_ranks=active_ranks,saved_readback=proof,readback_error=proof_error,
                storage_wall_s=storage_s,chemistry_wall_s=window.get('evidence',{}).get('chemistry_wall_s')))
        config=spec['configuration']
        studies.append(dict(name=spec['name'],version=spec['version'],state=queue['state'],error=queue.get('error'),
            native_shape=other.shape,requested_ranks=config['resources']['ranks'],events=config['chemistry']['events'],
            initial_contact_s=config['chemistry'].get('initial_liquid_relaxation_s'),windows=windows))
    return studies
