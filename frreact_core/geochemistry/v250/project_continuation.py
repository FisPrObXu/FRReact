"""Revise a project's unexecuted events, preserving the immutable parent and its native checkpoints."""
from itertools import islice
import hashlib
import json
import os
from pathlib import Path

from geochemistry.v200.simulation import registered_input
from project_results.store import _path_lock,_write_json
from project_results.export_dependencies import feedback_history_links
from project_results.workflow import local_file
from . import feedback_cycle
from . import history, project_pipeline as pipeline, reaction_partitions


def compatible_prefix(before, after, cfg):
    """Compare the native state reader of the two runs before copying any stage."""
    legacy='ed73ee6d17065b3077bbee0faa46eefffa27b2e39e68447ddb5da7f46f400754'
    class_reader='98281229562367cb3afa65a3c214cf7221ebbdad808eb19f81e34ac08cc9c9a1'
    charge_reader='ac02cbc1bfaae96fd6cce1cf15a496b66233c4b58236e9fa6e239a704e27474a'
    native_charge_reader='8d841ffa1364786f3194769b510b4a3e105d7b3f7e4dde139ee30c8a3aecf589'
    storage_timing_reader='2a3c48fedd33cbb828476129c7de6f92fbdc008929a2214c1544011005be9ad1'
    # Both charge revisions change only the explicitly enabled charge branch.
    allowed=set()
    if 'charge_policy' not in cfg.get('class_model',{}):
        allowed.update((('history.py',class_reader,charge_reader),
            ('history.py',class_reader,native_charge_reader),('history.py',charge_reader,native_charge_reader)))
    if 'class_model' not in cfg:
        allowed.update((('history.py',legacy,class_reader),('history.py',legacy,charge_reader),
            ('history.py',legacy,native_charge_reader),
            ('reaction.py','329d299440a046027651ffca6afd7c11374bd9ffc2e3ae9817e4da06ae479a5d',
                           '3ef4d10a1e5236549a907e574cc30b6f43b398dd5c2434bbc8bfdebcc2855478')))
        if 'water_storage' not in cfg.get('feedback',{}):
            allowed.update(('history.py',digest,storage_timing_reader) for digest in
                           (legacy,class_reader,charge_reader,native_charge_reader))
    def agrees(name, old, new):
        return old==new or (name,old,new) in allowed
    if (before['engine_sha256']!=after['engine_sha256']
            or not agrees('history.py',before['python_sha256'],after['python_sha256'])):
        return False
    for field in ('checkpoint_reader_sha256','coarse_feedback_sha256','shared_face_code_sha256'):
        a,b=before.get(field),after.get(field)
        if a==b:
            continue
        if (not isinstance(a,dict) or not isinstance(b,dict) or a.keys()!=b.keys()
                or any(not agrees(key,a[key],b[key]) for key in a)):
            return False
    return True


def status_json(reg, child, record, relative):
    """Read a progress field against the same manifest snapshot as the displayed stage."""
    if (record.get('project_id'), record.get('run_id')) != (reg.project_id, child):
        raise ValueError('阶段记录与任务归属不符。')
    expected = next((a['sha256'] for a in record['artifacts'] if a['path'] == relative), None)
    if not expected:
        raise ValueError('阶段记录缺少已保存字段 ' + relative)
    path = local_file(reg.store.run_dir(reg.project_id, child), relative)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('阶段字段与保存记录不符，请刷新后查看。')
    return json.loads(data)


def chemistry_work(reg, child, record, index):
    if index is None:
        return None
    report='diagnostics/history_result.json'
    registered={ref['path'] for ref in record['artifacts']}
    if record['status']=='COMPLETED' and report in registered:
        return status_json(reg,child,record,report).get('parallel_chemistry')
    stage=f'fields/stage-{index:02d}/native/checkpoint.json'
    if stage not in registered:
        return None
    meta=status_json(reg,child,record,stage)
    if meta.get('schema') not in (reaction_partitions.RANK_SCHEMA,reaction_partitions.SHARD_SCHEMA):
        return None
    ranks=reaction_partitions.worker_ranks(meta)
    return dict(backend='mpi',ranks=meta['communicator_size'],logical_shards=len(ranks),workers=[s['work'] for s in meta['shards']],
                scope='Native worker pool through the selected committed stage',time_s=meta['time_s'])


def status(reg,job):
    db,project=reg.store,reg.project_id
    row=db.read_manifest(project,job)
    if row['scenario_id']!=pipeline.JOB:
        raise ValueError('请选择完整项目计算。')
    outputs=row.get('pipeline_outputs',{})
    child=outputs.get('reactions',{}).get('run')
    record=db.read_manifest(project,child) if child else {}
    index=record.get('completed_stage_index')
    state=status_json(reg,child,record,f'fields/stage-{index:02d}/ledger.json') if index is not None else {}
    cfg,_=pipeline._registered_configuration(reg,job,completed_only=False)
    return dict(status=row['status'],outputs=outputs,run=job,index=index,time_s=state.get('time_s',0),
                name=state.get('stage'),completed=max(0,(index or 0)-1),events=cfg['chemistry']['events'],
                feeds=list(cfg['chemistry']['fluids']),continued_by=row.get('continued_by'),
                chemistry_work=chemistry_work(reg,child,record,index),
                pause_requested=(db.run_dir(project,job)/'stop.request').exists(),error=row.get('error'))


def intervals(chem):
    merged=history.merge_identical_stages(chem['events'])
    cycle=history.event_schedule.CycleSchedule(merged,chem.get('cycle_repetitions',1),merge_wrap=True)
    return history.event_intervals(merged,cycle,cycle.end_s)


def inherit_flow(reg,owner,new_owner,grid,run):
    """Give the continued history a verified reference to an unchanged native field."""
    db,project=reg.store,reg.project_id
    row=db.read_manifest(project,run)
    if (row['scenario_id']!=feedback_cycle.SCENARIO or row['status']!='COMPLETED'
            or row['parameters'].get('source_run_id')!=owner or row['parameters'].get('source_grid_run_id')!=grid):
        raise ValueError('原生反馈场与已完成历史或化学网格不符。')
    verified=[registered_input(reg,run,f['path']) for f in row['artifacts']]
    params=dict(row['parameters'],source_run_id=new_owner,inherited_native_run=run,
                projection_identity=pipeline.identity([new_owner,run,row['parameters']['projection_identity']]))
    new=db.create_run(project,scenario_id=feedback_cycle.SCENARIO,title='继承的原生水力检查点',run_type='flow',
        status='RUNNING',parameters=params,input_hashes={f"results/{run}/{ref['path']}":ref['sha256'] for ref,_ in verified})['run_id']
    try:
        root=db.run_dir(project,new);described=[]
        for ref,source in verified:
            relative=Path(ref['path'])
            target=root/relative.with_name(relative.name.replace(run,new))
            target.parent.mkdir(parents=True,exist_ok=True)
            if relative.as_posix()==feedback_cycle.REPORT:
                report=json.loads(source.read_bytes())
                if report.get('flow_run')!=run:
                    raise ValueError('原生反馈报告归属不同。')
                _write_json(target,dict(report,flow_run=new,inherited_native_run=run))
            else:
                os.link(source,target)
            described.append(db._describe_artifact(project,new,target,ref['kind']))
        db._commit_artifacts(project,new,described)
        db.update_run(project,new,status='COMPLETED',scientific_validity=row.get('scientific_validity'))
    except Exception as error:
        db.update_run(project,new,status='FAILED',error=str(error))
        raise
    return new


def remap_flow_links(ledger,mapping):
    checkpoint=ledger.get('feedback_checkpoint') or {}
    if checkpoint.get('flow_run') in mapping:
        checkpoint['flow_run']=mapping[checkpoint['flow_run']]
    for row in [ledger.get('hydraulics'),*ledger.get('hydraulic_intervals',[])]:
        if row and row.get('flow_run') in mapping:
            row['flow_run']=mapping[row['flow_run']]


def revise(reg,job,events):
    db,project=reg.store,reg.project_id
    with _path_lock(db.run_dir(project,job)/'continuation'):
        info=status(reg,job)
        if info['continued_by']:
            existing=info['continued_by']
            cfg,_=pipeline._registered_configuration(reg,existing,completed_only=False)
            if history.validate_events(events,history._read(reg,db.read_manifest(project,existing)['pipeline_plan'],
                  'diagnostics/history_plan.json')['configured'],periodic='cycle_repetitions' in cfg['chemistry'])==cfg['chemistry']['events']:
                return existing
            raise ValueError('此计划已经接续，请在最新暂停任务中编辑。')
        if info['status']!='INTERRUPTED' or info['index'] is None:
            raise ValueError('请先暂停并等到有效检查点写出。')
        cfg,_=pipeline._registered_configuration(reg,job,completed_only=False)
        prior=cfg['chemistry'].copy()
        child=info['outputs']['reactions']['run']
        parent=db.read_manifest(project,job)
        original=db.read_manifest(project,child)
        ids=parent.get('worker_stage_identities',parent['parameters']['stage_identities'])
        pipeline.restored_reaction(reg,job,info['outputs'],parent['pipeline_plan'],ids,
                                   openlb_flow=cfg.get('openlb_flow_run'))
        cfg['chemistry']['events']=events
        if any(e['duration_s']>3600 for e in events):
            cfg['chemistry'].setdefault('cycle_repetitions',1)
        checked=pipeline.validate(reg,cfg)
        cfg,_,_,_,_,configured,new_ids,_=checked
        if cfg['chemistry']==prior:
            return job
        if any(ids[key]!=new_ids[key] for key in ('chemgrid','hydraulics')):
            raise ValueError('修改后续阶段时必须使用原结构、流场和库存。')
        n=info['completed']
        before=list(islice(intervals(prior),n)); after=list(islice(intervals(cfg['chemistry']),n+1))
        if before!=after[:n] or len(after)<=n:
            raise ValueError('已完成的物理区间必须保持相同，并保留至少一个后续阶段。相邻同条件阶段会合并。')
        grid=info['outputs']['chemgrid']['run']
        # Verify all material before creating the new chain. Registered native files
        # include the engine snapshot and every partition for this accepted prefix.
        prefix={f'fields/stage-{i:02d}' for i in range(info['index']+1)}
        files=[]
        for entry in original['artifacts']:
            name=entry['path']
            if any(parent.as_posix() in prefix for parent in Path(name).parents) or name=='diagnostics/bound_fluid_endmembers.json':
                ref,source=registered_input(reg,child,name)
                files.append((ref,source))
        for i in range(info['index']+1):
            directory=f'fields/stage-{i:02d}/'
            members={ref['path'][len(directory):] for ref,_ in files if ref['path'].startswith(directory)}
            if not {'state.npz','ledger.json'}<=members or not any(s.startswith('native/') for s in members):
                raise ValueError('选定阶段缺少可恢复原生状态。')
            if 'charge_policy' in cfg.get('class_model',{}) and 'charge_inputs.npz' not in members:
                raise ValueError('选定阶段缺少原生逐更新电荷验收记录。')
        mpi_partitions=None
        if cfg['resources'].get('chemistry_backend')=='mpi':
            _,checkpoint=registered_input(reg,child,f"fields/stage-{info['index']:02d}/native/checkpoint.json")
            meta=reaction_partitions.read_index(checkpoint.parent)
            mpi_partitions=len(reaction_partitions.worker_ranks(meta))
        new=pipeline.queue(reg,cfg,pipeline.identity(cfg),inherited_mpi_partitions=mpi_partitions)
        try:
            plan,react=pipeline.new_history(db,project,new,grid,cfg,configured,new_ids)
            new_row=db.read_manifest(project,react)
            if not compatible_prefix(original['parameters'],new_row['parameters'],cfg):
                raise ValueError('续算所需的原生求解器或检查点读取版本不同。')
            root=db.run_dir(project,react)
            flows={}
            for ref,source in files:
                if ref['path'].endswith('/ledger.json'):
                    for flow in feedback_history_links(json.loads(source.read_bytes())):
                        if flow not in flows:
                            flows[flow]=inherit_flow(reg,child,react,grid,flow)
            described=[]
            for ref,source in files:
                target=root/ref['path']
                target.parent.mkdir(parents=True,exist_ok=True)
                if flows and ref['path'].endswith('/ledger.json'):
                    ledger=json.loads(source.read_bytes());remap_flow_links(ledger,flows)
                    _write_json(target,ledger)
                else:
                    os.link(source,target)
                described.append(db._describe_artifact(project,react,target,ref['kind']))
            db._commit_artifacts(project,react,described)
            db.save_diagnostic(project,react,'continuation_parent.json',dict(job=job,reaction=child,
                completed_stage_index=info['index'],time_s=info['time_s'],inherited_flow_bindings=flows,members={ref['path']:ref['sha256'] for ref,_ in files}))
            db.update_run(project,react,status='INTERRUPTED',completed_stage_index=info['index'])
            outputs={k:dict(v,reused=True) for k,v in info['outputs'].items() if k!='reactions'}
            outputs['reactions']=dict(run=react,reused=False)
            db.update_run(project,new,status='INTERRUPTED',pipeline_outputs=outputs,pipeline_plan=plan,continued_from=job)
            db.update_run(project,job,continued_by=new)
        except Exception as error:
            db.update_run(project,new,status='FAILED',error=str(error))
            raise
        return new
