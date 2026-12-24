"""Read actual finite-kinetic phase changes and native integrator receipts."""

from contextlib import ExitStack
import gzip
from hashlib import sha256
from io import BufferedReader
import json
import re

import numpy as np

from geochemistry.v200.simulation import registered_input

from . import finite_phase_model, history, reaction_partitions


FLAG = re.compile(rb'^[ \t]*-use_cvode[ \t]+([01])\b')
KINETIC_RAW = re.compile(rb'^[ \t]*KINETICS_RAW[ \t]+[0-9]+\b')


def _read(reg, run, relative):
    ref,path = registered_input(reg,run,relative)
    return ref,json.loads(path.read_bytes())


def _check_native_flags(path, expected_hash, cvode):
    digest = sha256()
    flags,definitions = 0,0
    with ExitStack() as files:
        stream = files.enter_context(path.open('rb'))
        for _ in range(2):
            if not stream.peek(2).startswith(b'\x1f\x8b'):
                break
            stream = files.enter_context(BufferedReader(gzip.GzipFile(fileobj=stream)))
        for line in stream:
            digest.update(line)
            if KINETIC_RAW.match(line):
                definitions += 1
            if flag := FLAG.match(line):
                if (flag.group(1)==b'1')!=cvode:
                    raise ValueError('原生动力学积分器设置偏离冻结计划')
                flags += 1
    if digest.hexdigest()!=expected_hash or flags!=definitions:
        raise ValueError('动力学原生快照摘要或积分器记录不完整')
    return definitions


def _checkpoint(reg, run, stage, plan, method):
    prefix = f'fields/stage-{stage["stage_index"]:02d}/native'
    ref, path = registered_input(reg,run,f'{prefix}/checkpoint.json')
    meta = json.loads(path.read_bytes())
    if meta['time_s']!=stage['time_s'] or meta['database_sha256']!=plan['database_sha256']:
        raise ValueError('原生动力学检查点时刻或数据库不相符')
    if meta.get('schema') in (reaction_partitions.SCHEMA,reaction_partitions.RANK_SCHEMA,reaction_partitions.SHARD_SCHEMA):
        reaction_partitions.read_index(path.parent)
        scope = [(f'{prefix}/rank-{rank:03d}', shard['stop']-shard['start'])
                 for rank,shard in zip(reaction_partitions.worker_ranks(meta),meta['shards'],strict=True)]
    else:
        scope = [(prefix,meta['n'])]
    count = 0
    cohort = []
    for name,cells in scope:
        worker_ref,worker = _read(reg,run,f'{name}/checkpoint.json') if name!=prefix else (ref,meta)
        if (worker['n']!=cells or worker['time_s']!=meta['time_s']
                or worker['database_sha256']!=meta['database_sha256']):
            raise ValueError('动力学反应器的原生分片身份不一致')
        raw_ref, raw = registered_input(reg,run,f'{name}/engine.raw')
        definitions = _check_native_flags(raw,worker['raw_sha256'],method=='cvode')
        if definitions>cells:
            raise ValueError('动力学记录数超过已登记水域数')
        count+=definitions
        cohort.append(dict(reactors=cells,kinetics=definitions,index=worker_ref,raw=raw_ref))
    if not count:
        raise ValueError('末态原生文件未记录有效的动力学定义')
    return dict(checkpoint=ref,reactors=meta['n'],reactors_with_kinetics=count,
                partitions=len(scope),integrator=method,cohort=cohort)


def read(reg, run):
    record = reg.store.read_manifest(reg.project_id,run)
    if record['scenario_id']!=history.RUN or record['status']!='COMPLETED':
        raise ValueError('请选择已完成的有限动力学反应历史')
    report_ref, report = _read(reg,run,'diagnostics/history_result.json')
    plan_run, grid_run = report['plan'], report['source_grid']
    if (report['run']!=run or record['parameters']['source_run_id']!=plan_run
            or record['parameters']['source_grid_run_id']!=grid_run):
        raise ValueError('反应历史、冻结计划和化学网格身份不相符')
    plan_ref, plan = _read(reg,plan_run,'diagnostics/history_plan.json')
    grid_ref,grid_path = registered_input(reg,grid_run,'fields/initial_grid.npz')
    for owner,ref in ((plan_run,plan_ref),(grid_run,grid_ref)):
        if record['input_hashes'].get(f'results/{owner}/{ref["path"]}')!=ref['sha256']:
            raise ValueError('历史引用的化学格或计划摘要未能核对')
    if (plan['source_run_id']!=grid_run or plan['database_sha256']!=report['database_sha256']
            or plan.get('kinetic_phases')!=report.get('kinetic_phases')):
        raise ValueError('冻结动力学参数、网格或数据库摘要不一致')
    params=plan.get('kinetic_phases',{})
    if not params:
        raise ValueError('此历史没有配置有限动力学矿相')
    method = finite_phase_model.kinetic_integrator(plan)
    if report.get('kinetic_integrator',method)!=method:
        raise ValueError('汇总与冻结计划记录的积分器不一致')

    with np.load(grid_path,allow_pickle=False) as grid:
        basis = list(grid['phase_names'])
        selected = [basis.index(phase) for phase in params]
        initial = grid['stock_mol'][:,selected].sum(axis=0)
        frozen = (grid['inaccessible_stock_mol'][:,selected].sum(axis=0)
                  if 'inaccessible_stock_mol' in grid else np.zeros(len(selected)))
    stages=report['stages']
    if [s['stage_index'] for s in stages]!=list(range(record['completed_stage_index']+1)):
        raise ValueError('已提交阶段的编号不连续')
    checked=[]
    equilibrium=None
    previous=None
    for index,row in enumerate(stages):
        scope=f'fields/stage-{index:02d}'
        state_ref=ledger_ref=None
        values=initial
        if index>0:
            ledger_ref, ledger = _read(reg,run,f'{scope}/ledger.json')
            if ledger!=row:
                raise ValueError(f'阶段 {index} 独立账本与历史汇总不符')
            state_ref, path=registered_input(reg,run,f'{scope}/state.npz')
            with np.load(path,allow_pickle=False) as data:
                values=data['stock_mol'][:,selected].sum(axis=0)
        total=values+frozen
        archived={p['phase']:p['mol'] for p in row['phases']}
        if not np.allclose(total,[archived[p] for p in params],rtol=2e-11,atol=1e-21):
            raise ValueError(f'阶段 {index} 动力学相库存校验失败')
        if row['stage']=='After equilibration' and row['time_s']==0.:
            equilibrium=total.copy()
        amounts=[
            dict(phase=phase,total_mol=float(total[j]),accessible_mol=float(values[j]),
                 change_since_previous_mol=None if previous is None else float(total[j]-previous[j]),
                 change_after_equilibration_mol=None if equilibrium is None else float(total[j]-equilibrium[j]))
            for j,phase in enumerate(params)
        ]
        checked.append(dict(stage=index,name=row['stage'],time_s=row['time_s'],feed=row['feed'],
                            reaction_updates=row.get('reaction_updates'),stock=amounts,
                            ledger=ledger_ref,state=state_ref))
        previous=total
    native=_checkpoint(reg,run,stages[-1],plan,method)
    return dict(run=run,plan=plan_run,grid=grid_run,integrator=method,native_execution=native,
                kinetics=params,equilibrium_phases=plan['equilibrium_phases'],stages=checked,
                reaction_clock=report.get('reaction_clock'),database=plan.get('database_id'),
                completed_time_s=report['completed_time_s'],report=report_ref,plan_artifact=plan_ref)
