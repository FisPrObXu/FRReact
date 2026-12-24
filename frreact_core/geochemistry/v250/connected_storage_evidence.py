"""Read verified pressure and storage budgets from completed coupled histories."""

import json
import math

import numpy as np

from geochemistry.rc3.fluids import database
from geochemistry.rc3.phases import catalog
from geochemistry.v200.coupled_advance import ledger_matrix
from geochemistry.v200.simulation import registered_input

from . import coupling_options, history


def _document(reg, run, file):
    ref, path = registered_input(reg, run, file)
    return ref, json.loads(path.read_bytes())


def _close(actual, recorded, quantity, absolute_floor=0.):
    if not np.allclose(actual, recorded, rtol=2e-11, atol=absolute_floor):
        raise ValueError(f'压力与储量归档核对失败：{quantity}')


def _snapshot(reg, run, stage, plan, settings):
    index = stage['stage_index']
    prefix = f'fields/stage-{index:02d}'
    ledger_ref, saved = _document(reg, run, f'{prefix}/ledger.json')
    if saved != stage:
        raise ValueError(f'阶段 {index} 的独立账本与汇总记录不一致')
    native_ref, native = _document(reg, run, f'{prefix}/native/checkpoint.json')
    if (native['time_s'] != stage['time_s']
            or native['database_sha256'] != plan['database_sha256']):
        raise ValueError('原生检查点的时刻或数据库与阶段记录不一致')
    state_ref, state_path = registered_input(reg, run, f'{prefix}/state.npz')
    water_record = stage['water_ledger']
    if not water_record.get('boundary_includes_reservoir'):
        raise ValueError('该阶段未登记连通储量边界账本')
    components = native['components']
    h2o = components.index('H2O')
    phase_names = list(plan['phase_molar_volume_cm3_mol'])
    if phase_names != [row['phase'] for row in stage['phases']]:
        raise ValueError('阶段中矿物库存的排列与原计划不一致')
    phase_database = catalog(plan['database_id'])
    aliases = plan.get('phase_aliases', {})
    phase_catalog = {name:phase_database[aliases.get(name, name)] for name in phase_names}
    elements, aqueous_map, solid_map = ledger_matrix(components, phase_names, phase_catalog)
    element_indices = [elements.index(row['element']) for row in stage['elements']]

    with np.load(state_path, allow_pickle=False) as state:
        water = state['water_kg']
        volume = state['water_volume_m3']
        pressure = state['pressure_Pa']
        if (water.shape != (native['n'],) or pressure.shape != water.shape or volume.shape != water.shape
                or np.any(~np.isfinite(water) | ~np.isfinite(volume) | ~np.isfinite(pressure))
                or np.any(water <= 0.) or np.any(volume <= 0.)
                or np.any(pressure < settings['minimum_pressure_Pa'])):
            raise ValueError('原生水相数组缺失、维度不符或超出压力定义域')
        _close(volume,state['pore_capacity_m3'],'输运容量与孔容量')
        _close(volume.sum(),stage['transport_water_m3'],'阶段输运容量')
        _close(water.sum(),stage['aqueous_water_kg'],'阶段水质量')
        dissolved = state['concentration_mol_L'] * (1000. * volume[:,None])
        if np.any(~np.isfinite(dissolved[:, h2o]) | (dissolved[:, h2o] <= 0.)):
            raise ValueError('归档没有有效的溶剂库存')
        mw = float(np.median(water / dissolved[:, h2o]))
        _close(dissolved[:,h2o] * mw,water,'独立溶剂摩尔换算',1e-20)
        inlet, outlet = state['inlet'], state['outlet']
        pressure_in, pressure_out = state['reservoir_in_mol'], state['reservoir_out_mol']
        boundary_water = np.array([inlet[h2o],outlet[h2o],pressure_in[h2o],pressure_out[h2o]]) * mw
        _close(boundary_water,[stage['boundary_water_in_kg'],stage['boundary_water_out_kg'],
              water_record['reservoir_water_in_kg'],water_record['reservoir_water_out_kg']],'贯流及补排水',1e-25)
        internal = float(state['storage_internal_transfer_kg'])
        _close(internal,water_record['storage_internal_transfer_kg'],'内部压力转移')
        exchanges = int(state['storage_relaxation_steps'])
        if exchanges != water_record['storage_relaxation_steps']:
            raise ValueError('归档的连通压力更新次数不一致')
        pressure_range = [float(pressure.min()), float(pressure.max())]
        _close(pressure_range,[water_record['phase_pressure_min_Pa'],
                               water_record['phase_pressure_max_Pa']],'压力极值')
        reacted = float(state['water_reaction_kg'].sum())
        initial_water = float(state['initial_water_mass_kg'])
        _close([reacted,initial_water],[water_record['cumulative_reaction_kg'],
                                      water_record['initial_water_kg']],'初始及反应水量')
        residual = float(water.sum())-initial_water-boundary_water[0]+boundary_water[1]-reacted
        if abs(residual)>2e-10*initial_water:
            raise ValueError('由已提交数组重新核算的全域水量未闭合')

        aqueous = dissolved.sum(axis=0) @ aqueous_map
        solid = state['stock_mol'].sum(axis=0) @ solid_map
        incoming, outgoing = inlet @ aqueous_map,outlet @ aqueous_map
        initial_elements = state['initial_inventory']
        difference = aqueous + solid - initial_elements - (inlet - outlet) @ aqueous_map
        columns = zip(aqueous,solid,aqueous+solid,incoming,outgoing,strict=True)
        calculated = np.asarray(list(columns))[element_indices]
        recorded = [[row[k] for k in ('aqueous_mol','solid_mol','total_mol',
                         'cumulative_in_mol','cumulative_out_mol')] for row in stage['elements']]
        _close(calculated,recorded,'水相、固相及边界元素库存',1e-21)
        scale = np.maximum.reduce((np.abs(aqueous+solid),np.abs(initial_elements),np.full_like(aqueous,1e-12)))
        relative = float(np.max(np.abs(difference[element_indices])/scale[element_indices]))
        if relative>2e-8:
            raise ValueError('由阶段数组重新计算的元素收支未闭合')

    return dict(stage=index,name=stage['stage'],time_s=stage['time_s'],feed=stage['feed'],
                duration_s=stage['duration_s'],cells=len(pressure),
                transport_volume_m3=float(volume.sum()),water_kg=float(water.sum()),pressure_Pa=pressure_range,
                cumulative=dict(boundary_in_kg=float(boundary_water[0]),boundary_out_kg=float(boundary_water[1]),
                    reservoir_in_kg=float(boundary_water[2]),reservoir_out_kg=float(boundary_water[3]),
                    internal_transfer_kg=internal,reaction_water_kg=reacted,pressure_updates=exchanges),
                water_residual_kg=float(residual),max_element_relative_residual=relative,
                ledger=ledger_ref,state=state_ref,native_checkpoint=native_ref)


def read(reg, run):
    """Verify committed observations of the finite volume model using saved arrays."""
    manifest = reg.store.read_manifest(reg.project_id,run)
    if manifest['scenario_id']!=history.RUN or manifest['status']!='COMPLETED':
        raise ValueError('请选择已完成的连通单液相储量历史')
    report_ref, report = _document(reg,run,'diagnostics/history_result.json')
    storage = report.get('project_coupling',{}).get('water_storage',{})
    if storage.get('mode')!=coupling_options.CONNECTED_STORAGE:
        raise ValueError('该运行未启用连通单液相压力与储量输运')
    if report['run']!=run or report['plan']!=manifest['parameters']['source_run_id']:
        raise ValueError('历史、冻结计划和运行登记不相符')
    plan_ref, plan = _document(reg,report['plan'],'diagnostics/history_plan.json')
    if (plan['run']!=report['plan'] or plan['source_run_id']!=report['source_grid']
            or manifest['input_hashes'].get(f'results/{report["plan"]}/{plan_ref["path"]}')!=plan_ref['sha256']
            or plan['database_sha256']!=report['database_sha256']
            or database(plan['database_id'])[1]!=plan['database_sha256']):
        raise ValueError('冻结计划、化学网格或数据库摘要不一致')
    stages = report['stages']
    if [s['stage_index'] for s in stages] != list(range(manifest['completed_stage_index']+1)):
        raise ValueError('历史阶段与完成的检查点范围不相符')
    # Stage zero has no reaction checkpoint. Initial inventory also travels in stage one.
    checked = [_snapshot(reg,run,row,plan,storage) for row in stages if row['stage_index']>0]
    if not checked or not math.isclose(checked[-1]['time_s'],report['completed_time_s'],rel_tol=1e-12):
        raise ValueError('无法核对完成时刻及阶段检查点')
    previous = None
    intervals = []
    for row in checked:
        if previous is not None and row['duration_s']>0.:
            amounts = {key:value-previous['cumulative'][key] for key,value in row['cumulative'].items()}
            amounts['through_in_kg'] = amounts['boundary_in_kg']-amounts['reservoir_in_kg']
            amounts['through_out_kg'] = amounts['boundary_out_kg']-amounts['reservoir_out_kg']
            if row['feed'] is None and (amounts['boundary_in_kg']!=0. or amounts['boundary_out_kg']!=0.
                    or amounts['reservoir_in_kg']!=0. or amounts['reservoir_out_kg']!=0.):
                raise ValueError('封闭阶段的累计边界库存发生变化')
            intervals.append(dict(stage=row['stage'],start_s=previous['time_s'],end_s=row['time_s'],
                                  boundary='sealed' if row['feed'] is None else 'open',
                                  **amounts,water_change_kg=row['water_kg']-previous['water_kg'],
                                  capacity_change_m3=row['transport_volume_m3']-previous['transport_volume_m3']))
        previous = row
    return dict(run=run,plan=report['plan'],grid=report['source_grid'],report=report_ref,plan_artifact=plan_ref,
                storage=storage,scope=report.get('storage_scope'),parallel_chemistry=report.get('parallel_chemistry'),
                stages=checked,intervals=intervals)
