"""Audit heat transfers and the temperature handed to the native reaction solver."""

import json

import numpy as np

from geochemistry.v200.simulation import registered_input
from project_results.workflow import local_file
from . import history, project_pipeline, spatial_heat


def _source(reg, record, owner, name):
    ref, path = registered_input(reg, owner, name)
    if record['input_hashes'].get(f'results/{owner}/{name}') != ref['sha256']:
        raise ValueError('热历史的冻结输入摘要不符')
    return ref, path


def _numerical_match(actual, expected, label, *, rtol=2e-12, atol=1e-12):
    if not np.allclose(actual, expected, rtol=rtol, atol=atol):
        raise ValueError(f'热历史无法独立核对 {label}')


def _heat_geometry(grid, metadata, phase_volumes_cm3_mol):
    with np.load(grid, allow_pickle=False) as source:
        shape = tuple(metadata['shape_zyx'])
        spacing = np.asarray(metadata['native_coordinates']['spacing'][::-1])*metadata['factor']
        reactors = source['bulk_m3'].size
        mapping = None
        immobile_water = None
        if 'regional_cell' in source:
            mapping = source['regional_cell']
            factor = metadata['factor']
            native_water = source['native_unresolved_porosity']
            axes = tuple(size for n in shape for size in (n, factor))
            immobile_water = native_water.reshape(axes).sum(axis=(1, 3, 5)).ravel()
            immobile_water *= float(np.prod(spacing/factor))
            cells = int(np.prod(shape))
            if (mapping.shape != (reactors,) or not np.issubdtype(mapping.dtype, np.integer)
                    or np.any((mapping < 0) | (mapping >= cells))):
                raise ValueError('热格映射与冻结水域不符')
            volumes = np.array([phase_volumes_cm3_mol[name] for name in source['phase_names']])*1e-6
            dry_solid = source['inaccessible_stock_mol'] @ volumes
            wet_bulk = np.bincount(mapping, weights=source['regional_bulk_m3'], minlength=cells)
            bulk = wet_bulk + dry_solid + immobile_water
            # Wall-owned rock can cross a coarse-cell face; the domain volume stays fixed.
            _numerical_match(bulk.sum(), cells*np.prod(spacing), '区域热格总体积', atol=0.)
        else:
            bulk = source['bulk_m3'].ravel()
        if bulk.size != np.prod(shape) or np.any(~np.isfinite(bulk) | (bulk <= 0)):
            raise ValueError('热格与冻结化学网格体积不符')
    return shape, spacing, reactors, bulk, mapping, immobile_water


def _capacity_from_water(state, settings, bulk, mapping, immobile_water, density):
    if 'water_kg' not in state:
        return None
    liquid_volume = state['water_volume_m3']
    liquid_mass = state['water_kg']
    if mapping is not None:
        liquid_volume = np.bincount(mapping, weights=liquid_volume, minlength=bulk.size) + immobile_water
        liquid_mass = np.bincount(mapping, weights=liquid_mass, minlength=bulk.size) + density*immobile_water
    if (np.any(~np.isfinite(liquid_volume) | (liquid_volume < 0) | (liquid_volume > bulk*(1+2e-12)))
            or np.any(~np.isfinite(liquid_mass) | (liquid_mass < 0))):
        raise ValueError('归档水容量不能重建该热格')
    solid = np.maximum(0., bulk-liquid_volume)
    return settings['fluid_heat_capacity_J_kg_K']*liquid_mass + settings['rock_heat_capacity_J_m3_K']*solid


def _changes(values):
    return {name: dict(in_J=float(pair[0]), out_J=float(pair[1]), net_J=float(pair[0]-pair[1]))
            for name, pair in zip(spatial_heat.CHANNELS, values, strict=True)}


def read(reg, run):
    record = reg.store.read_manifest(reg.project_id, run)
    if record['scenario_id'] != history.RUN or record['status'] != 'COMPLETED':
        raise ValueError('请选择已完成的空间传热历史')

    owner = reg.store.run_dir(reg.project_id, run)
    registered = {row['path']: row for row in reg.run(run)['artifacts']}

    def result(name):
        ref = registered.get(name)
        if ref is None:
            raise ValueError(f'热历史缺少已登记的输出 {name}')
        path = local_file(owner, name)
        reg.verify(path, ref)
        return ref, path

    report_ref, path = result('diagnostics/history_result.json')
    report = json.loads(path.read_bytes())
    heat = report.get('spatial_heat')
    if not heat:
        raise ValueError('该历史采用给定的反应温度，没有独立空间热场账本')
    if report['run'] != run or report['source_grid'] != record['parameters']['source_grid_run_id']:
        raise ValueError('热历史的运行或化学网格身份不符')
    plan_run, cfg_run = report['plan'], record['parameters']['project_pipeline_job']
    plan_ref, path = _source(reg, record, plan_run, 'diagnostics/history_plan.json')
    plan = json.loads(path.read_bytes())
    binding = plan['configured']['project_coupling']
    if (plan_run != record['parameters']['source_run_id'] or binding['job'] != cfg_run
            or plan['source_run_id'] != report['source_grid']):
        raise ValueError('热历史的冻结计划、工程与网格身份不符')
    config_ref, path = _source(reg, record, cfg_run, 'diagnostics/project_configuration.json')
    config = json.loads(path.read_bytes())
    if (project_pipeline.identity(config) != binding['configuration_sha256']
            or config.get('thermal') != heat['parameters']):
        raise ValueError('热物性与工程冻结配置不符')
    settings = heat['parameters']
    density = config['hydraulics']['density_kg_m3']
    grid_run = report['source_grid']
    grid_ref, grid_path = _source(reg, record, grid_run, 'fields/initial_grid.npz')
    _, path = _source(reg, record, grid_run, 'diagnostics/initial_grid.json')
    geometry = _heat_geometry(grid_path, json.loads(path.read_bytes()),
                              plan['phase_molar_volume_cm3_mol'])
    shape, spacing, reactors, bulk, mapping, immobile_water = geometry

    rows = report['stages']
    if [row['stage_index'] for row in rows] != list(range(record['completed_stage_index']+1)):
        raise ValueError('热历史阶段编号不连续')
    output = []
    previous_exchange = np.zeros((len(spatial_heat.CHANNELS), 2))
    previous_energy = initial_energy = None
    for row in rows:
        index = row['stage_index']
        folder = f'fields/stage-{index:02d}'
        state_ref, path = result(f'{folder}/state.npz')
        ledger_ref = None
        if index:
            ledger_ref, ledger = result(f'{folder}/ledger.json')
            if json.loads(ledger.read_bytes()) != row:
                raise ValueError('独立阶段热账本与汇总记录不符')
        with np.load(path, allow_pickle=False) as state:
            energy = state['thermal_energy_J']
            temp = state['thermal_temperature_C']
            exchange = state['thermal_exchange_J']
            if (energy.shape != temp.shape or temp.shape != bulk.shape
                    or np.any(~np.isfinite(temp) | (temp <= -273.15))
                    or np.any(~np.isfinite(energy) | (energy <= 0))
                    or exchange.shape != previous_exchange.shape
                    or np.any(~np.isfinite(exchange) | (exchange < previous_exchange))):
                raise ValueError(f'阶段 {index} 的热状态或累积边界账本无效')
            capacity = energy/(temp+273.15)
            reconstructed = _capacity_from_water(state, settings, bulk, mapping, immobile_water, density)
            if mapping is not None:
                if (tuple(state['thermal_shape_zyx']) != shape
                        or not np.array_equal(state['thermal_region_cell'], mapping)):
                    raise ValueError('阶段热格的区域索引已经改变')
                _numerical_match(state['thermal_spacing_zyx_m'], spacing, '热格间距', atol=0.)
                _numerical_match(state['thermal_capacity_J_K'], capacity, '热格热容', atol=0.)
            if reconstructed is not None:
                _numerical_match(reconstructed, capacity, '水和固体独立重建的热容', rtol=5e-11, atol=0.)
            domain = float(energy.sum())
            initial = float(state['thermal_initial_energy_J'])
            if initial_energy is None:
                initial_energy = initial
                _numerical_match(domain, initial, '初始显热')
            _numerical_match(initial, initial_energy, '连续继承的初始显热')
            increments = exchange-previous_exchange
            residual = domain-initial-float(exchange[:, 0].sum())+float(exchange[:, 1].sum())
            budget = row['thermal_ledger']
            _numerical_match(initial, budget['initial_energy_J'], '初始显热')
            _numerical_match(domain, budget['domain_energy_J'], '域内显热')
            _numerical_match(residual, budget['residual_J'], '累计残差')
            archive_exchange = [[budget['boundary_J'][name][key] for key in ('in_J', 'out_J')]
                                for name in spatial_heat.CHANNELS]
            _numerical_match(exchange, archive_exchange, '累计边界热量')
            temperatures = [float(temp.min()), float(temp.max())]
            weighted = float(np.average(temp, weights=capacity))
            _numerical_match([*temperatures, weighted], [budget['temperature_min_C'],
                budget['temperature_max_C'], budget['temperature_capacity_weighted_C']], '域内温度')
            phase = row['native_temperature_range_C']
            reaction = None
            if phase is not None:
                declared = state['thermal_reaction_input_C']
                actual = state['native_extra'][:, 1]
                if declared.shape != (reactors,) or actual.shape != declared.shape:
                    raise ValueError('反应温度与冻结反应器索引不符')
                _numerical_match(actual, declared, 'PhreeqcRM 本地实际温度', rtol=0., atol=1e-10)
                _numerical_match([actual.min(), actual.max()], phase, '反应器输出温度范围')
                reaction = dict(temperature_C=phase, max_abs_input_difference_C=float(np.max(abs(actual-declared))))
            if index and row['feed'] is None:
                _numerical_match(increments[:2], np.zeros((2, 2)), '封闭阶段无边界携热', rtol=0., atol=1e-14)
            delta = 0. if previous_energy is None else domain-previous_energy
            step_residual = delta-float(increments[:, 0].sum())+float(increments[:, 1].sum())
            limit = 2e-9*max(initial, float(exchange.sum()), 1e-12)
            if abs(residual) > limit or abs(step_residual) > limit:
                raise ValueError('显热收支超过已登记精度')
            output.append(dict(stage=index, name=row['stage'], time_s=row['time_s'], feed=row['feed'],
                               event_temperature_C=row['temperature_C'], field_temperature_C=temperatures,
                               weighted_temperature_C=weighted, reaction=reaction, domain_energy_J=domain,
                               stage_energy_change_J=delta, boundary_increment_J=_changes(increments),
                               step_residual_J=step_residual, cumulative_residual_J=residual,
                               independent_capacity_check=reconstructed is not None,
                               state=state_ref, ledger=ledger_ref))
            previous_energy = domain
            previous_exchange = exchange

    return dict(run=run, plan=plan_run, grid=grid_run, config_run=cfg_run,
                grid_shape_zyx=shape, grid_spacing_zyx_m=spacing.tolist(), reactors=reactors,
                regional_mapping=mapping is not None, parameters=settings, stages=output,
                thermal_volume_over_geometric_cell=[float(bulk.min()/np.prod(spacing)),
                                                    float(bulk.max()/np.prod(spacing))],
                heat_model={key:val for key,val in heat.items() if key!='parameters'},
                source={'history':report_ref, 'plan':plan_ref, 'grid':grid_ref, 'configuration':config_ref})
