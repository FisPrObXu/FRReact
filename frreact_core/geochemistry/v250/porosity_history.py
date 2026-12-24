"""Reconstruct the porosity reference points of a completed reactive history."""

import json
import math

import numpy as np

from geochemistry.v200.simulation import registered_input

from . import history


def _json(reg, run, name):
    ref, path = registered_input(reg, run, name)
    return ref, json.loads(path.read_bytes())


def _same(value, archived, context, *, atol=0.):
    if not np.allclose(value, archived, rtol=2e-11, atol=atol):
        raise ValueError('孔隙预算与归档记录不一致：'+context)


def _bounds(grid, archive, molar_volume):
    cell_bulk = archive['bulk_m3'].ravel()
    inactive = archive.get('inaccessible_stock_mol')
    dry_inventory = inactive.sum(axis=0) if inactive is not None else np.zeros(molar_volume.size)
    unresolved = float(np.asarray(archive.get('unresolved_pore_capacity_m3',0.)).sum())
    if (np.any(~np.isfinite(cell_bulk) | (cell_bulk <= 0.))
            or np.any(~np.isfinite(dry_inventory) | (dry_inventory < 0.))
            or not math.isfinite(unresolved) or unresolved < 0.):
        raise ValueError('化学格岩石或未解析孔容量字段无效')
    bulk = float(cell_bulk.sum() + dry_inventory @ molar_volume + unresolved)
    coords = grid['native_coordinates']
    if coords['length_unit'] != 'm':
        raise ValueError('原生网格坐标必须使用 m')
    _same(bulk,math.prod(coords['shape_zyx'])*math.prod(coords['spacing']),'原生域总体积')
    return cell_bulk,dry_inventory,unresolved,bulk


def _capacity(stock, cell_bulk, dry_inventory, unresolved, bulk, molar_volume):
    if stock.shape != (cell_bulk.size,molar_volume.size) or not np.isfinite(stock).all():
        raise ValueError('矿相库存数组与归档物相或水域数量不一致')
    pore = cell_bulk-stock @ molar_volume
    solid = float((stock.sum(axis=0) + dry_inventory) @ molar_volume)
    pore_volume = float(pore.sum()+unresolved)
    _same(pore_volume+solid,bulk,'固体和总孔容量闭合')
    return pore,pore_volume,solid


def _stage(reg, run, row, context, grid_field, plan_names, *, initial=False):
    index = row['stage_index']
    cell_bulk,dry_inventory,_,bulk,_ = context
    prefix = f'fields/stage-{index:02d}'
    saved_ref = None
    if initial:
        stock = grid_field['stock_mol']
        capacity = float(grid_field['water_m3'].sum())
    else:
        ledger_ref,saved = _json(reg,run,f'{prefix}/ledger.json')
        if saved != row:
            raise ValueError(f'阶段 {index} 的独立账本与汇总记录不一致')
        saved_ref, path = registered_input(reg,run,f'{prefix}/state.npz')
        with np.load(path,allow_pickle=False) as data:
            stock = data['stock_mol']
            measured_pore = data['pore_capacity_m3']
            if 'water_volume_m3' in data:
                capacity = float(data['water_volume_m3'].sum())
            else:
                capacity = row.get('fixed_transport_water_m3')
    pore,pore_total,solid = _capacity(stock,*context)
    if not initial:
        _same(pore,measured_pore,'阶段逐格孔容量',atol=1e-12*float(cell_bulk.max()))
    phi = pore_total/bulk
    ledger_stock = {entry['phase']:entry['mol'] for entry in row['phases']}
    if ledger_stock.keys()!=set(plan_names):
        raise ValueError('阶段库存的矿相集合与化学格不符')
    _same(stock.sum(axis=0)+dry_inventory,[ledger_stock[name] for name in plan_names],
          '阶段矿相库存',atol=1e-21)
    if row.get('model_mean_porosity') is not None:
        _same(phi,row['model_mean_porosity'],'阶段域平均孔隙率',atol=1e-13)
    if row.get('water_capacity_model_m3') is not None:
        _same(pore_total,row['water_capacity_model_m3'],'阶段孔容量')
    if capacity is not None and row.get('transport_water_m3') is not None:
        _same(capacity,row['transport_water_m3'],'阶段实际输运水容量')
    result = dict(stage=index,name=row['stage'],time_s=row['time_s'],feed=row['feed'],
           phi=phi,pore_capacity_m3=pore_total,solid_volume_m3=solid,
           transport_water_m3=capacity,aqueous_water_kg=row.get('aqueous_water_kg'))
    if saved_ref:
        result.update(ledger=ledger_ref,state=saved_ref)
    return result


def read(reg, run):
    manifest = reg.store.read_manifest(reg.project_id,run)
    if manifest['scenario_id']!=history.RUN or manifest['status']!='COMPLETED':
        raise ValueError('请选择已完成且有阶段库存的反应历史')
    report_ref, report = _json(reg,run,'diagnostics/history_result.json')
    plan_run, grid_run = report['plan'], report['source_grid']
    if (report['run']!=run or manifest['parameters']['source_run_id']!=plan_run
            or manifest['parameters']['source_grid_run_id']!=grid_run):
        raise ValueError('运行登记、历史计划和化学格不一致')
    plan_ref, plan = _json(reg,plan_run,'diagnostics/history_plan.json')
    grid_ref, grid = _json(reg,grid_run,'diagnostics/initial_grid.json')
    field_ref, path = registered_input(reg,grid_run,'fields/initial_grid.npz')
    for owner, ref in ((plan_run,plan_ref),(grid_run,grid_ref),(grid_run,field_ref)):
        if manifest['input_hashes'].get(f'results/{owner}/{ref["path"]}') != ref['sha256']:
            raise ValueError('历史引用的初态网格或计划摘要未能核对')
    if plan['source_run_id']!=grid_run or grid['run']!=grid_run or grid['project']!=reg.project_id:
        raise ValueError('阶段化学网格的项目或输入身份不一致')
    with np.load(path,allow_pickle=False) as data:
        fields = {key:data[key] for key in ('phase_names','bulk_m3','stock_mol','water_m3')}
        for key in ('hydraulic_capacity_m3','inaccessible_stock_mol','unresolved_pore_capacity_m3'):
            if key in data:
                fields[key] = data[key]
    names = tuple(fields['phase_names'])
    molar = np.array([plan['phase_molar_volume_cm3_mol'][p] for p in names])*1e-6
    if len(names)!=len(set(names)) or np.any(~np.isfinite(molar) | (molar<=0.)):
        raise ValueError('冻结计划中矿相摩尔体积不完整')
    geometry = _bounds(grid,fields,molar)
    initial_water = float(fields['water_m3'].sum())
    volume = geometry[-1]
    if grid.get('pore_capacity_m3') is not None:
        _same(initial_water,grid['pore_capacity_m3'],'初始输运容量')
    hydraulic_phi = grid.get('phi_hydraulic_initial')
    hydraulic_source = 'grid_metadata' if hydraulic_phi is not None else None
    if 'hydraulic_capacity_m3' in fields:
        from_field = float(fields['hydraulic_capacity_m3'].sum())/volume
        if hydraulic_phi is not None:
            _same(from_field,hydraulic_phi,'水力初态')
        hydraulic_phi = from_field
        hydraulic_source = 'grid_field'
    stage_rows = report['stages']
    if ([row['stage_index'] for row in stage_rows]!=list(range(manifest['completed_stage_index']+1))
            or stage_rows[0]['time_s']!=0. or stage_rows[0]['stage']!='Before equilibration'):
        raise ValueError('缺少阶段零或已提交检查点不完整')
    rows = [_stage(reg,run,row,(*geometry,molar),fields,names,initial=i==0)
            for i,row in enumerate(stage_rows)]
    inventory = rows[0]['phi']
    if grid.get('phi_inventory_initial') is not None:
        _same(inventory,grid['phi_inventory_initial'],'库存初态',atol=1e-13)
    equilibrated = next((row for row in rows if row['time_s']==0. and row['name']=='After equilibration'),None)
    phi_eq = equilibrated['phi'] if equilibrated else None
    final = rows[-1]['phi']
    for index,row in enumerate(rows):
        row['change_since_previous'] = row['phi']-rows[index-1]['phi'] if index else None
        row['change_since_equilibration'] = (
            row['phi']-phi_eq if equilibrated is not None and index>=equilibrated['stage'] else None)
    return dict(run=run,grid=grid_run,plan=plan_run,report=report_ref,grid_metadata=grid_ref,grid_field=field_ref,
                bulk_volume_m3=volume,unresolved_pore_capacity_m3=geometry[2],
                phi_hydraulic_initial=hydraulic_phi,hydraulic_source=hydraulic_source,
                phi_inventory_initial=inventory,phi_equilibrated_initial=phi_eq,phi_final=final,
                phi_storage_initial=initial_water/volume,
                delta_equilibration=phi_eq-inventory if phi_eq is not None else None,
                delta_after_equilibration=final-phi_eq if phi_eq is not None else None,
                delta_final_minus_inventory=final-inventory,stages=rows)
