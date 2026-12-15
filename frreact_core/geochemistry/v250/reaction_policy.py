"""Represent declared physical reaction assumptions in project plans and templates."""
import json
from pathlib import Path
from project_results.locations import recorded_path
import re

from geochemistry.v200.simulation import registered_input
from project_results.store import sha256_file
from project_results.workflow import local_file

from . import g1_gas_properties, g1_qualification, phase_database


FIELD = 'reaction_policy'
G1_HOLD = 'G1 当前仅通过原网格代表性短窗验收。此配置可保存和预览，含气长期执行尚未接入。'


def normalize(chemistry):
    spec=chemistry.get(FIELD)
    if FIELD not in chemistry:
        return None
    if not isinstance(spec,dict) or set(spec)-{'reaction_mode','gas_treatment','qualification_run','accessible_inventory_sha256'}:
        raise ValueError('反应方案包含未支持的字段')
    mode, gas=spec.get('reaction_mode'),spec.get('gas_treatment')
    if mode not in ('E','PE','K') or gas not in ('G0','G1'):
        raise ValueError('分别选择反应模式（E／PE／K）和气相策略（G0／G1）')
    kinetics=bool(chemistry.get('kinetic_phases'))
    if (mode=='E')==kinetics:
        raise ValueError('E 使用有限库存平衡；PE 或 K 需明确声明有限速率相')
    if gas=='G0':
        if set(spec)!={'reaction_mode','gas_treatment'} or not chemistry.get('gas_screen'):
            raise ValueError('显式 G0 使用与数据库匹配的单液相气相筛查；移除 G1 专用来源字段')
    else:
        source=spec.get('qualification_run')
        if (not isinstance(source,str) or not re.fullmatch(r'analysis_\w{1,64}',source)
                or chemistry.get('database')!=phase_database.THERMODDEM or 'gas_screen' in chemistry):
            raise ValueError('G1 需使用 Thermoddem、已验收的含气资格来源及其可达库存')
        if 'accessible_inventory_sha256' in spec and (
                not isinstance(spec['accessible_inventory_sha256'],str)
                or not re.fullmatch(r'[0-9a-f]{64}',spec['accessible_inventory_sha256'])):
            raise ValueError('可达库存的 SHA-256 格式无效')
    return dict(spec)


def bind(reg, chemistry, native_shape, feedback):
    spec=normalize(chemistry)
    if spec is None or spec['gas_treatment']=='G0':
        return None
    reference=spec['qualification_run']
    qualification=reg.run(reference)
    if qualification['scientific_validation']==g1_gas_properties.INVALID_VALIDATION:
        raise ValueError(g1_gas_properties.REQUALIFY)
    if (qualification['scenario_id'],qualification['status'],qualification['scientific_validation'])!=(
            g1_qualification.SCENARIO,'COMPLETED','REPRESENTATIVE_WINDOW'):
        raise ValueError('G1 方案的来源必须是本项目已验收的含气短窗')
    _, config=registered_input(reg,reference,'diagnostics/g1_frozen_window.json')
    frozen=json.loads(config.read_bytes())
    overlay,_,_,_=g1_gas_properties.pr_overlay()
    g1_gas_properties.require_compatible(frozen,g1_gas_properties.fingerprint(overlay))
    if (frozen['geometry']!=reg.project_id or frozen['native_hydraulic_shape']!=list(native_shape)
            or frozen['transport_shape']!=[n//chemistry['factor'] for n in native_shape]
            or feedback['mode'] not in ('R0','RQ')):
        raise ValueError('当前 G1 资格只绑定原有物理域、化学格以及固定达西流路')
    sources=[(p,sha) for p,sha in frozen['data_sha256'].items()
             if Path(p).name=='access.npz']
    if len(sources)!=1:
        raise ValueError('含气资格配置缺少唯一可达矿物库存')
    path,digest=sources[0]
    reports=Path(__file__).resolve().parents[3]/'research/reports/flow_v2_5'
    if sha256_file(local_file(reports,recorded_path(path)))!=digest or spec.get('accessible_inventory_sha256',digest)!=digest:
        raise ValueError('可达矿物库存与含气资格来源的 SHA-256 不一致')
    grids=[(p,sha) for p,sha in frozen['data_sha256'].items()
           if Path(p).name=='initial_grid.npz']
    if len(grids)!=1:
        raise ValueError('含气资格配置缺少唯一原始反应网格')
    grid_path,grid_sha=grids[0]
    grid=Path(grid_path).resolve().relative_to(reg.root.resolve()).parts
    if (len(grid)!=4 or grid[0]!='results' or grid[2:]!=('fields','initial_grid.npz')
            or not qualification['source_run_id']):
        raise ValueError('含气资格的水力和反应网格须归属当前项目')
    artifact,_=registered_input(reg,grid[1],'fields/initial_grid.npz')
    if artifact['sha256']!=grid_sha:
        raise ValueError('反应网格与 G1 资格的冻结内容不一致')
    chemistry[FIELD]=spec|{'accessible_inventory_sha256':digest}
    return (qualification['source_run_id'],grid[1])


def launch_hold(chemistry, *, local_material=False):
    if phase_database.dissolution_only(chemistry) and not local_material:
        return '仅溶解库存随反应模板保存。55R R4-E19 实算请在第 9 页选用 A0-B · R4-E19 原生 G1 事件。'
    if chemistry.get(FIELD,{}).get('gas_treatment')=='G1':
        return G1_HOLD
