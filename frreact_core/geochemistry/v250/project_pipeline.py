"""Project-owned inputs and content-addressed stages for the v2.5 workbench."""
import json
import math
import os
from hashlib import sha256
from itertools import islice
from pathlib import Path
import subprocess
import sys

import numpy as np

from geochemistry.rc3.fluids import database, master_species, solution_block
from geochemistry.rc3.runtime import engine_sha256
from geochemistry.v200.simulation import registered_input
from geochemistry.v200.structure import load_layer
from project_results.store import _path_lock, _write_json, sha256_file
from project_results.workflow import WorkflowRegistry
from . import cadence as clock, class_hydraulics, class_material, coupling_options, directed_faces, finite_phase_model, history, mineral_basis, native_flow_axes, openlb_transport, petsc_controls, phase_database, reaction_policy, regional_pipeline, regional_petsc

ROOT = history.PHASE2.parents[1]
APP = Path(__file__).resolve().parents[2]
HYD = APP / 'hydraulics'
CONFIG = 'v250/project_pipeline.json'
_CYCLE_BOUNDARY_ONLY_HISTORY_SHA256 = 'cf4bf88fa4f061b229921425612b5ecfb333ecee6e01db3c92386c5087c06bc9'
_FIXED_FIELD_EXCHANGE_HISTORY_SHA256 = 'e34481b3c7a00ec5960034e8c79ed4ad9fb3ee8ea63ecdb7fe009500dfb1bdbe'
FLOW = 'v250_petsc_project_flow'
JOB = 'v250_project_pipeline'
REVIEW = 'diagnostics/project_flow.json'
SCHEMA = 'frlbm.project_pipeline/1'
EXECUTION = 'template_execution_snapshot.json'
ARCHIVES = Path(__file__).with_name('project_flow_attestations.json')
STAGES = ('hydraulics', 'chemgrid', 'reactions')
_DEFAULT_PETSC_CONTROLS_CODE = '3e5d32d3037f08d68e94f4a541e2a8a8ee9e188975e718e76a096bb4eda58096'
_PETSC_DEFAULT_COMPATIBILITY = {
    'darcy_petsc.py': ('292e7bdf320f1d8e4a4ddd03320a691c94760506d0cb813d78457528147600cc',
                       '40895b4de9e7b0bf0b076bde4e5a8807e05039ec9d2f0d2201dc20c58318609e'),
    'feedback_cycle.py': ('d6398f42578ba8f30986cc7cbd9871301d0af8a4b732cf5510a113b9f2cffe15',
                          'a9dd35786dcc5b47d3d8e16981d63b029214eb12e73147dc9413e3641274d08f'),
    'fine_feedback.py': ('6ba5b4e5fec916b1bc55b010cfee81134b28dffdbf6b889ce0da1321a9dcb534',
                         '0da4739769dc00d3f5c418077c4111265e2a47568464582177168275285ffa65'),
}


def uses_coupled_config(config):
    feedback=config['feedback']
    return (feedback['mode'] in (coupling_options.FINE,coupling_options.CLASS_MATERIAL) or 'water_storage' in feedback or 'thermal' in config
            or coupling_options.fixed_exchange_enabled(feedback)
            or finite_phase_model.configured(config.get('chemistry',{}))
            or config.get('chemistry',{}).get('database')==phase_database.THERMODDEM)


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def native_petsc_input(hydraulics):
    options=({'petsc_controls':hydraulics['petsc_controls']} if 'petsc_controls' in hydraulics else {})
    axis=hydraulics.get('axis','x')
    return options if axis=='x' else options | {'axis':axis}


def hydraulic_identity(hydraulics):
    # Retain archive identities when the controls are unchanged defaults.
    if hydraulics['backend']!='petsc':
        return hydraulics
    controls=hydraulics.get('petsc_controls',petsc_controls.DEFAULTS)
    if (controls==petsc_controls.DEFAULTS
            and sha256_file(Path(petsc_controls.__file__))==_DEFAULT_PETSC_CONTROLS_CODE):
        return {key:value for key,value in hydraulics.items() if key!='petsc_controls'}
    return hydraulics | {'petsc_controls':controls}


def _compatible_petsc_fingerprint(name, digest, hydraulics):
    current, previous = _PETSC_DEFAULT_COMPATIBILITY[name]
    if (digest == current and 'petsc_controls' not in hydraulic_identity(hydraulics)
            and sha256_file(Path(petsc_controls.__file__)) == _DEFAULT_PETSC_CONTROLS_CODE):
        return previous
    return digest


def native_petsc_fingerprint(hydraulics):
    digest = sha256_file(HYD/'darcy_petsc.py')
    # The relocation changed only the CLI default project path and its documentation.
    if digest == 'd3edd9d3ee6b55d828a7360f5f58a3df524c564643d8f39c63947985026374f0':
        digest = 'ceb1b6f8bf649699484cd58981364da5160c9681d33629cbc80525ddc5dc6400'
    if hydraulics.get('axis','x')!='x':
        return identity(dict(native=digest, axes=sha256_file(Path(native_flow_axes.__file__)),
                             controls=sha256_file(Path(petsc_controls.__file__))))
    digest=native_flow_axes.prior_x_code('darcy_petsc.py',digest)
    if 'petsc_controls' in hydraulic_identity(hydraulics):
        return identity(dict(native=digest, controls=sha256_file(Path(petsc_controls.__file__))))
    return _compatible_petsc_fingerprint('darcy_petsc.py',digest,hydraulics)


def labels(reg, layer):
    if layer not in ('phase', 'hydraulic'):
        raise ValueError('请选择 A 包中的结构类别或水力类别标签')
    ref, raw = load_layer(reg, layer)
    if raw.dtype.kind != 'u' or raw.dtype.itemsize not in (1,2,4,8):
        raise ValueError('类别必须使用已登记的无符号整数原始 ID')
    return ref, raw


def production_fluids():
    """Declared production-database endmembers for new projects.

    Thermoddem V1.10 is the single production database. The native aqueous model converges on the
    declared pH-adjusted branches, so the heated-seawater endmember is declared at pH 5.8 (280 C) and
    the magmatically influenced endmember at pH 3.5 (300 C). These recipes are the defaults for new
    projects; archived runs keep their own frozen recipes.
    """
    base = dict(database_id=phase_database.THERMODDEM, absolute_pressure_Pa=history.FIXED_PRESSURE,
                solution_units='mol/L', density_kg_L=1., charge_balance_component='Cl')
    return {
        'A': dict(base, recipe_id='A', temperature_C=280., pH=5.8, pe=4.,
                  analytical_component_totals={'Na':.485,'K':.0102,'Ca':.0105,'Mg':.054,
                                               'Cl':.5654,'S':.0282,'C':.0024},
                  source='production Thermoddem V1.10 heated-seawater endmember, declared pH 5.8 branch '
                         '(batch_SW_thermoddem_280C.json)'),
        'B': dict(base, recipe_id='B', temperature_C=300., pH=3.5, pe=4.,
                  analytical_component_totals={'Na':.5,'Mg':.001,'Ca':.02,'K':.03,'Cl':.6,
                                               'S':.005,'Fe':.004,'Mn':.0004,'Si':.002,'Al':.0002},
                  source='production Thermoddem V1.10 magmatic endmember, declared pH 3.5 branch '
                         '(batch_MH_thermoddem_300C.json)'),
    }


def default_config(reg, layer):
    ref, raw = labels(reg, layer)
    _, mask = load_layer(reg, 'roi')
    ids = np.unique(raw[mask != 0])
    profiles = json.loads((history.PHASE2/'inventory/protolith_inventory.json').read_text())[0]
    analogue = {r['mineral']:r['vol_cm3_per_100g'] for r in profiles['inventory']}
    analogue['K-Feldspar'] = analogue.pop('Microcline')
    analogue['Clinochlore-7A'] = analogue.pop('Clinochlore')
    total = sum(analogue.values())
    fractions = {p:v/total for p,v in analogue.items()}
    material = {str(int(cid)):{'phi':None, 'K_m2':None, 'role':'待声明',
                             'solid_volume_fractions':fractions.copy()} for cid in ids}
    useful = [(size,reg.shape[0]//size) for size in (25,20,12,10,8,6,5,4,3)
              if all(n == reg.shape[0] and n%size == 0 for n in reg.shape)]
    factor = useful[0][1] if useful else 1
    fluids = production_fluids()
    from .compute_modes import local_capacity
    capacity=local_capacity()['cpus']
    return dict(schema=SCHEMA, layer=layer, classification_version=ref['sha256'],
                inventory_source=profiles['label']+' conditional solid-volume analogy',
                classes=material, hydraulics=dict(backend='petsc', axis='x', boundary='fixed_head_closed_sides',
                    delta_p_Pa=1e4, absolute_pressure_Pa=19e6, viscosity_Pa_s=.001, density_kg_m3=1000., rtol=1e-10,
                    petsc_controls=dict(petsc_controls.DEFAULTS)),
                chemistry=dict(factor=factor, database=phase_database.THERMODDEM, fluids=fluids,
                    initial_fluid='A',
                    equilibrium_phases=list(history.PRESERVED_STOCK_REACTIVE), updates_per_event=1,
                    shared_face_transport=directed_faces.DIRECTED, events=[dict(name='活动段', feed='A', temperature_C=280., duration_s=1.)]),
                feedback=dict(mode='R0', rq_factor=1.), resources=dict(ranks=min(capacity,max(1,reg.shape[2]//2)), workers=capacity))


def positive(value, minimum=0., maximum=math.inf):
    if type(value) not in (float,int) or not math.isfinite(value) or not minimum < value <= maximum:
        raise ValueError(f'参数应为有限数值且位于 ({minimum}, {maximum}]')
    return float(value)


def class_inventory_sources(cfg):
    return {key: row.get('inventory_source',cfg['inventory_source']) for key,row in cfg['classes'].items()}


def validate(reg, config, *, max_chemistry_side=75):
    cfg = json.loads(json.dumps(config, allow_nan=False))
    if cfg['schema'] != SCHEMA:
        raise ValueError('不支持的项目配置版本')
    ref, raw = labels(reg, cfg['layer'])
    mask_ref, mask = load_layer(reg, 'roi')
    if cfg['classification_version'] != ref['sha256']:
        raise ValueError('分类已变更，请读取新类别后重新声明物性')
    shape = reg.shape
    regional='regional_transport' in cfg['chemistry']
    if not regional:
        if len(set(shape)) != 1 or shape[0] < 4 or not np.all(mask):
            raise ValueError('当前 PETSc 耦合入口需要完整掩膜的原生立方 ROI')
        if min(reg.spacing) != max(reg.spacing):
            raise ValueError('当前 PETSc 耦合入口需要各向同性体素尺寸')
    materials = cfg['classes']
    if set(materials) != {str(int(v)) for v in np.unique(raw)}:
        raise ValueError('必须给每个原生类别 ID 单独声明参数')
    vm = mineral_basis.for_config(cfg)
    class_material.validate(cfg,vm)
    if 'charge_policy' in cfg.get('class_model', {}):
        from .charge_policy import VERSION
        if cfg['class_model']['charge_policy'] != VERSION:
            raise ValueError('未知的逐类材料电荷策略版本')
    material_model='class_model' in cfg
    if material_model != (cfg['feedback']['mode']==coupling_options.CLASS_MATERIAL):
        raise ValueError('逐类别模型与反馈方式须一起选择')
    if material_model and regional:
        raise ValueError('逐类别分配采用每个连通化学格一个反应器')
    if not material_model and cfg['chemistry'].get('phase_profile')=='declared':
        raise ValueError('自定义矿物轴须绑定逐类别配置')
    for row in materials.values():
        phi = row['phi']
        if type(phi) not in (int,float) or not math.isfinite(phi) or not 0 <= phi <= 1:
            raise ValueError('每类 φ 必须介于 0 和 1')
        row['phi'] = float(phi)
        storage_phi=row.get('storage_phi',phi)
        if type(storage_phi) not in (float,int) or not math.isfinite(storage_phi) or not 0<=storage_phi<=1:
            raise ValueError('各类反应储量孔隙率需介于 0 和 1')
        if 'storage_phi' in row:
            row['storage_phi']=float(storage_phi)
        if regional and row.get('transport_active') is False and type(row['K_m2']) in (int,float) and row['K_m2']==0.:
            row['K_m2']=0.
        else:
            row['K_m2'] = positive(row['K_m2'], maximum=1.)
        if not isinstance(row['role'],str) or not row['role'].strip():
            raise ValueError('每类需要独立的物理角色或不确定性说明')
        if 'inventory_source' in row:
            source = row['inventory_source']
            if not isinstance(source,str) or not source.strip():
                raise ValueError('类别库存来源须为非空文本')
            row['inventory_source']=source.strip()
        fractions = row['solid_volume_fractions']
        if set(fractions)-set(vm):
            raise ValueError('存在未登记摩尔体积的矿相')
        for name, value in fractions.items():
            if type(value) not in (int,float) or not 0 <= value <= 1:
                raise ValueError(f'固体体积分数无效 {name}')
        if class_material.porosities(row)[1] < 1 and not math.isclose(sum(fractions.values()),1.,rel_tol=0.,abs_tol=1e-12):
            raise ValueError('含固体类别各矿相体积分数之和必须为 1')
    if not isinstance(cfg['inventory_source'],str) or not cfg['inventory_source'].strip():
        raise ValueError('填写库存组成来源与不确定性')
    hydro = cfg['hydraulics']
    openlb=hydro['backend']==openlb_transport.BACKEND
    backends=(regional_pipeline.BACKEND,openlb_transport.BACKEND,'petsc') if regional else ('petsc',)
    allowed_axes=('x',) if openlb else ('x','y','z')
    if hydro['backend'] not in backends or hydro['axis'] not in allowed_axes or hydro['boundary']!='fixed_head_closed_sides':
        raise ValueError('后端、压差轴或边界与水域设置不符。Darcy 使用两端定压和四侧无流，已登记 OpenLB 使用 X。')
    if regional and hydro['backend']!='petsc' and hydro['rtol']!=1e-10:
        raise ValueError('独立水域入口的 rtol 保持默认值。此字段仅在 PETSc 模式生效。')
    if 'petsc_controls' in hydro:
        if hydro['backend'] != 'petsc':
            raise ValueError('PETSc 数值设置只用于原生 PETSc 后端')
        hydro['petsc_controls'] = petsc_controls.normalize(hydro['petsc_controls'])
    if not openlb:
        cfg.pop('openlb_flow_run',None)
    for key in ('delta_p_Pa','absolute_pressure_Pa','viscosity_Pa_s','density_kg_m3'):
        hydro[key] = positive(hydro[key])
    hydro['rtol'] = positive(hydro['rtol'],maximum=1e-7)
    chem = cfg['chemistry']
    face_method=chem.get(directed_faces.OPTION,directed_faces.NET)
    if face_method not in (directed_faces.NET,directed_faces.DIRECTED):
        raise ValueError('请选择共用格的有向双流量或历史净流量对流方式')
    directed=face_method==directed_faces.DIRECTED and not regional
    if not directed:
        chem.pop(directed_faces.OPTION,None)
    coordinate=reg.coordinates()
    if regional:
        chem['regional_transport']=regional_pipeline.normalize(chem['regional_transport'])
        if openlb:
            bounds=cfg.get('regional_bounds_zyx',[[0,n] for n in reg.shape])
        else:
            bounds,coordinate=regional_pipeline.window(reg,cfg,raw,mask)
        shape=tuple(coordinate['shape_zyx'])
    factor = chem['factor']
    if (type(factor) is not int or factor < 1
            or any(n%factor or not 2<=n//factor<=max_chemistry_side for n in shape)):
        raise ValueError(f'化学网格必须完整细分原生域，当前支持每边 2 至 {max_chemistry_side} 格')
    if chem['database'] not in phase_database.SUPPORTED:
        raise ValueError('选择已登记的 LLNL 或 Thermoddem 数据库')
    thermoddem=chem['database']==phase_database.THERMODDEM
    if thermoddem:
        phase_database.aliases(chem['database'],vm)
    db, db_hash = database(chem['database'])
    masters = master_species(db)
    recipes = chem['fluids']
    if (not 1 <= len(recipes) <= 16 or chem['initial_fluid'] not in recipes):
        raise ValueError('登记初始流体与 1 至 16 个端元')
    for name, recipe in recipes.items():
        if not name or len(name)>80 or recipe['recipe_id']!=name or recipe['database_id']!=chem['database']:
            raise ValueError('端元与数据库标识必须和项目配置一致')
        solution_block(recipe,1,masters)
        if regional:
            # Browser JSON writes 1 and Python may write 1.0. Native solution
            # setup treats them identically, so keep the input fingerprint stable.
            for key in ('temperature_C','absolute_pressure_Pa','pH','pe','density_kg_L',
                        'DIC_mol_L','alkalinity_eq_L'):
                if type(recipe.get(key)) in (int,float):
                    recipe[key]=float(recipe[key])
            recipe['analytical_component_totals']={
                key:float(value) for key,value in recipe['analytical_component_totals'].items()}
    phases = chem['equilibrium_phases']
    if (not isinstance(phases,list) or not phases or len(set(phases)) != len(phases) or set(phases)-set(vm)):
        raise ValueError('选择已登记的有限平衡相集合')
    if type(chem['updates_per_event']) is not int or not 1<=chem['updates_per_event']<=16:
        raise ValueError('每个事件允许 1 至 16 次反应更新')
    configured = dict(fluid_library=recipes, initial_fluid=chem['initial_fluid'],
        driving_Pa=hydro['delta_p_Pa'],absolute_pressure_Pa=hydro['absolute_pressure_Pa'],
        equilibrium_phases=phases, rq_factor=1.)
    if 'reaction_interval_s' in chem:
        chem['reaction_interval_s']=clock.validate_period(chem['reaction_interval_s'])
        configured['reaction_interval_s']=chem['reaction_interval_s']
    if 'kinetic_phases' in chem:
        chem['kinetic_phases']=finite_phase_model.normalize_kinetics(chem['kinetic_phases'],vm,phases)
        configured['kinetic_phases']=chem['kinetic_phases']
    phase_database.phase_modes(chem,vm)
    integrator=finite_phase_model.kinetic_integrator(chem)
    if 'kinetic_integrator' in chem:
        configured['kinetic_integrator']=integrator
    controls=finite_phase_model.kinetic_controls(chem)
    if controls:
        configured['kinetic_controls']=chem['kinetic_controls']=controls
    else:
        chem.pop('kinetic_controls',None)
    scaling=finite_phase_model.equilibrium_scaling(chem,chem['database'])
    if scaling is not None:
        configured['equilibrium_scaling']=scaling
    if thermoddem:
        configured['database_id']=chem['database']
    if 'gas_screen' in chem:
        expected_gas='thermoddem_si' if thermoddem else 'llnl_ideal'
        if chem['gas_screen'].get('mode')!=expected_gas:
            raise ValueError('气相筛查模式须与实际生产数据库匹配')
    if 'gas_screen' in chem:
        chem['gas_screen']=finite_phase_model.normalize_gas_screen(chem['gas_screen'])
        configured['gas_screen']=chem['gas_screen']
    periodic='cycle_repetitions' in chem
    chem['events'] = history.validate_events(chem['events'],configured,periodic=periodic)
    if periodic:
        history.event_schedule.CycleSchedule(history.merge_identical_stages(chem['events']),
                                             chem['cycle_repetitions'],merge_wrap=True)
    if regional:
        for event in chem['events']:
            event['absolute_pressure_Pa']=float(event['absolute_pressure_Pa'])
    raw_feedback=cfg['feedback']
    feedback=cfg['feedback']=coupling_options.normalize(raw_feedback)
    gas_qualification_sources=reaction_policy.bind(reg,chem,shape,feedback)
    if regional and (feedback['mode'] not in ('R0',coupling_options.FINE) or
                     ('water_storage' in feedback and not coupling_options.connected_storage(feedback))):
        raise ValueError('独立水域支持 R0 或 R1-fine，以及固定或连通单液相水容量。')
    if coupling_options.fixed_exchange_enabled(feedback) and (regional or _has_dry_storage(materials)):
        raise ValueError('共用格 R0/RQ 扩散与弥散须有处处为正的声明储量；独立水域使用第 7 页的参数。')
    if regional and coupling_options.post_reaction_storage(feedback):
        raise ValueError('反应后压力闭合当前支持共享化学格，独立水域须使用已验证的原顺序。')
    if openlb and feedback['mode']!='R0':
        raise ValueError('已登记 OpenLB 通量支持 R0，可配合连通动态储量和空间热。原生 OpenLB 反馈重求解尚未接入。')
    if regional and feedback['mode']==coupling_options.FINE:
        for name in ('diffusion_m2_s','dispersivity_m'):
            intended=chem['regional_transport'][name]
            if name in raw_feedback and feedback[name]!=intended:
                raise ValueError('独立水域 R1-fine 使用第 7 页的同一扩散和弥散参数。')
            feedback[name]=intended
    from .implicit_transport import OPTION as implicit_option, normalize as implicit_substeps

    if implicit_option in chem:
        if (not periodic or regional or 'thermal' in cfg
                or feedback['mode'] not in ('R0','RQ')
                or not coupling_options.post_reaction_storage(feedback)
                or feedback.get('diffusion_m2_s',0.) <= 0.):
            raise ValueError('长期隐式输运使用共用化学格、分段温度、正分子扩散及反应后连通单液相储量')
        configured[implicit_option]=chem[implicit_option]=implicit_substeps(chem[implicit_option])
    if 'initial_liquid_relaxation_s' in chem:
        if not coupling_options.post_reaction_storage(feedback) or 'thermal' in cfg:
            raise ValueError('初始开放液体预平衡需要共用格反应后压力闭合及声明温度')
        key='initial_liquid_relaxation_s'
        configured[key]=chem[key]=positive(chem[key],maximum=86400.)
    if 'thermal' in cfg:
        from .spatial_heat import normalize as normalize_heat

        cfg['thermal']=normalize_heat(cfg['thermal'])
    if feedback['mode']=='RQ':
        configured['rq_factor']=feedback['rq_factor']
    coarse=feedback['mode'] in coupling_options.COARSE_MODES
    if coarse:
        if ('thermal' in cfg or 'water_storage' in feedback or
                any(feedback.get(key) for key in coupling_options.EXCHANGE_FIELDS)):
            raise ValueError('当前粗格反馈使用共用化学格、固定水容量和给定温度，暂不连接扩散或弥散')
        configured['coarse_feedback']=dict(mode=feedback['mode'],
            permeability_exponent=feedback['permeability_exponent'],
            class_K_m2={key:row['K_m2'] for key,row in materials.items()},
            hydraulics=dict(axis=hydro['axis'],delta_p_Pa=hydro['delta_p_Pa'],
                            mu_Pa_s=hydro['viscosity_Pa_s'],rho_kg_m3=hydro['density_kg_m3']))
    if feedback['mode']==coupling_options.FINE and not regional:
        if any(row['phi']<=0 or row.get('storage_phi',row['phi'])!=row['phi'] for row in materials.values()):
            raise ValueError('R1-fine 当前需要正原生孔容及共用的水力/化学孔隙支撑')
    if 'water_storage' in feedback:
        floor=feedback['water_storage']['minimum_pressure_Pa']
        if any(p<floor for p in [recipes[chem['initial_fluid']]['absolute_pressure_Pa'],
                                 *(event['absolute_pressure_Pa'] for event in chem['events'])]):
            raise ValueError('声明的起始或阶段液相压力低于动态储量下限')
    resources=cfg['resources']
    archive=resources.get('archive_native_failure',False)
    if type(archive) is not bool:
        raise ValueError('失败现场留存须是布尔参数')
    if not archive:
        resources.pop('archive_native_failure',None)
    chemistry_backend=resources.get('chemistry_backend','openmp')
    if chemistry_backend not in ('openmp','mpi'):
        raise ValueError('化学并行后端须为 OpenMP 或 MPI')
    if chemistry_backend=='openmp':
        resources.pop('chemistry_backend',None)
    elif (regional or not material_model and (not coupling_options.post_reaction_storage(feedback)
            or coupling_options.solution_update(feedback)!='targeted')
            or resources.get('workers')!=1 or math.prod(x//factor for x in shape)<30):
        raise ValueError('新 MPI 化学任务需要共用网格上至少 30 个反应格，每进程一个原生线程。储量模式须与反应后压力配置相容。')
    rank_limit=min(30,shape[2]//2)
    if regional:
        rank_limit=min(30,shape[native_flow_axes.index(hydro['axis'])]) if hydro['backend']=='petsc' else 30
    if (type(resources['ranks']) is not int or not 1<=resources['ranks']<=rank_limit
            or type(resources['workers']) is not int or not 1<=resources['workers']<=30):
        raise ValueError('PETSc 支持 1 至 30 ranks（须符合域分块），原生化学支持 1 至 30 个工作线程')

    geometry = dict(project=reg.project_id,package=reg.package,roi=reg.receipt['identifiers']['roi_id'],
        coordinates=coordinate,labels_sha256=ref['sha256'],mask_sha256=mask_ref['sha256'])
    physics = {key:{k:row[k] for k in ('phi','K_m2')} for key,row in materials.items()}
    if material_model:
        for key,row in materials.items():
            physics[key]['phi']=class_material.porosities(row)[0]
    solver='PETSc AIJ CG GAMG, native voxel Darcy, half cell harmonic conductivity, gauge pressures'
    if regional:
        geometry['bounds_zyx']=bounds
        physics={key:(dict(transport_active=True,**physics[key]) if row['transport_active'] else {'transport_active':False})
                 for key,row in materials.items()}
        solver='Native masked Darcy, direct sparse network, signed external faces, gauge pressures'
    flow_inputs = dict(schema=1, geometry=geometry, hydraulics=hydraulic_identity(hydro),
                       class_physics=physics,solver=solver)
    if openlb:
        flow=cfg.get('openlb_flow_run')
        flow_inputs.update(solver='Qualified archived OpenLB D3Q19 signed native faces',
            registered_openlb_run=flow,
            registered_openlb_inputs=openlb_transport.project_source(reg,flow,cfg,ref,mask_ref,bounds),
            code_sha256={'openlb_transport.py':sha256_file(Path(openlb_transport.__file__))})
    elif regional and hydro['backend']=='petsc':
        flow_inputs.update(solver='PETSc CG GAMG masked native Darcy, outer half-cell fixed pressures',
            code_sha256={p.name:sha256_file(p) for p in
                (*regional_petsc.solver_paths(),Path(regional_pipeline.__file__))})
    elif regional:
        flow_code={p.name:sha256_file(p) for p in regional_pipeline.hydraulic_code()}
        history.retain_direct_regional_fingerprints(flow_code)
        if hydro['axis']=='x':
            mineral_basis.legacy_file_signatures(history.retain_regional_x_fingerprints(flow_code))
        flow_inputs['code_sha256']=flow_code
    if hydro['axis']!='x':
        flow_inputs['directional_layout']='native ZYX staggered fields/1'
        if not regional:
            flow_inputs['code_sha256']={p.name:sha256_file(p) for p in (
                HYD/'darcy_petsc.py',Path(native_flow_axes.__file__))}
        else:
            flow_inputs['code_sha256']['native_flow_axes.py']=sha256_file(Path(native_flow_axes.__file__))
    flow_id=identity(flow_inputs)
    grid_inputs=dict(flow=flow_id,factor=factor,database_sha256=db_hash,molar_volumes=vm,
        water_density_kg_m3=1000., allocation='class-solid-volume/1',
        fractions={k:r['solid_volume_fractions'] for k,r in materials.items()})
    sources=class_inventory_sources(cfg)
    unique_sources=set(sources.values())
    if len(unique_sources)==1:
        grid_inputs['inventory_source']=next(iter(unique_sources))
    else:
        grid_inputs['inventory_source_by_class']=sources
    if vm!=mineral_basis.LEGACY:
        grid_inputs['mineral_basis_code']=sha256_file(Path(mineral_basis.__file__))
    if chem.get(mineral_basis.DATABASE_VOLUMES):
        grid_inputs[mineral_basis.DATABASE_VOLUMES]=chem[mineral_basis.DATABASE_VOLUMES]
    if material_model:
        grid_inputs.update(allocation=class_material.SCHEMA,class_model=cfg['class_model'],
            material_rows=materials,mineral_order=list(vm),
            material_code={p.name:sha256_file(p) for p in (Path(class_material.__file__),Path(class_hydraulics.__file__))})
    separate_storage={k:r['storage_phi'] for k,r in materials.items()
                      if 'storage_phi' in r and r['storage_phi']!=r['phi']}
    if separate_storage:
        grid_inputs['storage_phi']=separate_storage
    if regional:
        grid_inputs.update(allocation='native-regions-class-wall/1',
            regional_transport=chem['regional_transport'],regional_code=history.regional_workflow_fingerprints(hydro['axis']),
            storage_phi={k:row.get('storage_phi',row['phi']) for k,row in materials.items()})
    elif _has_dry_storage(materials):
        from .water_regions import WaterRegions

        native_water=_declared_native_water(raw,materials)
        WaterRegions.from_mask(native_water>0,factor).require_mixed_compatibility()
        dry_code={'water_regions.py':sha256_file(Path(__file__).with_name('water_regions.py'))}
        if hydro['axis']=='x':
            history.retain_regional_x_fingerprints(dry_code)
        grid_inputs['dry_support_check']=dry_code['water_regions.py']
    if directed:
        grid_inputs[directed_faces.OPTION]=directed_faces.DIRECTED
        grid_inputs['shared_face_code']=sha256_file(Path(directed_faces.__file__))
    grid_id=identity(grid_inputs)
    if gas_qualification_sources is not None:
        for run_id,stage_id in zip(gas_qualification_sources,(flow_id,grid_id),strict=True):
            source=reg.store.read_manifest(reg.project_id,run_id)
            if source['status']!='COMPLETED' or source['parameters'].get('stage_identity')!=stage_id:
                raise ValueError('水力或矿物网格身份已改变，G1 可达库存须重新绑定')
    # The original event-count branch retains the tested discretization
    # and its archived identities. Physical clock runs identify both sources.
    workflow=history.EVENT_CLOCK_WORKFLOW_SHA256
    if 'reaction_interval_s' in chem:
        workflow=identity(dict(history=history.PHYSICAL_CLOCK_WORKFLOW_SHA256,cadence=sha256_file(Path(clock.__file__))))
    phase_controls=finite_phase_model.configured(chem)
    history_source=(history.workflow_fingerprint(integrator) if openlb else
                    history.PRE_OPENLB_ADVECTION_REPORT_SHA256 if thermoddem else
                    history.FINITE_PHASE_WORKFLOW_SHA256 if phase_controls else history.PRE_FINITE_PHASE_WORKFLOW_SHA256)
    if regional:
        workflow=identity(dict(history=history_source,
            cadence=sha256_file(Path(clock.__file__)),regional=history.regional_workflow_fingerprints(hydro['axis'])))
    if uses_coupled_config(cfg):
        old_physics=(not regional and not coupling_options.connected_storage(feedback)
                     and 'thermal' not in cfg and not phase_controls and not thermoddem
                     and not coupling_options.fixed_exchange_enabled(feedback))
        modules=history.coupling_fingerprints(cfg,periodic_legacy=old_physics)
        for name in _PETSC_DEFAULT_COMPATIBILITY.keys() & modules.keys():
            modules[name]=_compatible_petsc_fingerprint(name,modules[name],hydro)
        workflow=identity(dict(history=history.PERIODIC_WORKFLOW_SHA256 if old_physics else history_source,
                               modules=modules, solver=(flow_inputs['code_sha256']
                                   if openlb or (regional and feedback['mode']==coupling_options.FINE)
                                   else native_petsc_fingerprint(hydro))))
    if coupling_options.post_reaction_storage(feedback):
        workflow=identity(dict(base=workflow,reaction_source_history=history.reaction_source_fingerprint(feedback)))
    if periodic:
        cycle_inputs=dict(base=workflow,history=history.workflow_fingerprint(integrator),
                          cycle=sha256_file(Path(history.event_schedule.__file__)),
                          frozen_long=history.frozen_long_fingerprints(implicit_option in chem))
        if any(event['feed'] is not None for event in chem['events']):
            cycle_inputs['execution_timeline']=history.CYCLE_TIMELINE_VERSION
        workflow=identity(cycle_inputs)
    if integrator=='cvode' or scaling is not None or controls:
        workflow=identity(dict(base=workflow,finite_kernel=history.finite_kernel_fingerprints(bool(controls))))
    execution_chem=chem
    # G0 uses the explicit screening/phase inputs already in the solver identity.
    if chem.get(reaction_policy.FIELD,{}).get('gas_treatment')=='G0':
        execution_chem={key:value for key,value in chem.items() if key!=reaction_policy.FIELD}
    reaction_inputs=dict(grid=grid_id,history=execution_chem,feedback=feedback,engine=engine_sha256(),
                         db_sha256=db_hash,workflow=workflow)
    if coarse:
        from .coarse_feedback import code_paths

        reaction_inputs['coarse_feedback_code']=history.coarse_fingerprints(code_paths(),hydro['axis'],vm,
                                                                            chem.get(directed_faces.OPTION,directed_faces.NET))
    history_revision=regional_petsc.unaffected_history_revision(history.previous_native_capture_revision())
    if directed:
        reaction_inputs['shared_face_code']=history.shared_face_fingerprints()
    elif history_revision=='9682807b85b8a555247f9247c5b3213d6711784603735ad0246c71bd6623e579':
        history_revision=history.PRE_DIRECTED_GRID_HISTORY_SHA256
    if (not regional or hydro['axis']=='x') and history_revision=='39bd2aa55f02d4286eb71c08a4cb8ebb53a7fc0ff01e3126bf7183bef786a81d':
        history_revision=history.PRE_REGIONAL_AXIS_HISTORY_SHA256
    if hydro['axis']!='x':
        reaction_inputs['directional_history']=history_revision
    if chemistry_backend=='mpi':
        from .mpi_reaction_transport import MPI_RANKS

        if hydro['axis']=='x' and history_revision=='a2754edcf943d1c06608135fcc562faf34592e6e84e15d127765953cdd59993f':
            history_revision=history.PRE_NATIVE_AXIS_HISTORY_SHA256
        if vm==mineral_basis.LEGACY and history_revision in (history.PRE_GYPSUM_HISTORY_SHA256,
                '586d6bf8cb6075ae6616a107eb88fa3e05ed14f263ca2a6f0517f671ab4cfbe9'):
            history_revision=history.PRE_PROJECT_COARSE_HISTORY_SHA256
        if not controls and history_revision==history.PRE_PROJECT_COARSE_HISTORY_SHA256:
            history_revision=history.PRE_KINETIC_CONTROLS_HISTORY_SHA256
        if (history_revision==_FIXED_FIELD_EXCHANGE_HISTORY_SHA256
                and not coupling_options.fixed_exchange_enabled(feedback)):
            history_revision=history.PRE_FIXED_FIELD_EXCHANGE_HISTORY_SHA256
        if not periodic and history_revision==_CYCLE_BOUNDARY_ONLY_HISTORY_SHA256:
            history_revision=history.PRE_CYCLE_BOUNDARY_SPLIT_SHA256
        reaction_inputs['chemistry_execution']=dict(backend='mpi',ranks=MPI_RANKS,threads_per_worker=1,
            history_sha256=(history.PRE_EQUILIBRIUM_SCALING_HISTORY_SHA256 if scaling is None
                            else history_revision))
    if 'thermal' in cfg:
        reaction_inputs['thermal']=cfg['thermal']
    if not regional and feedback['mode'] in ('R0','RQ') and ('water_storage' in feedback or 'thermal' in cfg):
        feeds=[event['feed'] for event in chem['events']]
        next_feeds=feeds[1:]
        if periodic and chem['cycle_repetitions']>1:
            next_feeds.append(feeds[0])
        if any(left is None and right is not None for left,right in zip(feeds,next_feeds)):
            reaction_inputs['baseline_flow_reporting']='reopened-volume-accounting/1'
    reaction_id=identity(reaction_inputs)
    return cfg,geometry,ref,mask_ref,raw,configured,dict(hydraulics=flow_id,chemgrid=grid_id,reactions=reaction_id),flow_inputs


def saved(reg):
    path=reg.root/'settings'/CONFIG
    return json.loads(path.read_text()) if path.is_file() else None


def frozen_configuration(reg, run):
    """Open the immutable configuration of a completed project job."""
    return _registered_configuration(reg, run, completed_only=True)


def _registered_configuration(reg, run, *, completed_only):
    row=reg.store.read_manifest(reg.project_id,run)
    if row['scenario_id']!=JOB or (completed_only and row['status']!='COMPLETED'):
        raise ValueError('选择已经完成、具有冻结配置的项目任务' if completed_only else '选择具有冻结配置的项目任务')
    reference,path=registered_input(reg,run,'diagnostics/project_configuration.json')
    config=json.loads(path.read_bytes())
    expected=row['parameters'].get('configuration_sha256')
    if expected is not None and identity(config)!=expected:
        raise ValueError('冻结配置与已登记的任务参数不相符')
    return config,reference['sha256']


def browser_configuration(reg, config, configuration_run=None):
    """Keep unchanged fluid numbers in the encoding of the form's source."""
    if not isinstance(config,dict):
        raise ValueError('项目配置应为 JSON 对象')
    reference=frozen_configuration(reg,configuration_run)[0] if configuration_run else saved(reg)
    if not reference or any(config.get(key)!=reference.get(key) for key in ('layer','classification_version')):
        return config
    chemistry=config.get('chemistry',{})
    recipes=chemistry.get('fluids') if isinstance(chemistry,dict) else None
    if not isinstance(recipes,dict):
        return config
    original=reference.get('chemistry',{}).get('fluids',{})
    def restore(value,previous):
        if isinstance(value,dict) and isinstance(previous,dict):
            return {key:restore(item,previous.get(key)) for key,item in value.items()}
        if type(value) in (int,float) and type(previous) in (int,float) and value==previous:
            return previous
        return value
    return config|{'chemistry':chemistry|{'fluids':restore(recipes,original)}}


def save(reg, config):
    cfg,*_ = validate(reg,config)
    path = reg.root/'settings'/CONFIG
    path.parent.mkdir(parents=True,exist_ok=True)
    with _path_lock(path):
        _write_json(path,cfg)
    return cfg


def checked_archive(flow_id):
    rows=json.loads(ARCHIVES.read_text()) if ARCHIVES.is_file() else {}
    row=rows.get(flow_id)
    if not row:
        return None
    return row if row.get('state') not in ('INVALID','SUPERSEDED') and archived_files(row) else None


def archive_path(row,key,owner=None):
    root=(owner if row.get('run_relative') else ROOT)
    if root is None:
        raise ValueError('原生文件需要明确的所属运行')
    root=root.resolve()
    path=(root/row[key]).resolve()
    if not path.is_relative_to(root):
        raise ValueError('原生水力文件超出登记目录')
    return path


def archived_files(row,owner=None):
    path=archive_path(row,'path',owner)
    meta=archive_path(row,'metadata_path',owner)
    return (path.is_file() and meta.is_file() and sha256_file(path)==row['sha256']
            and sha256_file(meta)==row['metadata_sha256'])


def reusable(reg, scenario, stage_id, artifact, *, upstream=None):
    for row in reversed(reg.store.list_runs(reg.project_id,verify_dependencies=False)):
        parameters=row.get('parameters',{})
        parent_key='source_grid_run_id' if scenario==history.RUN else 'source_run_id'
        if (row['status']=='COMPLETED' and row['scenario_id']==scenario
                and parameters.get('stage_identity')==stage_id
                and (upstream is None or parameters.get(parent_key)==upstream)
                and (row.get('scientific_validity') or {}).get('state') not in ('INVALID','SUPERSEDED')):
            try:
                registered_input(reg,row['run_id'],artifact)
                if scenario==FLOW:
                    summary=history._read(reg,row['run_id'],REVIEW)
                    if not archived_files(summary,reg.store.run_dir(reg.project_id,row['run_id'])):
                        continue
                return row['run_id']
            except (OSError,ValueError,KeyError):
                continue
    return None


def preview(reg, validated):
    from . import template_library

    cfg,_,_,_,_,_,ids,inputs=validated
    flow=inputs.get('registered_openlb_run') or reusable(reg,FLOW,ids['hydraulics'],REVIEW)
    archive=checked_archive(ids['hydraulics']) if flow is None else None
    grid=reusable(reg,history.INPUT,ids['chemgrid'],'fields/initial_grid.npz',upstream=flow) if flow else None
    reaction=reusable(reg,history.RUN,ids['reactions'],'diagnostics/history_result.json',upstream=grid) if grid else None
    result=dict(configuration=identity(cfg), stage_identity=ids, stages=[
        dict(stage='hydraulics',action='reuse' if flow or archive else 'compute',
             source=flow or (archive and archive['path'])),
        dict(stage='chemgrid',action='reuse' if grid else 'compute',source=grid),
        dict(stage='reactions',action='reuse' if reaction else 'compute',source=reaction)])
    issues=template_library.Library(reg.store).reference_issues(template_library.frozen_basis(cfg))
    if issues:
        result['template_issues']=issues
    result['history_timeline']=history_timeline(cfg['chemistry'])
    if hold:=reaction_policy.launch_hold(cfg['chemistry'],local_material='class_model' in cfg):
        result['launch_hold']=hold
        result['stages'][-1].update(action='blocked',source=None)
    return result


def history_timeline(chemistry):
    """Summarize the physical stages using the same iterator as the history worker."""
    events=history.merge_identical_stages(chemistry['events'])
    repetitions=chemistry.get('cycle_repetitions')
    cycle=(history.event_schedule.CycleSchedule(events,repetitions,merge_wrap=True)
           if repetitions is not None else None)
    total_s=cycle.end_s if cycle else float(sum(event['duration_s'] for event in events))
    info=(cycle.info() if cycle else
          dict(repetitions=1,period_s=total_s,duration_s=total_s,stages_executed=len(events)))
    limit=8
    intervals=history.event_intervals(events,cycle,total_s)
    selected=list(islice(intervals,limit))
    if info['stages_executed']>limit:
        if cycle:
            last=cycle.count-1
            _,start,_=cycle.event_at(last)
            selected.extend(history.event_intervals(events,cycle,total_s,first=last,checkpoint_s=start))
        else:
            # Nonperiodic inputs have at most 32 declared stages.
            selected.append(list(intervals)[-1])
    return info | dict(
        version=history.CYCLE_TIMELINE_VERSION,
        stages=[dict(stage=position+1,name=event['name'],feed=event['feed'],
                     start_s=start,end_s=end,temperature_C=event['temperature_C'],
                     absolute_pressure_Pa=event['absolute_pressure_Pa'],driving_Pa=event['driving_Pa'])
                for position,event,start,end in selected],
        omitted_stages=info['stages_executed']-len(selected))


def frozen_history_timeline(reg, run):
    """Read the stored submission preview or derive it from a legacy frozen config."""
    cfg,config_sha=_registered_configuration(reg,run,completed_only=False)
    artifact='diagnostics/'+EXECUTION
    timeline=None
    if any(row['path']==artifact for row in reg.run(run)['artifacts']):
        snapshot=history._read(reg,run,artifact)
        if (snapshot['run']!=run or snapshot['project']!=reg.project_id
                or snapshot['configuration_sha256']!=identity(cfg)):
            raise ValueError('执行快照与所选任务的冻结配置不相符')
        timeline=snapshot.get('history_timeline')
    return dict(run=run, configuration_file_sha256=config_sha,
                source='snapshot' if timeline is not None else 'archived_configuration',
                history_timeline=timeline if timeline is not None else history_timeline(cfg['chemistry']))


def _native_property_files(folder, raw, physics):
    """Map sparse source IDs to the native PETSc inputs one Z slice at a time."""
    keys=np.array(sorted(map(int,physics)),dtype=raw.dtype)
    files={}
    for prop,name in (('phi','native_phi'),('K_m2','native_K_m2')):
        path=folder/(name+'.npy')
        values=np.lib.format.open_memmap(path,mode='w+',dtype='<f8',shape=raw.shape)
        lookup=np.array([physics[str(cid)][prop] for cid in keys])
        for z,plane in enumerate(raw):
            values[z]=lookup[np.searchsorted(keys,plane)]
        values.flush()
        del values
        files[name]=str(path)
    return files


def make_flow(reg, validated, solver_log):
    cfg,geometry,ref,mask_ref,raw,_,ids,inputs=validated
    regional='regional_transport' in cfg['chemistry']
    archive=checked_archive(ids['hydraulics'])
    db, project=reg.store,reg.project_id
    run=db.create_run(project,scenario_id=FLOW,title='原生独立水域达西' if regional else '原生 PETSc 水力',run_type='flow',status='RUNNING',
         parameters=dict(stage_identity=ids['hydraulics']),input_hashes={r['path']:r['sha256'] for r in (ref,mask_ref)})['run_id']
    try:
        db.save_diagnostic(project,run,'hydraulic_identity.json',inputs)
        if archive:
            report=archive
        elif regional:
            folder=db.run_dir(project,run)/'native'
            folder.mkdir()
            sample=raw[tuple(slice(*p) for p in geometry['bounds_zyx'])]
            path,meta=regional_pipeline.solve_registered(folder,cfg,sample,geometry['coordinates'],solver_log)
            owner=db.run_dir(project,run)
            report=dict(run_relative=True,path=path.relative_to(owner).as_posix(),sha256=sha256_file(path),
                metadata_path=meta.relative_to(owner).as_posix(),metadata_sha256=sha256_file(meta),
                evidence='Registered native mask Darcy; signed shared and boundary faces')
        else:
            folder=db.run_dir(project,run)/'native'
            folder.mkdir()
            hy=cfg['hydraulics']
            doc=dict(labels=str(reg.root/ref['path']),source_shape=reg.shape,offset=[0,0,0],n=reg.shape[0],
                     classes=inputs['class_physics'],dx=reg.spacing[0],mu=hy['viscosity_Pa_s'],dp=hy['delta_p_Pa'],
                     **native_petsc_input(hy))
            if raw.dtype.itemsize>1:
                doc.update(_native_property_files(folder,raw,inputs['class_physics']))
            input_path=folder/'native_input.json'
            _write_json(input_path,doc)
            subprocess.run([sys.executable,str(HYD/'run_hydraulics.py'),'--project-input',str(input_path),
                '--output-dir',str(folder),'--ranks',str(cfg['resources']['ranks']),'--rtol',str(hy['rtol']),
                '--tag',run],check=True,stdout=solver_log,stderr=subprocess.STDOUT)
            path,meta=folder/f'{run}.npz',folder/f'{run}.json'
            owner=db.run_dir(project,run)
            report=dict(run_relative=True,path=path.relative_to(owner).as_posix(),
                sha256=sha256_file(path),metadata_path=meta.relative_to(owner).as_posix(),
                metadata_sha256=sha256_file(meta),evidence='project PETSc verification')
        owner=db.run_dir(project,run)
        metadata=archive_path(report,'metadata_path',owner)
        db.save_diagnostic(project,run,'project_flow.json',report | dict(geometry=geometry,solver_metadata=json.loads(metadata.read_text())))
        db.update_run(project,run,status='COMPLETED',scientific_validity={'state':'NUMERICALLY_VERIFIED'})
    except Exception as error:
        db.update_run(project,run,status='FAILED',error=str(error))
        raise
    return run


def _has_dry_storage(materials):
    return any(class_material.porosities(row)[1]==0 for row in materials.values())


def _declared_native_water(raw, materials):
    values=np.zeros(raw.shape)
    for cid,row in materials.items():
        values[raw==int(cid)]=class_material.porosities(row)[1]
    return values


def make_grid(reg, validated, flow):
    cfg,geometry,ref,mask_ref,raw,_,ids,inputs=validated
    db,project=reg.store,reg.project_id
    flow_pins=inputs.get('registered_openlb_inputs')
    if flow_pins:
        if flow!=inputs['registered_openlb_run']:
            raise ValueError('化学网格只能使用项目已冻结的 OpenLB 流场。')
        report=owner=None
    else:
        flow_ref,_=registered_input(reg,flow,REVIEW)
        report=history._read(reg,flow,REVIEW)
        owner=db.run_dir(project,flow)
        if not archived_files(report,owner):
            raise ValueError('原生流场校验不通过')
        flow_pins={f'results/{flow}/{REVIEW}':flow_ref['sha256']}
    if 'regional_transport' in cfg['chemistry']:
        sample=raw[tuple(slice(*p) for p in geometry['bounds_zyx'])]
        if inputs.get('registered_openlb_run'):
            field,description=openlb_transport.build_grid(reg,flow,cfg,sample,geometry['coordinates'])
        else:
            field,description=regional_pipeline.grid(cfg,sample,geometry['coordinates'],
                archive_path(report,'path',owner),report['solver_metadata'])
        run=db.create_run(project,scenario_id=history.INPUT,title='独立水域与有限壁面库存',run_type='analysis',
            status='RUNNING',parameters=dict(stage_identity=ids['chemgrid'],source_run_id=flow),
            input_hashes={ref['path']:ref['sha256'],mask_ref['path']:mask_ref['sha256'],
                **flow_pins})['run_id']
        try:
            description['hydraulic']['flow_run']=flow
            description['inventory_source_by_class']=class_inventory_sources(cfg)
            db.save_field(project,run,'initial_grid.npz',field)
            db.save_diagnostic(project,run,'initial_grid.json',dict(run=run,project=project,
                roi=geometry['roi'],native_bounds_zyx=geometry['bounds_zyx'],**description))
            db.update_run(project,run,status='COMPLETED',scientific_validity={'state':'MODEL_INPUT_VERIFIED'})
        except Exception as error:
            db.update_run(project,run,status='FAILED',error=str(error))
            raise
        return run
    factor=cfg['chemistry']['factor']
    shape=tuple(n//factor for n in reg.shape)
    voxel=float(np.prod(reg.spacing))
    bulk=np.full(shape,voxel*factor**3)
    vm=mineral_basis.for_config(cfg)
    phase_m3=np.zeros((bulk.size,len(vm)))
    water=np.zeros(shape)
    hydraulic_capacity=np.zeros(shape)
    class_ids=sorted(cfg['classes'],key=int)
    volumes=[]
    for cid in class_ids:
        param=cfg['classes'][cid]
        volume=history._block_sum(raw==int(cid),shape,factor)*voxel
        volumes.append(volume)
        flow_phi,storage_phi=class_material.porosities(param)
        hydraulic_capacity+=volume*flow_phi
        water+=volume*storage_phi
        fractions=param['solid_volume_fractions']
        phases=np.array([fractions.get(p,0.) for p in vm])
        phase_m3+=(volume.ravel()*(1-storage_phi))[:,None]*phases
    if np.any(water<=0):
        raise ValueError('化学网格存在无水单元，需选择有依据的水力物性或同域格距')
    if not np.allclose(phase_m3.sum(axis=1)+water.ravel(),bulk.ravel(),rtol=1e-12,atol=0):
        raise ValueError('物相体积和水体积未闭合')
    stock=phase_m3/mineral_basis.volumes(vm)
    hy=cfg['hydraulics']
    axis=hy['axis']
    with np.load(archive_path(report,'path',db.run_dir(project,flow)),allow_pickle=False) as archive:
        field_axis=archive['axis'].item() if 'axis' in archive.files else 'x'
        if field_axis!=axis or report['solver_metadata'].get('axis','x')!=axis:
            raise ValueError('原生水力归档与项目压差方向不一致')
        fine_phi=archive['phi']
        for cid in class_ids:
            if not np.allclose(fine_phi[raw==int(cid)],class_material.porosities(cfg['classes'][cid])[0],rtol=1e-7,atol=0):
                raise ValueError('归档水力 φ 与项目物性不一致')
        names=('qz','qy','qx')
        material_fields={}
        material_meta={}
        if 'class_model' in cfg:
            material_fields=class_hydraulics.build_grid(raw,np.array(class_ids,dtype=raw.dtype),factor,axis)
            material_fields['class_contact_m3']=class_material.contact_volumes(raw,cfg['classes'],class_ids,factor,voxel)
            material_fields['class_model_schema']=np.array(class_material.SCHEMA)
            material_fields['reference_pressure_Pa']=history._block_sum(archive['pressure_Pa'].astype(float),shape,factor)/factor**3
            material_meta=dict(class_model=cfg['class_model'],material_rows=cfg['classes'],mineral_order=list(vm),
                               class_mask_sha256=ref['sha256'],class_mask_layer=cfg['layer'])
        if _has_dry_storage(cfg['classes']):
            from .water_regions import WaterRegions

            native_water=_declared_native_water(raw,cfg['classes'])
            regions=WaterRegions.from_mask(native_water>0,factor)
            regions.require_mixed_compatibility()
            _,ownership=regions.graph(native_water,reg.spacing[::-1],
                                      native_faces=[archive[name] for name in names],axis=axis)
            if not np.isclose(ownership['water_in_m3_s'],float(archive['qin']),rtol=1e-5,atol=0.):
                raise ValueError('拓扑水域的原生边界流量与已登记流量不一致')
        face_options={}
        if cfg['chemistry'].get(directed_faces.OPTION)==directed_faces.DIRECTED:
            fields=directed_faces.project(archive,shape,factor)
            faces=fields[0]
            face_options={directed_faces.OPTION:directed_faces.DIRECTED,
                          'shared_face_diagnostics':directed_faces.diagnostics(fields)}
            directed_fields=directed_faces.separate_fields(fields)
        else:
            faces=[history._aggregate_face(archive[name],shape,i,factor) for i,name in enumerate(names)]
            directed_fields={}
        if not all(np.isfinite(face).all() for face in faces):
            raise ValueError('原生水力包含不可用的面通量')
        _,qin,qout,div=history._flux_graph(water,faces,axis=axis)
        if not np.isclose(qin,float(archive['qin']),rtol=1e-5,atol=0):
            raise ValueError('化学聚合通量偏离原生流量')
    run=db.create_run(project,scenario_id=history.INPUT,title='用户声明原生域与化学初始库存',run_type='analysis',
        status='RUNNING',parameters=dict(stage_identity=ids['chemgrid'],source_run_id=flow),
        input_hashes={ref['path']:ref['sha256'],mask_ref['path']:mask_ref['sha256'],
            f'results/{flow}/{REVIEW}':flow_ref['sha256']})['run_id']
    try:
        db.save_field(project,run,'initial_grid.npz',dict(water_m3=water,bulk_m3=bulk,
            hydraulic_capacity_m3=hydraulic_capacity,
            stock_mol=stock,phase_names=np.array(list(vm)),qz=faces[0],qy=faces[1],qx=faces[2],
            by_class_m3=np.stack(volumes),class_ids=class_material.checkpoint_ids(class_ids),**directed_fields,**material_fields,
            **mineral_basis.source_fields(vm,cfg['chemistry'])))
        db.save_diagnostic(project,run,'initial_grid.json',dict(run=run,project=project,roi=geometry['roi'],
            native_coordinates=reg.coordinates(), shape_zyx=shape,factor=factor,
            **face_options,**material_meta,pore_capacity_m3=float(water.sum()),phi_hydraulic_initial=float(hydraulic_capacity.sum()/bulk.sum()),
            phi_storage_initial=float(water.sum()/bulk.sum()),
            phi_inventory_initial=float(1-phase_m3.sum()/bulk.sum()),
            initial_water_mass_basis='Hydraulic storage volume in m³. RM representative water uses recipe density.',
            phase_moles=dict(zip(vm,stock.sum(axis=0).tolist(),strict=True)),
            **mineral_basis.metadata(vm,cfg['chemistry']),
            role_by_class={k:row['role'] for k,row in cfg['classes'].items()},
            phi_by_class={k:class_material.porosities(row)[0] for k,row in cfg['classes'].items()},
            storage_phi_by_class={k:class_material.porosities(row)[1] for k,row in cfg['classes'].items()},
            inventory_source_by_class=class_inventory_sources(cfg),
            evidence=[dict(source=source,class_id=cid,use='Declared class solid composition')
                      for cid,source in class_inventory_sources(cfg).items()],
            hydraulic=dict(backend='PETSc CG/GAMG',flow_run=flow,path=report['path'],sha256=report['sha256'],
                Q_in_m3_s=qin,Q_out_m3_s=qout,interior_abs_divergence_m3_s=div,
                driving_Pa=hy['delta_p_Pa'],mu_Pa_s=hy['viscosity_Pa_s'],axis=axis,
                K_eff_m2=report['solver_metadata']['K_eff'],
                ports=f'Reconstructed from conservative coarse {axis}-face-layer divergence.'),
            limitations=['Class mineral composition is a user declaration or analogue, not independent mineral segmentation.',
                         'The reaction model uses fixed transport volume; dynamic water closure is separate.',
                         f'Isotropic native spacing and an {axis} pressure gradient with four closed sides.']))
        db.update_run(project,run,status='COMPLETED',scientific_validity={'state':'MODEL_INPUT_VERIFIED'})
    except Exception as error:
        db.update_run(project,run,status='FAILED',error=str(error))
        raise
    return run


def worker_arguments(project, run):
    return [sys.executable, '-B', str(APP/'gui/project_worker.py'), '--project-worker', project, run]


def queue(reg, config, preview_identity, *, configuration_run=None, inherited_mpi_partitions=None):
    from . import template_library, template_parameters
    # Freeze configuration inside the new result. Files edited after submission
    # can only affect a later run.
    checked=validate(reg,config)
    cfg,geometry,ref,mask_ref,_,_,ids,inputs=checked
    if hold:=reaction_policy.launch_hold(cfg['chemistry'],local_material='class_model' in cfg):
        raise ValueError(hold)
    from .compute_modes import local_capacity
    available=local_capacity()['cpus']
    required=max(cfg['resources']['ranks'],30 if cfg['resources'].get('chemistry_backend')=='mpi' else cfg['resources']['workers'])
    if required>available:
        raise ValueError(f'此任务需要 {required} 核，当前可用 {available} 核。请在计算资源中减少并行数。')
    if identity(cfg)!=preview_identity:
        raise ValueError('参数已变化，请先重新预览')
    db,project=reg.store,reg.project_id
    basis=template_library.frozen_basis(cfg)
    released_basis=template_library.frozen_basis(cfg,field='template_provenance')
    effective=template_parameters.split(cfg,list(template_parameters.MODULES))
    defaults=template_library.numerical_defaults(cfg,inherited_mpi_partitions=inherited_mpi_partitions)
    code_files=(Path(__file__),Path(history.__file__),HYD/'darcy_petsc.py',
                Path(template_library.__file__),Path(template_parameters.__file__),Path(clock.__file__),
                APP/'gui/project_worker.py')
    code_files+=history.finite_kernel_paths()
    if reaction_policy.FIELD in cfg['chemistry']:
        code_files+=(Path(reaction_policy.__file__),)
    from .implicit_transport import OPTION as implicit_option

    if implicit_option in cfg['chemistry']:
        code_files+=(Path(__file__).with_name('implicit_transport.py'),)
    if cfg['resources'].get('archive_native_failure'):
        from geochemistry.rc3 import native_failure
        from . import failure_evidence, pending_feed_state

        code_files+=(Path(native_failure.__file__),Path(failure_evidence.__file__),Path(pending_feed_state.__file__))
    if cfg['chemistry'].get(directed_faces.OPTION)==directed_faces.DIRECTED:
        code_files+=(Path(directed_faces.__file__),)
    if mineral_basis.for_config(cfg)!=mineral_basis.LEGACY:
        code_files+=(Path(mineral_basis.__file__),)
    if cfg['feedback']['mode'] in coupling_options.COARSE_MODES:
        from .coarse_feedback import code_paths

        code_files+=code_paths()
    if cfg['hydraulics']['backend']=='petsc':
        code_files+=(HYD/'run_hydraulics.py',HYD/'native_feedback_validation.py',Path(petsc_controls.__file__),
                     Path(native_flow_axes.__file__))
    if uses_coupled_config(cfg):
        code_files+=history.coupled_code_paths(cfg)
    if 'regional_transport' in cfg['chemistry']:
        if cfg['hydraulics']['backend']=='petsc':
            code_files+=regional_petsc.solver_paths()
        code_files+=(*regional_pipeline.hydraulic_code(),Path(__file__).with_name('regional_history.py'),
                     Path(native_flow_axes.__file__))
    if 'regional_transport' in cfg['chemistry'] or _has_dry_storage(cfg['classes']):
        code_files+=(Path(__file__).with_name('water_regions.py'),)
    if inputs.get('registered_openlb_run'):
        code_files+=(Path(openlb_transport.__file__),)
    code={path.relative_to(ROOT).as_posix():sha256_file(path) for path in dict.fromkeys(code_files)}
    flow_pins=inputs.get('registered_openlb_inputs',{})
    origin={}
    if released_basis:
        origin['template_provenance']=released_basis
    if configuration_run:
        _,source_sha=frozen_configuration(reg,configuration_run)
        origin['configuration_source']=dict(run=configuration_run,sha256=source_sha)
    if cfg['resources'].get('chemistry_backend')=='mpi':
        from .mpi_reaction_transport import launcher_arguments

        native_launch=launcher_arguments()
        lock_code=Path(sys.modules[_path_lock.__module__].__file__)
        code[lock_code.relative_to(ROOT).as_posix()]=sha256_file(lock_code)
    else:
        native_launch=None
    with template_library.Library(db).pin_submission(basis,database_id=cfg['chemistry']['database']):
        run=db.create_run(project,scenario_id=JOB,title='用户配置的水力—化学任务',run_type='analysis',
            status='QUEUED',parameters={'stage_identities':ids,'configuration_sha256':identity(cfg)},
            input_hashes={ref['path']:ref['sha256'],mask_ref['path']:mask_ref['sha256'],**flow_pins})['run_id']
        try:
            db.save_diagnostic(project,run,'project_configuration.json',cfg)
            db.save_diagnostic(project,run,EXECUTION,dict(project=project,run=run,
                configuration_artifact='diagnostics/project_configuration.json',configuration_sha256=identity(cfg),
                template_basis=basis,module_values=effective,numerical_defaults=defaults,geometry=geometry,
                stage_identities=ids,history_timeline=history_timeline(cfg['chemistry']),
                code_sha256=code,reaction_engine_sha256=engine_sha256(),
                **origin,**({'registered_openlb_inputs':flow_pins} if flow_pins else {}),
                launch=dict(argv=worker_arguments(project,run),cwd=str(APP),
                            **({'chemistry_argv':native_launch} if native_launch else {})),
                result_dir=str(db.run_dir(project,run))))
        except Exception as error:
            db.update_run(project,run,status='FAILED',error=str(error))
            raise
    return run


def request_control(db, project, job, action, *, reaction=None):
    with _path_lock(db.run_dir(project,job)/'continuation'):
        return _request_control(db,project,job,action,reaction)


def _request_control(db,project,job,action,reaction):
    current=db.read_manifest(project,job)
    outputs=current.get('pipeline_outputs',{})
    child=outputs.get('reactions',{}).get('run')
    if current.get('continued_by'):
        raise ValueError('后续计划已另存，请选择新的接续任务。')
    if current['scenario_id']==JOB and action=='stop' and current['status'] in ('QUEUED','RUNNING') and reaction is None:
        (db.run_dir(project,job)/'stop.request').touch()
        if child and not outputs['reactions'].get('reused'):
            own=db.read_manifest(project,child)
            if own['parameters'].get('project_pipeline_job')==job and own['status'] in ('QUEUED','RUNNING'):
                (db.run_dir(project,child)/'stop.request').touch()
        return
    if current['scenario_id']!=JOB or not child or (reaction is not None and child!=reaction):
        raise ValueError('选择已进入反应阶段的完整项目任务')
    status=db.read_manifest(project,child)['status']
    if action=='stop' and current['status']=='RUNNING' and status in ('QUEUED','RUNNING'):
        (db.run_dir(project,child)/'stop.request').touch()
    elif action=='resume' and current['status']=='INTERRUPTED' and status=='INTERRUPTED':
        (db.run_dir(project,job)/'stop.request').unlink(missing_ok=True)
        (db.run_dir(project,child)/'stop.request').unlink(missing_ok=True)
        db.update_run(project,job,status='QUEUED',error=None)
    else:
        raise ValueError('项目任务状态不支持该操作')


def restored_reaction(reg, job, outputs, plan_id, stage_ids, *, openlb_flow=None):
    flow,grid,run=(outputs[k]['run'] for k in ('hydraulics','chemgrid','reactions'))
    owned=[]
    for run_id in (flow,grid,run):
        m=reg.store.read_manifest(reg.project_id,run_id)
        if m['project_id']!=reg.project_id or m['run_id']!=run_id:
            raise ValueError('项目恢复所需的阶段归属不匹配')
        owned.append(m)
    flow_row,g,r=owned
    expected=[(g,history.INPUT,'chemgrid'),(r,history.RUN,'reactions')]
    if openlb_flow:
        if flow!=openlb_flow or flow_row['scenario_id']!=openlb_transport.SCENARIO:
            raise ValueError('检查点不属于冻结的 OpenLB 流场。')
    else:
        expected.append((flow_row,FLOW,'hydraulics'))
    if any(m['scenario_id']!=scenario or m['parameters'].get('stage_identity')!=stage_ids[key] or
           (m.get('scientific_validity') or {}).get('state') in ('INVALID','SUPERSEDED')
           for m,scenario,key in expected):
        raise ValueError('项目恢复所需的已冻结阶段身份不匹配')
    if (flow_row['status']!='COMPLETED' or g['status']!='COMPLETED' or
            g['parameters'].get('source_run_id')!=flow or r['status']!='INTERRUPTED' or
            r['parameters'].get('project_pipeline_job')!=job or
            r['parameters'].get('source_run_id')!=plan_id or r['parameters'].get('source_grid_run_id')!=grid or
            r.get('completed_stage_index') is None):
        raise ValueError('项目恢复必须使用本任务的有效原生检查点')
    registered_input(reg,flow,openlb_transport.QUALIFICATION if openlb_flow else REVIEW)
    return run


def _bind_worker_reaction_identity(db, project, job, cfg, current, snapshot, ids):
    """Bind an explicitly expected reaction identity after a stale UI preview."""
    submitted = current['parameters']['stage_identities']
    if (snapshot is None or current.get('pipeline_plan') or current.get('pipeline_outputs')
            or cfg['hydraulics']['backend'] != 'petsc' or cfg['feedback']['mode'] != coupling_options.FINE
            or cfg.get('expected_reaction_stage_identity') != ids['reactions']
            or snapshot['stage_identities'] != submitted
            or snapshot['configuration_sha256'] != identity(cfg)
            or snapshot['reaction_engine_sha256'] != engine_sha256()
            or any(submitted.get(k) != ids[k] for k in ('hydraulics', 'chemgrid'))):
        raise ValueError('已冻结输入发生变化')
    required = {str(path.relative_to(ROOT)) for path in (
        Path(__file__), Path(history.__file__), HYD/'run_hydraulics.py', HYD/'darcy_petsc.py',
        APP/'gui/project_worker.py', *history.coupled_code_paths(cfg))}
    if not required <= snapshot['code_sha256'].keys():
        raise ValueError('提交快照缺少计算进程所用的源码')
    verification = dict(submitted=submitted, verified_worker=ids,
                        configuration_sha256=identity(cfg), code_sha256=snapshot['code_sha256'],
                        reaction_engine_sha256=snapshot['reaction_engine_sha256'])
    db.save_diagnostic(project,job,'worker_stage_identity.json',verification)
    db.update_run(project,job,worker_stage_identities=ids)


def new_history(db,project,job,grid,cfg,configured,ids):
    chem=cfg['chemistry']
    mode=cfg['feedback']['mode']
    if uses_coupled_config(cfg):
        configured['project_coupling']=dict(job=job,configuration_sha256=identity(cfg))
    from .coarse_feedback import MODES as coarse_modes

    modes={'R0':'native_R0','RQ':'project_RQ',coupling_options.FINE:'project_R1_fine',
           coupling_options.CLASS_MATERIAL:'project_class_material'}|coarse_modes
    plan=history.save_plan(db,project,grid,f'用户配置 {job}',chem['events'],modes[mode],
        chem['updates_per_event'],configured=configured,
        cycle_repetitions=chem.get('cycle_repetitions'))
    plan_id=plan['run']
    reaction=history.queue_history(db,project,plan_id,stage_identity=ids['reactions'],project_job=job)
    return plan_id,reaction


def execute(db,project,job):
    reg=WorkflowRegistry(db,project)
    # Global budget, shared with the candidate native history worker. Each
    # pipeline runs PETSc and RM sequentially.
    with _path_lock(db.root/'v250_native_compute',wait_for_slot=True):
        current=db.read_manifest(project,job)
        if current['status']!='QUEUED' or current['scenario_id']!=JOB:
            raise ValueError('选择已登记的用户任务')
        db.update_run(project,job,status='RUNNING',pid=os.getpid())
        outputs=current.get('pipeline_outputs',{})
        plan_id=current.get('pipeline_plan')
        continuing=plan_id is not None
        try:
            cfg=history._read(reg,job,'diagnostics/project_configuration.json')
            validated=validate(reg,cfg)
            cfg,_,_,_,_,configured,ids,inputs=validated
            if hold:=reaction_policy.launch_hold(cfg['chemistry'],local_material='class_model' in cfg):
                raise ValueError(hold)
            openlb_flow=inputs.get('registered_openlb_run')
            if current['parameters']['configuration_sha256']!=identity(cfg):
                raise ValueError('已冻结输入发生变化')
            snapshot=db.run_dir(project,job)/'diagnostics'/EXECUTION
            execution=None
            if snapshot.is_file():
                execution=history._read(reg,job,'diagnostics/'+EXECUTION)
                if any(sha256_file(ROOT/file)!=digest for file,digest in execution['code_sha256'].items()):
                    raise ValueError('提交后求解入口发生变化，请从已冻结配置重新预览')
                if cfg['resources'].get('chemistry_backend')=='mpi':
                    from .mpi_reaction_transport import launcher_arguments

                    if execution['launch'].get('chemistry_argv')!=launcher_arguments():
                        raise ValueError('提交后 MPI 化学启动器发生变化，请重新预览')
            expected=current.get('worker_stage_identities',current['parameters']['stage_identities'])
            if expected!=ids:
                _bind_worker_reaction_identity(db,project,job,cfg,current,execution,ids)
            if not continuing and 'openlb_native_preflight' in cfg:
                from . import openlb_preflight

                evidence = openlb_preflight.run(ROOT, db.run_dir(project, job),
                                                cfg['openlb_native_preflight'], cfg['resources']['ranks'])
                db.save_diagnostic(project, job, 'openlb_native_preflight.json', evidence)
            if continuing:
                reaction=restored_reaction(reg,job,outputs,plan_id,ids,openlb_flow=openlb_flow)
            else:
                if openlb_flow:
                    flow=openlb_flow
                    reused=True
                else:
                    with (db.run_dir(project,job)/'logs/petsc.log').open('ab') as log:
                        existing=reusable(reg,FLOW,ids['hydraulics'],REVIEW)
                        flow=existing or make_flow(reg,validated,log)
                    reused=bool(existing or checked_archive(ids['hydraulics']))
                outputs['hydraulics']=dict(run=flow,reused=reused)
                db.update_run(project,job,pipeline_outputs=outputs)
                existing=reusable(reg,history.INPUT,ids['chemgrid'],'fields/initial_grid.npz',upstream=flow)
                grid=existing or make_grid(reg,validated,flow)
                outputs['chemgrid']=dict(run=grid,reused=bool(existing))
                db.update_run(project,job,pipeline_outputs=outputs)
                reaction=reusable(reg,history.RUN,ids['reactions'],'diagnostics/history_result.json',upstream=grid)
                outputs['reactions']=dict(run=reaction,reused=bool(reaction))
                if not reaction:
                    plan_id,reaction=new_history(db,project,job,grid,cfg,configured,ids)
                    outputs['reactions']['run']=reaction
                    db.update_run(project,job,pipeline_outputs=outputs,pipeline_plan=plan_id)
            if continuing or not outputs['reactions']['reused']:
                if (db.run_dir(project,job)/'stop.request').exists():
                    (db.run_dir(project,reaction)/'stop.request').touch()
                history.run_history(db,project,reaction,threads=cfg['resources']['workers'],
                                    capture_native_failures=cfg['resources'].get('archive_native_failure',False))
                state=db.read_manifest(project,reaction)['status']
                if state=='INTERRUPTED':
                    db.update_run(project,job,status='INTERRUPTED',pid=None)
                    return
                if state!='COMPLETED':
                    raise ValueError('反应链未达到完整执行状态')
            db.save_diagnostic(project,job,'project_result.json',dict(outputs=outputs,configuration=identity(cfg),
                stage_identity=ids,plan=plan_id, status='COMPLETED'))
            db.update_run(project,job,status='COMPLETED',pid=None,pipeline_outputs=outputs,pipeline_plan=plan_id)
        except Exception as error:
            db.update_run(project,job,status='FAILED',pid=None,error=str(error),pipeline_outputs=outputs)
            raise
