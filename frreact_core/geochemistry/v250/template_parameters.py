"""Portable parameter modules for the executable v2.5 project pipeline."""
from copy import deepcopy
import math
import re

from geochemistry.rc3.fluids import database, master_species, solution_block
from project_results.label_layers import valid_label_key
from . import coupling_options, finite_phase_model, openlb_transport, petsc_controls, phase_database, reaction_policy, regional_pipeline
from . import cadence as clock, history, mineral_basis, project_pipeline as pipeline

MODULES = {
    'structure': '结构解释',
    'petrophysics': '岩石物性',
    'protolith': '原岩说明',
    'mineral_inventory': '有限矿物库存',
    'hydraulic': '水力',
    'fluid_composition': '流体端元',
    'reaction': '反应',
    'multiscale_grid': '多尺度网格',
    'thermal': '热条件',
    'hydrothermal_history': '水热事件',
    'coupling': '耦合',
    'computing_resources': '计算资源',
    'visualization': '可视化',
}
CLASS_MODULES = {'structure', 'petrophysics', 'mineral_inventory'}
CHEMISTRY_FIELDS = {
    'fluid_composition': ('fluids', 'initial_fluid'),
    'reaction': ('database', 'equilibrium_phases', 'updates_per_event', 'reaction_interval_s',
                 'kinetic_phases', 'gas_screen', 'kinetic_integrator', 'equilibrium_scaling', 'kinetic_controls',
                 'implicit_transport_substeps', 'initial_liquid_relaxation_s', reaction_policy.FIELD,
                 'phase_profile', 'inert_phases', 'si_diagnostic_phases', 'dissolve_only_phases','mineral_order',
                 mineral_basis.DATABASE_VOLUMES),
    'multiscale_grid': ('factor','regional_transport','shared_face_transport'),
    'hydrothermal_history': ('events', 'cycle_repetitions'),
}
VISUALIZATION = {'view': 'minus_x', 'cut_x_fraction': 0., 'class_opacity': .42}
HYDRAULIC_FIELDS = ('backend', 'axis', 'boundary', 'delta_p_Pa', 'absolute_pressure_Pa',
                    'viscosity_Pa_s', 'density_kg_m3', 'rtol')
PETSC_CONTROLS = 'petsc_controls'
CLASS_COUPLING_FIELDS = ('class_model','material_rows','database',mineral_basis.DATABASE_VOLUMES)
RECIPE_FIELDS = {'recipe_id', 'database_id', 'temperature_C', 'absolute_pressure_Pa',
                 'pH', 'pe', 'solution_units', 'density_kg_L', 'analytical_component_totals',
                 'source', 'charge_balance_component', 'DIC_mol_L', 'alkalinity_eq_L',
                 'prepared_solution_raw', 'prepared_solution_sha256'}
EVENT_FIELDS = ('name', 'feed', 'temperature_C', 'duration_s', 'absolute_pressure_Pa')
FRAME_EVENT_FIELDS = ('name', 'feed', 'temperature_C', 'frames', 'absolute_pressure_Pa')


def take(data, keys):
    return {key: deepcopy(data[key]) for key in keys if key in data}


def exact(value, keys):
    if not isinstance(value,dict) or set(value)!=set(keys):
        raise ValueError('模板字段与受支持的参数清单不相符')


def fraction(v):
    if type(v) not in (int, float) or not 0 <= v <= 1:
        raise ValueError('分数必须介于 0 和 1')


def string(v, max_length=240):
    if not isinstance(v,str) or not 0<len(v.strip())<=max_length:
        raise ValueError('缺少有效的模板文本')


def integer(v, maximum):
    if type(v) is not int or not 1<=v<=maximum:
        raise ValueError('模板整数参数超出适用范围')


def validate_module(kind, value):
    if not isinstance(value,dict) or not value:
        raise ValueError('模块必须是非空 JSON 对象')
    if kind in CLASS_MODULES:
        if any(not valid_label_key(k) for k in value):
            raise ValueError('模板类别必须以有效的原生标签 ID 标识')
        for v in value.values():
            if kind=='structure':
                string(v)
            elif kind=='petrophysics':
                exact(v,('phi','K_m2',*(k for k in ('storage_phi','transport_active') if k in v)))
                if 'transport_active' in v and type(v['transport_active']) is not bool:
                    raise ValueError('流动水域归属需使用布尔值')
                fraction(v['phi'])
                if 'storage_phi' in v:
                    fraction(v['storage_phi'])
                if not (v.get('transport_active') is False and type(v['K_m2']) in (int,float) and v['K_m2']==0.):
                    pipeline.positive(v['K_m2'],maximum=1.)
            else:
                if not isinstance(v,dict) or any(not re.fullmatch(r'[A-Za-z0-9_()+.:-]{1,100}', p) for p in v):
                    raise ValueError('库存模板含无效矿相标识')
                for amount in v.values():
                    fraction(amount)
                if v and not math.isclose(sum(v.values()),1.,rel_tol=0,abs_tol=1e-12):
                    raise ValueError('非空的固体体积分数之和必须为 1')
    elif kind=='protolith':
        extended=mineral_basis.DATABASE_VOLUMES in value
        extra=('database',mineral_basis.DATABASE_VOLUMES) if extended else ()
        exact(value,('inventory_source',*extra))
        string(value['inventory_source'],600)
        if extended:
            phase_database.volume_declarations(value['database'],value[mineral_basis.DATABASE_VOLUMES])
    elif kind=='hydraulic':
        expected=(*HYDRAULIC_FIELDS,PETSC_CONTROLS) if PETSC_CONTROLS in value else HYDRAULIC_FIELDS
        exact(value,expected)
        if (value['backend'] not in ('petsc',regional_pipeline.BACKEND,openlb_transport.BACKEND)
                or value['boundary']!='fixed_head_closed_sides'
                or value['axis'] not in (('x',) if value['backend']==openlb_transport.BACKEND else ('x','y','z'))):
            raise ValueError('模板水力后端或边界与原生项目入口不兼容')
        if value['backend']!='petsc' and value['rtol']!=1e-10:
            raise ValueError('此水力后端保留 PETSc 默认 rtol')
        if PETSC_CONTROLS in value:
            if value['backend']!='petsc':
                raise ValueError('PETSc 数值设置只用于原生 PETSc 后端')
            if value[PETSC_CONTROLS] != petsc_controls.normalize(value[PETSC_CONTROLS]):
                raise ValueError('水力模板须保存全部 PETSc 数值设置')
        for key in HYDRAULIC_FIELDS[3:-1]:
            pipeline.positive(value[key])
        pipeline.positive(value['rtol'],maximum=1e-7)
    elif kind=='fluid_composition':
        exact(value,CHEMISTRY_FIELDS[kind])
        fluids=value['fluids']
        if not isinstance(fluids,dict) or not 1<=len(fluids)<=16 or value['initial_fluid'] not in fluids:
            raise ValueError('模板必须指定可用端元和初始流体')
        ids={recipe.get('database_id') for recipe in fluids.values() if isinstance(recipe,dict)}
        if len(ids)!=1 or not ids<=set(phase_database.SUPPORTED):
            raise ValueError('端元模板必须使用同一已登记的 LLNL 或 Thermoddem 数据库')
        for key,recipe in fluids.items():
            string(key,80)
            if not isinstance(recipe,dict) or set(recipe)-RECIPE_FIELDS:
                raise ValueError('可移植端元仅允许受支持的化学参数')
            if recipe['recipe_id']!=key:
                raise ValueError('模板流体标识必须匹配端元名称')
            solution_block(recipe,1,master_species(database(recipe['database_id'])[0]))
    elif kind=='reaction':
        expected=CHEMISTRY_FIELDS[kind]
        exact(value,(*expected[:3],*(key for key in expected[3:] if key in value)))
        if 'reaction_interval_s' in value:
            clock.validate_period(value['reaction_interval_s'])
        if value['database'] not in phase_database.SUPPORTED:
            raise ValueError('选择已登记的 LLNL 或 Thermoddem 数据库')
        if value['database']==phase_database.THERMODDEM:
            phase_database.aliases(value['database'],mineral_basis.SUPPORTED)
        if 'gas_screen' in value:
            expected_gas='thermoddem_si' if value['database']==phase_database.THERMODDEM else 'llnl_ideal'
            if value['gas_screen'].get('mode')!=expected_gas:
                raise ValueError('气相筛查模式须与实际生产数据库匹配')
        if 'implicit_transport_substeps' in value:
            from .implicit_transport import normalize as implicit_substeps

            implicit_substeps(value['implicit_transport_substeps'])
        if 'initial_liquid_relaxation_s' in value:
            pipeline.positive(value['initial_liquid_relaxation_s'],maximum=86400.)
        phases=value['equilibrium_phases']
        if not phases or not isinstance(phases,list) or len(phases)!=len(set(phases)):
            raise ValueError('模板平衡相未登记或有重复')
        basis=mineral_basis.for_config({'chemistry':value})
        if 'kinetic_phases' in value:
            finite_phase_model.normalize_kinetics(value['kinetic_phases'],basis,phases)
        phase_database.phase_modes(value,basis)
        finite_phase_model.kinetic_controls(value)
        finite_phase_model.equilibrium_scaling(value,value['database'])
        if 'gas_screen' in value:
            finite_phase_model.normalize_gas_screen(value['gas_screen'])
        reaction_policy.normalize(value)
        integer(value['updates_per_event'],16)
    elif kind=='multiscale_grid':
        from . import directed_faces
        keys=('factor',*(key for key in CHEMISTRY_FIELDS[kind][1:] if key in value))
        exact(value,keys)
        integer(value['factor'],65535)
        if 'regional_transport' in value:
            regional_pipeline.normalize(value['regional_transport'])
        if (directed_faces.OPTION in value
                and ('regional_transport' in value
                     or value[directed_faces.OPTION] not in (directed_faces.NET,directed_faces.DIRECTED))):
            raise ValueError('共用格对流方式需要独立的有效选择')
    elif kind=='hydrothermal_history' and 'frame_duration_s' in value:
        exact(value,('events','frame_duration_s'))
        dt=value['frame_duration_s']
        if type(dt) not in (int,float) or not math.isfinite(dt) or dt<=0.:
            raise ValueError('按帧模板需要有效的原生帧时长')
        events=value['events']
        if not isinstance(events,list) or not 1<=len(events)<=32:
            raise ValueError('按帧模板应有 1 至 32 个事件')
        for event in events:
            exact(event,FRAME_EVENT_FIELDS)
            string(event['name'],100)
            string(event['feed'],80)
            integer(event['frames'],65535)
            pipeline.positive(event['absolute_pressure_Pa'])
            t=event['temperature_C']
            if type(t) not in (int,float) or not 0.<=t<=300.:
                raise ValueError('按帧事件温度超出登记范围')
    elif kind in ('hydrothermal_history','thermal'):
        if kind=='thermal' and isinstance(value,dict) and 'spatial' in value:
            from .spatial_heat import normalize as normalize_heat

            exact(value,('events','spatial'))
            if value['spatial']!=normalize_heat(value['spatial']):
                raise ValueError('空间热模板须包含实际生效的全部参数')
        else:
            exact(value,('events','cycle_repetitions') if kind=='hydrothermal_history' and 'cycle_repetitions' in value else ('events',))
        events=value['events']
        if not isinstance(events,list) or not 1<=len(events)<=32:
            raise ValueError('模板应有 1 至 32 个事件')
        for entry in events:
            if kind=='thermal':
                exact(entry,('name','temperature_C'))
            else:
                if not isinstance(entry,dict) or set(entry)-set(EVENT_FIELDS) or set(EVENT_FIELDS[:4])-set(entry):
                    raise ValueError('事件包含未知字段或缺少必填项')
                pipeline.positive(entry['duration_s'],minimum=0.000999,
                                  maximum=math.inf if 'cycle_repetitions' in value else 3600)
                if entry['feed'] is not None:
                    string(entry['feed'],80)
                if 'absolute_pressure_Pa' in entry:
                    pipeline.positive(entry['absolute_pressure_Pa'])
            string(entry['name'],100)
            if type(entry['temperature_C']) not in (int,float) or not 0<=entry['temperature_C']<=300:
                raise ValueError('事件温度超出当前项目执行器范围')
        if kind=='hydrothermal_history' and 'cycle_repetitions' in value:
            from .event_schedule import CycleSchedule

            CycleSchedule(events,value['cycle_repetitions'],merge_wrap=False)
    elif kind=='coupling':
        coupling_options.normalize({k:v for k,v in value.items() if k not in CLASS_COUPLING_FIELDS})
        extended=mineral_basis.DATABASE_VOLUMES in value
        if extended!=('database' in value) or (extended and 'class_model' not in value):
            raise ValueError('数据库扩展矿相须绑定逐类配置和所用数据库')
        if ('class_model' in value)!=('material_rows' in value) or (value['mode']==coupling_options.CLASS_MATERIAL)!=('class_model' in value):
            raise ValueError('类别耦合模板缺少资格、目标或逐类初态')
        if 'class_model' in value:
            from .class_material import validate

            extra=mineral_basis.database_volumes(value.get('database'),value.get(mineral_basis.DATABASE_VOLUMES,{}))
            basis=mineral_basis.SUPPORTED|extra
            validate(dict(classes=value['material_rows'],class_model=value['class_model'],
                          chemistry={'equilibrium_phases':list(basis)}),basis)
    elif kind=='computing_resources' and set(value)=={'workers'}:
        integer(value['workers'],16)
    elif kind=='computing_resources':
        optional=tuple(key for key in ('chemistry_backend','archive_native_failure') if key in value)
        exact(value,('ranks','workers',*optional))
        if type(value.get('archive_native_failure',False)) is not bool:
            raise ValueError('失败现场留存须是布尔参数')
        integer(value['ranks'],30)
        integer(value['workers'],30)
        backend=value.get('chemistry_backend','openmp')
        if backend not in ('openmp','mpi') or (backend=='mpi' and value['workers']!=1):
            raise ValueError('化学计算资源须为 OpenMP 或每 rank 单线程的 MPI')
    elif kind=='visualization':
        exact(value,VISUALIZATION)
        if value['view'] not in ('oblique','minus_x'):
            raise ValueError('未知的场景视角')
        pipeline.positive(value['class_opacity'],minimum=.04999,maximum=1.)
        pipeline.positive(value['cut_x_fraction'],minimum=-1e-12,maximum=.9)
    else:
        raise ValueError('未知模板模块')


def split(cfg, selected):
    """Export only executable parameters and keep physical geometry in the recipient."""
    values = {}
    for kind in selected:
        if kind=='structure':
            value={key:row['role'] for key,row in cfg['classes'].items()}
        elif kind=='petrophysics':
            value={key:take(row,('phi','K_m2','storage_phi','transport_active')) for key,row in cfg['classes'].items()}
        elif kind=='mineral_inventory':
            value={key:deepcopy(row['solid_volume_fractions']) for key,row in cfg['classes'].items()}
        elif kind=='protolith':
            value=take(cfg,('inventory_source',))
            if cfg['chemistry'].get(mineral_basis.DATABASE_VOLUMES):
                value.update(take(cfg['chemistry'],('database',mineral_basis.DATABASE_VOLUMES)))
        elif kind=='hydraulic':
            value=take(cfg['hydraulics'],(*HYDRAULIC_FIELDS,PETSC_CONTROLS))
        elif kind in CHEMISTRY_FIELDS:
            value=take(cfg['chemistry'],CHEMISTRY_FIELDS[kind])
            if kind=='fluid_composition':
                value['fluids']={key:take(recipe,RECIPE_FIELDS) for key,recipe in value['fluids'].items()}
            if kind=='hydrothermal_history':
                value['events']=[take(row,EVENT_FIELDS) for row in value['events']]
        elif kind=='thermal':
            value={'events':[take(row,('name','temperature_C')) for row in cfg['chemistry']['events']]}
            if 'thermal' in cfg:
                from .spatial_heat import normalize as normalize_heat

                value['spatial']=normalize_heat(cfg['thermal'])
        elif kind=='coupling':
            value=take(cfg['feedback'],coupling_options.KEYS)
            if 'class_model' in cfg:
                value.update(class_model=deepcopy(cfg['class_model']),
                             material_rows={k:take(r,('phi','storage_phi','material')) for k,r in cfg['classes'].items()})
                if cfg['chemistry'].get(mineral_basis.DATABASE_VOLUMES):
                    value.update(take(cfg['chemistry'],('database',mineral_basis.DATABASE_VOLUMES)))
        elif kind=='computing_resources':
            value=take(cfg['resources'],('ranks','workers','chemistry_backend','archive_native_failure'))
        elif kind=='visualization':
            value=VISUALIZATION | take(cfg.get('visualization',{}),VISUALIZATION)
        else:
            raise ValueError('未知模板模块')
        validate_module(kind,value)
        values[kind]=value
    return values


def matching_classification(cfg, binding, project):
    return (binding.get('project')==project and binding.get('classification')==cfg.get('classification_version')
            and binding.get('layer')==cfg.get('layer'))


def class_correspondence(cfg, value, binding, mapping, project):
    if mapping:
        return mapping
    return {key:key for key in value} if matching_classification(cfg,binding,project) else {}


def apply(cfg, modules, binding, mapping, confirmed, *, project):
    """Apply selected modules. Class bindings travel only through explicit correspondence."""
    result=deepcopy(cfg)
    issues=[]
    inventory_sources=binding.get('class_inventory_sources',{})
    for kind in (*[m for m in MODULES if m!='thermal'], 'thermal'):
        if kind not in modules:
            continue
        value=deepcopy(modules[kind])
        if kind in ('protolith','coupling') and value.get(mineral_basis.DATABASE_VOLUMES):
            chemistry=result['chemistry']
            if chemistry['database']!=value.pop('database'):
                issues.append('矿相模板的扩展矿相使用不同数据库')
                continue
            extra=value.pop(mineral_basis.DATABASE_VOLUMES)
            current=chemistry.get(mineral_basis.DATABASE_VOLUMES,{})
            if any(current[p]['molar_volume_cm3_mol']!=extra[p]['molar_volume_cm3_mol'] for p in current.keys()&extra.keys()):
                issues.append('模板与目标工程使用不同的矿相摩尔体积')
                continue
            chemistry[mineral_basis.DATABASE_VOLUMES]=extra|current
            if 'mineral_order' in chemistry:
                chemistry['mineral_order']=list(dict.fromkeys([*chemistry['mineral_order'],*extra]))
        if kind in CLASS_MODULES:
            correspondence=class_correspondence(cfg,value,binding,mapping,project)
            if (not correspondence or (mapping and not confirmed)
                    or any(k not in result['classes'] or v not in value for k,v in correspondence.items())):
                issues.append(f'{MODULES[kind]}需要明确确认目标类别到模板类别的映射')
                continue
            for key,source in correspondence.items():
                row=result['classes'][key]
                if kind=='structure':
                    row['role']=value[source]
                elif kind=='petrophysics':
                    row.pop('storage_phi',None)
                    row.pop('transport_active',None)
                    row.update(value[source])
                else:
                    row['solid_volume_fractions']=value[source]
                    row['inventory_source']=inventory_sources.get(source,'旧模板未保存该类库存来源')
        elif kind=='protolith':
            if value['inventory_source']!=result['inventory_source']:
                for row in result['classes'].values():
                    row.setdefault('inventory_source',result['inventory_source'])
            result['inventory_source']=value['inventory_source']
        elif kind=='hydraulic':
            result['hydraulics']=value
        elif kind in CHEMISTRY_FIELDS:
            if kind=='hydrothermal_history' and 'frame_duration_s' in value:
                issues.append('请在第 9 页选取原生 OpenLB 窗口以应用按帧历史模板')
                continue
            if kind=='reaction':
                for key in CHEMISTRY_FIELDS['reaction'][3:]:
                    if key not in value:
                        result['chemistry'].pop(key,None)
            if kind=='multiscale_grid':
                for key in CHEMISTRY_FIELDS[kind][1:]:
                    if key not in value:
                        result['chemistry'].pop(key,None)
            if kind=='hydrothermal_history' and 'cycle_repetitions' not in value:
                result['chemistry'].pop('cycle_repetitions',None)
            result['chemistry'].update(value)
        elif kind=='thermal':
            events=result['chemistry']['events']
            if [e['name'] for e in events]!=[e['name'] for e in value['events']]:
                issues.append('按阶段给定的温度必须匹配目标事件名称和顺序')
                continue
            for event, merged in zip(events,value['events'],strict=True):
                event['temperature_C']=merged['temperature_C']
            if 'spatial' in value:
                result['thermal']=value['spatial']
            else:
                result.pop('thermal',None)
        elif kind=='coupling':
            if 'class_model' in value:
                rows=value.pop('material_rows')
                rules=value.pop('class_model')
                correspondence=class_correspondence(cfg,rows,binding,mapping,project)
                if (set(correspondence)!=set(result['classes']) or (mapping and not confirmed)
                        or any(src not in rows for src in correspondence.values())):
                    issues.append('逐类反馈须为每个目标 CT 类别确认来源类别')
                    continue
                rules['precipitation']={p:{dst:deepcopy(sites[src]) for dst,src in correspondence.items() if src in sites}
                                        for p,sites in rules['precipitation'].items()}
                result['class_model']=rules
                for dst,src in correspondence.items():
                    result['classes'][dst]['material']=deepcopy(rows[src]['material'])
            elif 'class_model' in result:
                result.pop('class_model')
                for row in result['classes'].values():
                    row.pop('material',None)
            result['feedback']=value
        elif kind=='computing_resources':
            if 'ranks' not in value:
                issues.append('此计算资源模块用于已登记的原生 OpenLB 按帧窗口')
                continue
            result['resources']=value
        elif kind=='visualization':
            result['visualization']=value
    return result,issues
