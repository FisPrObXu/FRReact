"""Use portable parameter modules with registered transient OpenLB windows."""

from copy import deepcopy
import math

from geochemistry.v200.simulation import registered_input

from . import finite_phase_model, history, mineral_basis, openlb_window_run, template_library, template_parameters
from .openlb_window_registry import DIAGNOSTIC, FIELD, SCHEMA, read


MODULES = ('fluid_composition', 'reaction', 'hydrothermal_history', 'computing_resources')
REACTION_FIELDS = ('database', 'equilibrium_phases', 'kinetic_phases', 'kinetic_integrator', 'kinetic_controls')


def _grid(reg, run):
    manifest = reg.run(run)
    if manifest['scenario_id'] != history.INPUT or manifest['status'] != 'COMPLETED':
        raise ValueError('请选择已登记并验收的 OpenLB 原生窗口')
    field, _ = registered_input(reg, run, FIELD)
    info, path = registered_input(reg, run, DIAGNOSTIC)
    grid = read(path)
    if grid.get('model_schema') != SCHEMA or grid['run'] != run or grid['project'] != reg.project_id:
        raise ValueError('所选网格没有可用的实测 OpenLB 帧记录')
    return grid, {f'results/{run}/{row["path"]}':row['sha256'] for row in (field, info)}


def _selection(data, available):
    selected = data.get('selected', list(available))
    if (not isinstance(selected,list) or not selected or len(selected)!=len(set(selected))
            or set(selected)-set(available)):
        raise ValueError('请选择按帧模式支持的模板模块')
    return selected


def _frame_modules(chemistry, events, dt, workers):
    allowed = {*REACTION_FIELDS, 'fluids', 'initial_fluid'}
    if set(chemistry)-allowed:
        raise ValueError('按帧回放的化学参数含有未使用的字段')
    return {
        'fluid_composition':template_parameters.take(chemistry,('fluids','initial_fluid')),
        'reaction':template_parameters.take(chemistry,REACTION_FIELDS) | {'updates_per_event':1},
        'hydrothermal_history':{'events':deepcopy(events), 'frame_duration_s':dt},
        'computing_resources':{'workers':workers},
    }


def _validate(modules, grid):
    for kind in MODULES:
        template_parameters.validate_module(kind,modules[kind])
    clock = modules['hydrothermal_history']
    resources = modules['computing_resources']
    reaction = modules['reaction']
    if 'frame_duration_s' not in clock or set(resources)!={'workers'}:
        raise ValueError('按帧回放需要帧分配和独立化学 worker 参数')
    if set(reaction)-{*REACTION_FIELDS,'updates_per_event'} or reaction['updates_per_event']!=1:
        raise ValueError('实测回放在初始平衡后每个帧事件更新反应一次')
    if not math.isclose(clock['frame_duration_s'],grid['step_duration_s'],rel_tol=1e-12,abs_tol=0.):
        raise ValueError('模板帧时长与目标原生窗口不一致')
    if sum(event['frames'] for event in clock['events']) != len(grid['frames']):
        raise ValueError('模板事件必须完整覆盖目标原生窗口帧数')
    return template_library.database_requirements(modules)


def _from_archive(reg, run):
    manifest = reg.store.read_manifest(reg.project_id,run)
    if manifest['status']!='COMPLETED':
        raise ValueError('请选择已完成的实测回放或登记计划')
    is_result = manifest['scenario_id']==history.RUN
    plan_run = manifest['parameters']['source_run_id'] if is_result else run
    if not is_result and manifest['scenario_id']!=history.PLAN:
        raise ValueError('请选择实测回放计划或完成的反应运行')
    ref, path = registered_input(reg,plan_run,openlb_window_run.PLAN_FILE)
    plan = read(path)
    if plan.get('hydraulic_feedback')!=openlb_window_run.MODE or plan['run']!=plan_run:
        raise ValueError('原计划与已登记的实测回放不兼容')
    grid, pins = _grid(reg,plan['source_run_id'])
    if mineral_basis.from_metadata(plan)!=mineral_basis.from_metadata(grid):
        raise ValueError('原计划的矿物口径与已登记的实测回放不兼容')
    plan_record = reg.store.read_manifest(reg.project_id,plan_run)
    if (plan_record['status']!='COMPLETED' or plan_record['scenario_id']!=history.PLAN
            or any(plan_record['input_hashes'].get(key)!=digest for key,digest in pins.items())):
        raise ValueError('原计划的水力窗口身份已改变')
    if is_result:
        pins[f'results/{plan_run}/{ref["path"]}'] = ref['sha256']
        if (manifest['parameters']['source_grid_run_id']!=grid['run']
                or any(manifest['input_hashes'].get(key)!=digest for key,digest in pins.items())):
            raise ValueError('已完成回放与原计划或窗口不一致')
    dt = grid['step_duration_s']
    begin = 0
    events = []
    for event in plan['events']:
        end = event['end_frame']
        frames = end-begin
        if (event['start_frame']!=begin or type(end) is not int or frames<1
                or not math.isclose(event['duration_s'],frames*dt,rel_tol=1e-12,abs_tol=0.)):
            raise ValueError('原阶段帧数、连续性或物理时长不一致')
        values = template_parameters.take(event,template_parameters.FRAME_EVENT_FIELDS)
        events.append(values | {'frames':frames})
        begin = end
    chemistry = dict(database=plan['database_id'], fluids=plan['fluid_library'],
        initial_fluid=plan['initial_fluid'], equilibrium_phases=plan['equilibrium_phases'],
        kinetic_phases=plan.get('kinetic_phases',{}), kinetic_integrator=finite_phase_model.kinetic_integrator(plan))
    if controls:=finite_phase_model.kinetic_controls(plan):
        chemistry['kinetic_controls']=controls
    modules = _frame_modules(chemistry,events,dt,plan['workers'])
    hashes = _validate(modules,grid)
    if hashes[plan['database_id']]!=plan['database_sha256']:
        raise ValueError('原回放数据库摘要与已登记数据库不一致')
    source = dict(project=reg.project_id,run=run,configuration_sha256=ref['sha256'])
    return modules,source,hashes


def save(reg, library, data):
    if source_run:=data.get('source_run'):
        modules,source,hashes = _from_archive(reg,source_run)
    else:
        grid, pins = _grid(reg,data['input_run'])
        modules = _frame_modules(data['chemistry'],data['events'],grid['step_duration_s'],data['workers'])
        hashes = _validate(modules,grid)
        source = dict(project=reg.project_id,run=grid['run'],configuration_sha256=pins[f'results/{grid["run"]}/{DIAGNOSTIC}'])
    selected = _selection(data,MODULES)
    values = {key:modules[key] for key in selected}
    db_ids = template_library.database_ids(values)
    return library.save(name=data['name'],modules=values,source=source,
                        database_sha256={db:hashes[db] for db in db_ids},
                        tags=['OpenLB','原生按帧回放'])


def preview(reg, row, data):
    grid, _ = _grid(reg,data['input_run'])
    current = _frame_modules(data['chemistry'],data['events'],grid['step_duration_s'],data['workers'])
    selected = _selection(data,row['modules'])
    if set(selected)-set(MODULES):
        raise ValueError('该模块需要在对应的通用工作台页面应用')
    template_library.verify_database_binding(row,selected)
    proposed = current | {key:row['modules'][key] for key in selected}
    _validate(proposed,grid)
    reaction = template_parameters.take(proposed['reaction'],REACTION_FIELDS)
    clock = proposed['hydrothermal_history']
    return dict(chemistry=proposed['fluid_composition'] | reaction,
        events=clock['events'],workers=proposed['computing_resources']['workers'],
        frame_duration_s=clock['frame_duration_s'],frames=len(grid['frames']),input_run=grid['run'],
        template={'id':row['id'],'version':row['version'],'sha256':row['sha256'],'selected':selected},
        changes=template_library.diff(current,proposed))


def bind_draft(reg, data):
    """Pin exact applied module values independently of subsequent template removal."""
    stamp = data['template_basis']
    template_parameters.exact(stamp,('id','version','sha256','selected'))
    if type(stamp['version']) is not int:
        raise ValueError('按帧计划需固定模板的数字版本')
    row = template_library.Library(reg.store).for_application(stamp['id'],stamp['version'])
    if row['sha256'] != stamp['sha256']:
        raise ValueError('按帧计划的模板版本摘要不一致')
    grid, pins = _grid(reg,data['input_run'])
    current = _frame_modules(data['chemistry'],data['events'],grid['step_duration_s'],data['workers'])
    selected = _selection(stamp,row['modules'])
    if set(selected)-set(MODULES) or any(current[key]!=row['modules'][key] for key in selected):
        raise ValueError('当前计划已修改，请重新预览或将参数另存为模板')
    template_library.verify_database_binding(row,selected)
    return dict(template=stamp,source=row['source'],modules={key:current[key] for key in selected},
                database_sha256=_validate(current,grid),input_run=grid['run'],input_hashes=pins)
