"""Canonical executable coupling parameters shared by templates and project submission."""
import math
from pathlib import Path

from .cadence import validate_period

FINE = 'R1-fine'
CLASS_MATERIAL = 'class-material'
COARSE_MODES = ('RQ-cal','R1-coarse')
CONNECTED_STORAGE = 'connected_compressible'
REACTION_SOURCE_ORDER = 'after_reaction'
NATIVE_SOLUTION_UPDATES = ('full_raw','targeted')
EXCHANGE_FIELDS = ('diffusion_m2_s','dispersivity_m')
KEYS = ('mode','rq_factor','feedback_interval_s','permeability_exponent',*EXCHANGE_FIELDS,'water_storage')


def _number(value, name, lo, hi=math.inf, *, zero=False):
    if (type(value) not in (float,int) or not math.isfinite(value)
            or value<lo or (not zero and value==lo) or value>hi):
        raise ValueError(f'{name} 超出支持范围')
    return float(value)


def normalize(feedback):
    if not isinstance(feedback,dict) or set(feedback)-set(KEYS):
        raise ValueError('耦合参数包含未知字段')
    mode=feedback.get('mode')
    if mode not in ('R0','RQ',*COARSE_MODES,FINE,CLASS_MATERIAL):
        raise ValueError('请选择已支持的项目水力反馈模式')
    result=dict(mode=mode,rq_factor=_number(feedback.get('rq_factor',1.),'RQ 倍率',0.))
    if mode==FINE:
        result.update(feedback_interval_s=validate_period(feedback['feedback_interval_s']),
            permeability_exponent=_number(feedback['permeability_exponent'],'孔渗指数',0.,10.))
    elif mode in COARSE_MODES:
        if 'feedback_interval_s' in feedback or result['rq_factor']!=1.:
            raise ValueError('粗格反馈在供液事件边界更新，倍率由该次计算得到')
        result['permeability_exponent']=_number(feedback.get('permeability_exponent',3.),'孔渗指数',0.,10.)
    elif 'feedback_interval_s' in feedback or 'permeability_exponent' in feedback:
        raise ValueError('仅局部反馈或校准反馈使用显式孔渗指数')
    for key,label in zip(EXCHANGE_FIELDS,('扩散系数','弥散长度'),strict=True):
        value=_number(feedback.get(key,0.),label,0.,zero=True)
        if mode==FINE or value:
            result[key]=value
    if 'water_storage' in feedback:
        spec=feedback['water_storage']
        required = {'mode','bulk_modulus_Pa','minimum_pressure_Pa'}
        storage_mode = spec.get('mode') if isinstance(spec, dict) else None
        if storage_mode == CONNECTED_STORAGE:
            required |= {'permeability_exponent'}
        optional = ({'relative_mass_tolerance','newton_iteration_limit','reaction_pressure_order','native_solution_update'}
                    if storage_mode == CONNECTED_STORAGE else set())
        if (storage_mode not in ('local_compressible', CONNECTED_STORAGE)
                or not required <= set(spec) <= required | optional):
            raise ValueError('指定动态单相储量模式与相应的体积模量、压力下限和孔渗参数')
        storage = dict(mode=storage_mode,
            bulk_modulus_Pa=_number(spec['bulk_modulus_Pa'],'水体积模量 Pa',0.),
            minimum_pressure_Pa=_number(spec['minimum_pressure_Pa'],'最小液相压力 Pa',0.))
        if storage_mode == CONNECTED_STORAGE:
            tolerance = _number(spec.get('relative_mass_tolerance',2e-11),'储量质量收敛阈值',
                                1e-14,2e-10,zero=True)
            iterations = spec.get('newton_iteration_limit',20)
            if type(iterations) is not int or not 2 <= iterations <= 100:
                raise ValueError('储量 Newton 迭代上限须为 2–100 的整数')
            storage.update(permeability_exponent=_number(spec['permeability_exponent'],'储量孔渗指数',0.,10.,zero=True),
                           relative_mass_tolerance=tolerance,newton_iteration_limit=iterations)
            if 'reaction_pressure_order' in spec:
                order=spec['reaction_pressure_order']
                if order not in ('before_reaction',REACTION_SOURCE_ORDER):
                    raise ValueError('请选择有效的连通压力耦合顺序')
                if order==REACTION_SOURCE_ORDER:
                    storage['reaction_pressure_order']=order
            if 'native_solution_update' in spec:
                method=spec['native_solution_update']
                if method not in NATIVE_SOLUTION_UPDATES or storage.get('reaction_pressure_order')!=REACTION_SOURCE_ORDER:
                    raise ValueError('原生溶液装载方式只随反应后压力闭合使用')
                if method!='full_raw':
                    storage['native_solution_update']=method
        result['water_storage'] = storage
    return result


def fixed_exchange_enabled(feedback):
    return (feedback.get('mode') in ('R0','RQ')
            and any(feedback.get(field,0.) for field in EXCHANGE_FIELDS))


def connected_storage(feedback):
    return feedback.get('water_storage', {}).get('mode') == CONNECTED_STORAGE


def post_reaction_storage(feedback):
    return feedback.get('water_storage', {}).get('reaction_pressure_order') == REACTION_SOURCE_ORDER


def solution_update(feedback):
    return feedback.get('water_storage', {}).get('native_solution_update','full_raw')


def code_paths(feedback):
    root = Path(__file__).resolve().parent
    names = ('coupling_options.py','feedback_cycle.py','fine_feedback.py',
             'water_capacity.py','directed_faces.py','cadence.py')
    if fixed_exchange_enabled(feedback):
        names += ('fixed_exchange.py',)
    if connected_storage(feedback):
        names += ('connected_storage.py', 'storage_redistribution.py')
    if post_reaction_storage(feedback):
        names += ('liquid_source_closure.py','pending_feed_state.py')
    return tuple(root/name for name in names)
