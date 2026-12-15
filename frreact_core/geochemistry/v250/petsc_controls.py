"""Numerical controls shared by v2.5 configuration, templates and PETSc."""
import math


DEFAULTS = {
    'max_iterations': 2000,
    'aggregation_smoothing_steps': 1,
    'aggregation_threshold': 0.0,
    'square_graph': 1,
    'level_max_iterations': 2,
}


def normalize(value):
    if not isinstance(value, dict) or set(value) - DEFAULTS.keys():
        raise ValueError('PETSc 数值设置须使用已登记的字段')
    settings = DEFAULTS | value
    for key, limits in {
        'max_iterations': (1, 100000),
        'aggregation_smoothing_steps': (0, 10),
        'square_graph': (0, 10),
        'level_max_iterations': (1, 50),
    }.items():
        lower, upper = limits
        if type(settings[key]) is not int or not lower <= settings[key] <= upper:
            raise ValueError(f'PETSc {key} 须为 {lower} 至 {upper} 的整数')
    threshold = settings['aggregation_threshold']
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('PETSc aggregation_threshold 须在 0 至 1 之间')
    settings['aggregation_threshold'] = float(threshold)
    return settings


def gamg(settings):
    return dict(agg_nsmooths=settings['aggregation_smoothing_steps'],
                threshold=settings['aggregation_threshold'], square_graph=settings['square_graph'],
                levels_max_iterations=settings['level_max_iterations'])


def from_archive(hydraulic_solver):
    """Recover the recorded settings from the previous numerical snapshot schema."""
    if hydraulic_solver.get('ksp') != 'cg' or hydraulic_solver.get('pc') != 'gamg':
        raise ValueError('冻结的水力记录不是 CG/GAMG')
    options = hydraulic_solver.get('gamg') or {}
    if options.get('sym_graph',1) != 1:
        raise ValueError('冻结的 GAMG 对称图设置无法重现')
    try:
        return normalize(dict(max_iterations=hydraulic_solver['max_iterations'],
            aggregation_smoothing_steps=options['agg_nsmooths'],
            aggregation_threshold=options['threshold'], square_graph=options['square_graph'],
            level_max_iterations=options['levels_max_iterations']))
    except KeyError as exc:
        raise ValueError('冻结的 PETSc 设置缺少原生数值字段') from exc
