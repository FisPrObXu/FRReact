"""Validate and compile the native KINETICS integrator controls."""

DEFAULTS = {
    'rk': {'bad_step_max':500, 'runge_kutta_preferred':3},
    'cvode': {'bad_step_max':500, 'cvode_order':5, 'cvode_steps_per_call':100},
}

LIMITS = {
    'bad_step_max': 2147483647,
    'runge_kutta_preferred': 6,
    'cvode_order': 5,
    'cvode_steps_per_call': 2147483647,
}

NATIVE_KEYS = {
    'bad_step_max':'bad_step_max',
    'runge_kutta_preferred':'rk',
    'cvode_order':'cvode_order',
    'cvode_steps_per_call':'cvode_steps',
}


def effective(method, declared):
    defaults=DEFAULTS[method]
    if not isinstance(declared,dict) or set(declared)-set(defaults):
        raise ValueError('动力学积分参数不适用于所选积分器')
    for name,value in declared.items():
        if type(value) is not int or not 1<=value<=LIMITS[name]:
            raise ValueError(f'动力学参数 {name} 必须在 1–{LIMITS[name]} 范围内为整数')
    if 'runge_kutta_preferred' in declared and declared['runge_kutta_preferred'] not in (1,2,3,6):
        raise ValueError('显式 Runge–Kutta 模式须为 1、2、3 或 6')
    return defaults|declared


def overrides(method, declared):
    return {name:value for name,value in effective(method,declared).items()
            if value!=DEFAULTS[method][name]}


def deck_options(method, declared):
    prefix=' -cvode true\n' if method=='cvode' else ''
    return prefix+''.join(f' -{NATIVE_KEYS[name]} {value}\n'
                          for name,value in overrides(method,declared).items())
