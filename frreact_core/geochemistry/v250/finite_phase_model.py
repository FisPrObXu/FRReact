"""Explicit finite phase kinetics and ideal-gas admissibility for native histories."""
import math

import numpy as np
from scipy.special import logsumexp

from geochemistry.rc3 import kinetic_options
from geochemistry.rc3.kinetic_laws import LAW, compile_surface_rate
from geochemistry.rc3.reaction import ReactionInput, ReactionModule, Scaling

KINETIC_INTEGRATORS=('rk','cvode')
EQUILIBRIUM_SCALINGS=('diagonal',)
DIAGONAL_SCALING='KNOBS\n -diagonal_scale true\nEND\n'

GASES=('H2(g)','CH4(g)','CO2(g)','H2S(g)','H2O(g)','O2(g)')
RATE=('rate_mol_m2_s','growth_rate_mol_m2_s','activation_energy_J_mol','reference_temperature_K',
      'area_exponent','substrate_area_m2','nucleation_saturation_ratio','absolute_tolerance_mol','use_saturation')
PROPERTIES=('area_m2_per_mol','provenance',*RATE)
NUMERICS='KNOBS\n -iterations 500\n -diagonal_scale true\n -convergence_tolerance 1e-10\nEND\n'


def configured(chemistry):
    return 'kinetic_phases' in chemistry or 'gas_screen' in chemistry


def kinetic_integrator(settings):
    method=settings.get('kinetic_integrator','rk')
    if method not in KINETIC_INTEGRATORS:
        raise ValueError('动力学积分器须为 rk 或 cvode')
    if method=='cvode' and not settings.get('kinetic_phases'):
        raise ValueError('选择 CVODE 前请先声明有限动力学相')
    return method


def kinetic_controls(settings):
    """Return the options that change the native model's default input deck."""
    declared=settings.get('kinetic_controls',{})
    if 'kinetic_controls' in settings and not settings.get('kinetic_phases'):
        raise ValueError('动力学积分参数需要至少一个有限动力学相')
    return kinetic_options.overrides(kinetic_integrator(settings),declared)


def equilibrium_scaling(settings, database_id):
    mode=settings.get('equilibrium_scaling')
    if 'equilibrium_scaling' not in settings:
        return None
    if mode not in EQUILIBRIUM_SCALINGS or database_id!='thermoddem_v1_10':
        raise ValueError('对角平衡缩放只适用于已登记的 Thermoddem 求解器')
    return mode


def normalize_kinetics(specs, phases, equilibrium):
    if not isinstance(specs,dict) or not specs or set(specs)-set(phases) or set(specs)&set(equilibrium):
        raise ValueError('选择已登记且未重复设为平衡的有限动力学相')
    result={}
    for phase,row in specs.items():
        if not isinstance(row,dict) or set(row)!=set(PROPERTIES):
            raise ValueError(f'{phase} 动力学须声明速率、面积、单位依据和积分参数')
        text=row['provenance']
        flag=row['use_saturation']
        if not isinstance(text,str) or not 0<len(text.strip())<=1000 or type(flag) is not bool:
            raise ValueError(f'{phase} 动力学需要明确参数依据和是否使用饱和度')
        values={}
        for key in set(PROPERTIES)-{'provenance','use_saturation'}:
            value=row[key]
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError(f'{phase} 动力学参数 {key} 必须是有限数字')
            values[key]=float(value)
        if (values['area_m2_per_mol']<0. or values['reference_temperature_K']<=0. or
                values['rate_mol_m2_s']>0. and values['area_m2_per_mol']==0. and values['substrate_area_m2']==0.):
            raise ValueError(f'{phase} 动力学面积或参考温度无效')
        numbers={k:(flag if k=='use_saturation' else values[k]) for k in RATE}
        compile_surface_rate({'kinetic_parameters':numbers|{'reference_inventory_mol':1.}},
                             phase,values['area_m2_per_mol'],1.)
        result[phase]=values|{'provenance':text.strip(),'use_saturation':flag}
    return result


GAS_SCREEN_MODES=('llnl_ideal','thermoddem_si')


def normalize_gas_screen(value):
    if (not isinstance(value,dict) or set(value)!={'mode','species','pressure_rtol'}
            or value['mode'] not in GAS_SCREEN_MODES):
        raise ValueError('气相筛查需声明理想气体模式（llnl_ideal 或 thermoddem_si）、气体集合和压力相对容差')
    selected=value['species']
    if (not isinstance(selected,list) or not selected or
            any(not isinstance(v,str) or v not in GASES for v in selected) or len(selected)!=len(set(selected))):
        raise ValueError('选择已核对的气体相（两个数据库都定义了 CO2/H2O/H2/H2S/CH4/O2 气体），相名不可重复')
    rtol=value['pressure_rtol']
    if type(rtol) not in (float,int) or not math.isfinite(rtol) or not 0.<=rtol<=1e-5:
        raise ValueError('气相筛查压力相对容差应为 0 至 1e-5')
    return dict(mode=value['mode'],species=selected,pressure_rtol=float(rtol))


def _reaction_input(phases, recipes, initial, equilibrium, kinetics, gas_screen,
                    stock, bulk, water, *, database_id, integrator='rk', scaling=None, controls=None,
                    precipitate=None, database_override=None):
    method=kinetic_integrator({'kinetic_integrator':integrator,'kinetic_phases':kinetics})
    if scaling is not None:
        equilibrium_scaling({'equilibrium_scaling':scaling},database_id)
    if gas_screen and database_id not in ('llnl','thermoddem_v1_10'):
        raise ValueError('The ideal gas screen is registered for the LLNL and Thermoddem databases only')
    definitions=[]
    area=np.zeros_like(stock)
    equilibrium=set(equilibrium)
    if precipitate is not None and (precipitate.shape!=stock.shape or precipitate.dtype!=bool):
        raise ValueError('Mineral site eligibility must match native cell and phase axes')
    for i,row in enumerate(stock):
        local={}
        for j,phase in enumerate(phases):
            if phase in equilibrium:
                permitted=precipitate is None or precipitate[i,j]
                if permitted or row[j]>0:
                    local[phase]={'reaction_mode':'equilibrium','dissolve_only':not permitted}
            elif phase in kinetics:
                spec=kinetics[phase]
                if row[j]>0. or spec['substrate_area_m2']>0.:
                    area[i,j]=row[j]*spec['area_m2_per_mol']
                    values={key:spec[key] for key in RATE}
                    values['reference_inventory_mol']=float(row[j]) if row[j]>0. else 1.
                    local[phase]={'reaction_mode':'kinetic','kinetic_law':LAW,'kinetic_parameters':values}
            elif row[j]>0.:
                local[phase]={'reaction_mode':'inert'}
        definitions.append(local)
    diagnostics=('-LA("e-")','TC')
    if gas_screen:
        diagnostics+=('PRESSURE',*(f'SI("{name}")' for name in gas_screen['species']))
    values = (database_id,recipes,[initial]*len(stock),Scaling.create(bulk,water,bulk/water),
              phases,stock,area,definitions)
    options = dict(stock_units=0,component_h2o=True,native_solution_scalars=True,
                   diagnostic_native_extra=diagnostics,component_basis_phases=phases,
                   kinetic_cvode=method=='cvode',kinetic_controls=controls,database_override=database_override)
    return values,options


def assembly_identity(**config):
    """Compile the native model identity of a cell span without opening a reactor."""
    values,options = _reaction_input(**config)
    return ReactionInput(*values,**options).model_identity()


def assemble(phases, recipes, initial, equilibrium, kinetics, gas_screen,
             stock, bulk, water, *, database_id, threads, integrator='rk', scaling=None, controls=None,
             precipitate=None, database_override=None):
    values,options = _reaction_input(phases,recipes,initial,equilibrium,kinetics,gas_screen,stock,bulk,water,
        database_id=database_id,integrator=integrator,scaling=scaling,controls=controls,
        precipitate=precipitate,database_override=database_override)
    engine = ReactionModule(*values,native_threads=threads,**options)
    if database_id=='llnl':
        engine.check(engine.rm.RunString(True,False,False,NUMERICS),'finite assemblage numerics')
    elif scaling=='diagonal':
        engine.check(engine.rm.RunString(True,False,False,DIAGONAL_SCALING),'Thermoddem equilibrium diagonal scaling')
    return engine


def gas_ratios(answer, config):
    extra=np.asarray(answer['native_extra'],float)
    pressure,fugacity=extra[:,2],extra[:,3:]
    if (fugacity.shape[1]!=len(config['species']) or np.any(~np.isfinite(pressure) | (pressure<=0.))
            or not np.isfinite(fugacity).all()):
        raise ValueError('Invalid gas equilibrium pressure diagnostics')
    total=logsumexp(fugacity*math.log(10.),axis=1)-np.log(pressure)
    if np.any(total>=math.log(np.finfo(float).max)):
        raise ValueError('Gas saturation exceeds the finite single-liquid calculation range')
    return np.exp(total)
