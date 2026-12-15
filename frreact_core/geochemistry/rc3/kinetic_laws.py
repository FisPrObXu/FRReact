"""Finite mineral rate laws compiled into PhreeqcRM BASIC programs."""

import math


LAW='arrhenius_surface_saturation'


def _number(parameters,key,*,positive=False):
    value=float(parameters[key])
    if not math.isfinite(value) or value<0. or positive and value==0.:
        raise ValueError(f'invalid kinetic parameter: {key}')
    return value


def compile_surface_rate(definition,phase,area_internal,factor):
    """Bind physical area, reference stock and absolute tolerance to native units."""
    p=definition['kinetic_parameters']
    dissolution=_number(p,'rate_mol_m2_s')
    growth=_number(p,'growth_rate_mol_m2_s')
    activation=_number(p,'activation_energy_J_mol')
    temperature=_number(p,'reference_temperature_K',positive=True)
    exponent=_number(p,'area_exponent')
    reference=_number(p,'reference_inventory_mol',positive=True)*factor
    seed=_number(p,'substrate_area_m2')*factor
    threshold=_number(p,'nucleation_saturation_ratio')
    tol=_number(p,'absolute_tolerance_mol',positive=True)*factor
    saturation=p['use_saturation']
    if (not isinstance(saturation,bool) or threshold<1. or exponent>1. or
            growth>0. and (not saturation or seed<=0.)):
        raise ValueError('growth requires explicit saturation and nonzero substrate area')
    # PARAM(2) is area at the reference inventory, independent of substrate area.
    parms=(dissolution,area_internal,activation,temperature,exponent,reference,seed,growth,threshold,int(saturation))
    script=f"""10 moles = 0
20 arr = EXP(-PARM(3)/8.31446261815324*(1/TK-1/PARM(4)))
30 area = PARM(7)
40 IF M > 0 THEN area = area + PARM(2)*(M/PARM(6))^PARM(5)
50 IF PARM(10) = 0 THEN GOTO 110
60 sat = SR("{phase}")
70 IF sat < 1 THEN GOTO 100
80 IF M <= 0 AND sat <= PARM(9) THEN GOTO 200
90 moles = -PARM(8)*arr*area*(sat-1)*TIME
95 GOTO 200
100 moles = PARM(1)*arr*area*(1-sat)*TIME
105 GOTO 120
110 moles = PARM(1)*arr*area*TIME
120 IF M <= 0 THEN moles = 0
130 IF moles > M AND M > 0 THEN moles = M
200 SAVE moles"""
    return parms,tol,script
