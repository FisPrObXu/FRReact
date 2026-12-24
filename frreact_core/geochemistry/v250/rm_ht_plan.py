"""Compile stand-alone PhreeqcRM CT requests from frozen physical inputs."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from geochemistry.rc3.runtime import engine_sha256
from .ct_verification_store import hashfile
from .gem_system import fingerprint, require
from . import gem_amr,gem_design as gd,gem_rates,rm_precipitation
from .rm_ht_database import extend, database, params, VERSION, names
from .rm_ht_cell import calibrate
from .rm_ht_reaction import Reactor


def implementation():
    return {f:hashfile(Path(__file__).with_name(f)) for f in (
        'rm_ht_plan.py','rm_ht_database.py','rm_ht_reaction.py','rm_ht_cell.py',
        'rm_ht_ct.py','gem_amr.py','gem_kinetics.py','gem_production.py',
        'common_feedback.py','gem_contact_limits.py','runtime_checkpoint.py',
        'interface_domains.py','class_material.py','ct_throats.py','gem_coupling_clock.py','gem_wetted.py',
        'rm_cycle.py','rm_cycle_contact.py','rm_precipitation.py')}


def compatible(request):
    """Allow only a recorded numerical revision of the five original plans."""
    current=implementation()
    plan=request['plan']
    model=plan['model']
    frozen=model['rm_implementation']
    if frozen==current:
        return model.get('precipitation') == rm_precipitation.policy(model,plan['mineral_kinetics'])
    import json
    record=json.loads(Path(__file__).with_name('rm_ht_numerical_revision.json').read_bytes())
    # Pin the dispatch change independently. A legacy request cannot opt in
    # at restart, and a new request must carry the complete phase policy.
    base=record['numerical_hashes']
    dispatch=record['legacy_dispatch_hashes']
    closure=record['closure_hashes']
    if (set(dispatch)!={'rm_ht_plan.py','rm_ht_reaction.py','rm_ht_ct.py','rm_precipitation.py'}
            or set(closure)!={'rm_ht_plan.py','rm_ht_cell.py','rm_ht_reaction.py','gem_production.py',
                              'common_feedback.py','ct_throats.py'}
            or current != {**base,**dispatch,**closure}):
        return False
    if 'precipitation' in model:
        return (frozen=={**base,**dispatch} and fingerprint(request) in record['closure_requests']
                and model['precipitation']==rm_precipitation.policy(model,plan['mineral_kinetics']))
    if frozen==base:
        return True
    return (record['source_hashes']==frozen and
            fingerprint(request) in record['requests'] and
            all(base[k]==v for k,v in frozen.items()
                if k not in ('gem_production.py','rm_ht_plan.py','rm_ht_reaction.py','common_feedback.py',
                             'gem_amr.py')))


def production_policy(request):
    """Use the recorded policy for registered histories and step-end for new HT histories."""
    from .ct_verification_store import load
    from .rm_cycle import STEP_END, VERSION as algorithm
    if request['kind']!='history' or request['plan'].get('mineral_kinetics',{}).get('passage'):
        return None
    require(compatible(request),'Incompatible reaction policy')
    record=load(Path(__file__).with_name('rm_ht_numerical_revision.json'))
    policy=record.get('renewal')
    if policy is None or fingerprint(request) not in policy['requests']:
        return STEP_END if 'precipitation' in request['plan']['model'] else None
    require(policy['version'] in (algorithm,STEP_END) and set(policy['requests'])<=set(record['requests']),
            'Unrecognized production reaction selection')
    return policy['version']


def production_renewal(request):
    from .rm_cycle import VERSION
    return production_policy(request)==VERSION


def config(p):
    m=p['model']
    result=dict(table=p['table'],phases=m['phases'],keys=m['components'][1:],spec=gem_rates.policy(p))
    if 'precipitation' in m:
        result['precipitation']=m['precipitation']
    return result


def compile_request(parent):
    d=deepcopy(parent)
    plan=d['plan']
    m=plan['model']
    require(m['chemistry_engine']=='GEMS3K' and gd.aqueous_initialization(plan)
            and gem_rates.policy(plan)['integrator']==gem_amr.VERSION and d['kind']=='history',
            'Requires a frozen wetted CT history')
    d.update(schema=VERSION,source_request=fingerprint(parent),engine_sha256=engine_sha256())
    plan['schema']=VERSION
    m.update(chemistry_engine='PhreeqcRM',system=VERSION,mode='finite-Ti(IV)',
             rm_implementation=implementation())
    m['precipitation']=rm_precipitation.policy(m,plan['mineral_kinetics'])
    for item in [plan,*plan['points'].values()]:
        t=item['table']=extend(item['table'])
        w=item['waters']
        ab=params(t,w['W'])
        keys=m['components'][1:]
        phases=m['phases']
        corrections=calibrate(t,phases,keys,ab,w['G'])
        t['rm_ht'].update(correction=corrections,gamma=list(ab))
        t['rm_ht']['identity']=fingerprint(database(t,phases,ab,corrections))
        item.pop('template',None)
        item['systems']={k:dict(point=t['rm_ht']['identity']) for k in item['permissions']}
        c=Reactor(dict(table=t,keys=keys,phases=phases,spec=plan['mineral_kinetics']))
        for label,water in w.items():
            z=np.array([water['inventory'].get(k,0.) for k in keys])
            state=c.solve(z)
            kg=z@np.array([t['kg_mol'][k] for k in keys])
            water.pop('native')
            water.update(free_water_mol=state.water,ionic_strength=state.ionic_strength,
                      density_kg_m3=kg/state.volume,solution_m3=state.volume,pH=state.ph,
                      charge_mol_eq=state.checks[1],checks=state.checks.tolist(),
                      chloride_mol_kg=water['inventory']['Cl']/(state.water*c.cell.a['H2O(aq)']['mass_kg_mol']),
                      system=fingerprint([t['rm_ht']['identity'],water['inventory']]))
        hydraulics=gd.hydraulic_reference(t,w['W'])
        if item is plan:
            plan['physical']['config']['hydraulics'].update(hydraulics)
        else:
            item['hydraulics']=hydraulics
    d['model_sha256']=fingerprint(plan)
    d['revision']='rev_'+d['model_sha256'][:16]
    d['database_sha256']=database_identity(plan)
    verify(d)
    return d


def database_identity(plan):
    return fingerprint([plan['table']['rm_ht']['identity'],
                        {k:v['table']['rm_ht']['identity'] for k,v in plan['points'].items()}])


def verify(request):
    p=request['plan']
    m=p['model']
    require(compatible(request) and request['schema']==VERSION==p['schema']==m['system'] and
            m['chemistry_engine']=='PhreeqcRM' and m['scope']=='CT_PRODUCTION' and
            m['transport_backend']=='PETSc' and m['components'][0]=='water_tracer'
            and len(m['components'])==len(names)+1 and set(m['components'][1:])==set(names)
            and gd.aqueous_initialization(p) and gem_rates.policy(p)['integrator']==gem_amr.VERSION
            and request['engine_sha256']==engine_sha256() and request['model_sha256']==fingerprint(p),
            'Invalid PhreeqcRM history or stale database')
    require(request['revision']=='rev_'+request['model_sha256'][:16]
            and request['database_sha256']==database_identity(p),'Invalid RM revision')
    for k,item in p['inputs'].items():
        require(hashfile(Path(item['path']))==item['sha256'],'Changed CT input '+k)
    gd.require_ct_permissions(m)
    clock=0
    seen=set()
    for stage in request['schedule']:
        key=stage.get('point')
        item=p['points'][key] if key else p
        t=item['table']
        require(stage['start_s']==clock<stage['end_s'] and stage['bath'] in item['waters']
                and stage.get('temperature_C',t['T_K']-273.15)+273.15==t['T_K']
                and stage.get('pressure_Pa',t['P_Pa'])==t['P_Pa'],'Changed CT schedule')
        if key:seen.add(key)
        clock=stage['end_s']
    require(seen==set(p['points']),'Orphan point')
    for item in [p,*p['points'].values()]:
        t=item['table']
        meta=t['rm_ht']
        require(meta['version']==VERSION and t['P_Pa']>t['Psat_Pa'] and 498.15<=t['T_K']<=613.15
                and fingerprint(database(t,m['phases'],meta['gamma'],meta['correction']))==meta['identity']
                and all(v['system']==fingerprint([meta['identity'],v['inventory']]) for v in item['waters'].values()),
                'Wrong temperature, database or feed inventory')
    return p
