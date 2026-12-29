"""Compile stand-alone PhreeqcRM CT requests from frozen physical inputs."""
from copy import deepcopy
from pathlib import Path

import numpy as np

from geochemistry.rc3.runtime import engine_sha256
from .ct_verification_store import hashfile
from .gem_system import fingerprint, require
from . import gem_amr,gem_design as gd,gem_rates,rm_precipitation,rm_throughflow,step_clock,rm_resolution
from .rm_ht_database import extend, database, params, VERSION, names
from .rm_ht_cell import calibrate, TRACE_RULE
from .rm_ht_reaction import Reactor, BURST_RULE, WATER_RULE, WARM_RULE


def implementation():
    return {f:hashfile(Path(__file__).with_name(f)) for f in (
        'rm_ht_plan.py','rm_ht_database.py','rm_ht_reaction.py','rm_ht_cell.py',
        'rm_ht_ct.py','gem_amr.py','gem_kinetics.py','gem_production.py',
        'common_feedback.py','gem_contact_limits.py','runtime_checkpoint.py',
        'interface_domains.py','class_material.py','ct_throats.py','gem_coupling_clock.py','gem_wetted.py',
        'rm_cycle.py','rm_cycle_contact.py','rm_precipitation.py','rm_throughflow.py','rm_contact.py',
        'step_clock.py','gem_rates.py','rm_resolution.py','ct_feedback.py')}


def compatible(request):
    """Accept current plans and explicitly recorded transitions for frozen plans."""
    current=implementation()
    plan=request['plan']
    model=plan['model']
    frozen=model['rm_implementation']
    if 'residence' in model and (model['residence']!=rm_throughflow.policy()
            or plan['mineral_kinetics'].get('passage') or request['kind']!='history'):
        return False
    if frozen==current:
        return model.get('precipitation') == rm_precipitation.policy(model,plan['mineral_kinetics'])
    import json
    record=json.loads(Path(__file__).with_name('rm_ht_numerical_revision.json').read_bytes())
    # Pin the dispatch change independently. A legacy request cannot opt in
    # at restart, and a new request must carry the complete phase policy.
    base=record['numerical_hashes']
    dispatch=record['legacy_dispatch_hashes']
    closure=record['closure_hashes']
    residence={**base,**dispatch,**closure,**record['residence_hashes']}
    rolling=record['rolling_faces']
    contact=record['parcel_contact']
    framework=record['contact_framework']
    clock=record['bounded_clock']
    shared=record['step_clock']
    recovery=record['contact_recovery']
    trace=record['master_activity']
    clay=record['illite_equilibrium']
    adaptive=record['adaptive_residence']
    water=record['feed_speciation']
    resolution=record['phase_resolution']
    pre_clay={**residence,**rolling['hashes'],**contact['hashes'],**framework['hashes'],
              **clock['hashes'],**shared['hashes'],**recovery['hashes'],**trace['hashes']}
    pre_adaptive={**pre_clay,**clay['hashes']}
    if (set(dispatch)!={'rm_ht_plan.py','rm_ht_reaction.py','rm_ht_ct.py','rm_precipitation.py'}
            or set(closure)!={'rm_ht_plan.py','rm_ht_cell.py','rm_ht_reaction.py','gem_production.py',
                              'common_feedback.py','ct_throats.py'}
            or set(rolling['hashes'])!={'gem_production.py','rm_ht_plan.py'}
            or contact['version']!=rm_throughflow.LEGACY_CONTACT
            or set(contact['hashes'])!={'rm_ht_plan.py','rm_ht_ct.py','rm_ht_reaction.py',
                                        'rm_cycle_contact.py','rm_throughflow.py','common_feedback.py'}
            or framework['version']!=rm_throughflow.CONTACT_RULE
            or framework['site_rule']!=rm_precipitation.SITE_RULE
            or set(framework['hashes'])!=set(contact['hashes'])|{'gem_production.py','rm_contact.py','rm_precipitation.py'}
            or clock['version']!=rm_throughflow.CLOCK_RULE
            or set(clock['hashes'])!={'gem_production.py','rm_throughflow.py','rm_ht_plan.py','common_feedback.py'}
            or shared['version']!=step_clock.VERSION
            or set(shared['hashes'])!=set(clock['hashes'])|{'step_clock.py','rm_contact.py','rm_cycle_contact.py'}
            or recovery['version']!=BURST_RULE
            or set(recovery['hashes'])!={'rm_ht_reaction.py','rm_ht_ct.py','rm_ht_plan.py'}
            or trace['version']!=TRACE_RULE
            or set(trace['hashes'])!={'rm_ht_cell.py','rm_ht_plan.py'}
            or clay['version']!=rm_precipitation.ILLITE_RULE
            or set(clay['hashes'])!={'gem_rates.py','rm_ht_database.py','rm_ht_plan.py',
                                      'rm_precipitation.py','rm_ht_reaction.py'}
            or adaptive['version']!=rm_throughflow.ADAPTIVE_RULE
            or set(adaptive['hashes'])!={'gem_production.py','rm_cycle_contact.py','rm_ht_plan.py',
                    'rm_throughflow.py','rm_ht_database.py','rm_ht_cell.py','rm_ht_reaction.py','rm_ht_ct.py'}
            or water['version']!=WATER_RULE
            or set(water['hashes'])!={'rm_ht_reaction.py','rm_ht_ct.py','rm_ht_plan.py',
                                      'rm_cycle_contact.py','rm_throughflow.py'}
            or resolution['version']!=rm_resolution.VERSION
            or resolution['warm']!=WARM_RULE or resolution['cost']!=rm_throughflow.COST_RULE
            or set(resolution['hashes'])!=set(water['hashes'])|{'rm_resolution.py','common_feedback.py','ct_feedback.py'}
            or current != {**pre_adaptive,**adaptive['hashes'],**water['hashes'],**resolution['hashes']}):
        return False
    if frozen==pre_adaptive:
        return (fingerprint(request) in adaptive['controls'] and len(model['phases'])==24
                and 'residence' in model
                and model.get('precipitation')==rm_precipitation.policy(model,plan['mineral_kinetics']))
    if frozen==pre_clay:
        return (fingerprint(request) in clay['controls'] and len(model['phases'])==23
                and model.get('precipitation')==rm_precipitation.policy(model,plan['mineral_kinetics']))
    # Only these original requests may add face output to rolling checkpoints.
    # Keep the frozen model and its checkpoint identity unchanged.
    if 'residence' in model:
        return (frozen==residence and fingerprint(request) in rolling['requests']
                and model.get('precipitation')==rm_precipitation.policy(model,plan['mineral_kinetics']))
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
    """Keep historical runs on their original sampling rule."""
    from .ct_verification_store import load
    from .rm_cycle import STEP_END, VERSION as algorithm
    if request['kind']!='history' or request['plan'].get('mineral_kinetics',{}).get('passage'):
        return None
    require(compatible(request),'Incompatible reaction policy')
    if 'residence' in request['plan']['model']:
        return rm_throughflow.VERSION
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


def set_phase_weights(model,weights):
    if weights is not None:
        require('residence' in model,'Mineral priorities require throughflow refinement')
        rm_resolution.policy(dict(model,phase_error_weights=weights))
        model['phase_error_weights']=deepcopy(weights)


def compile_request(parent,*,phase_error_weights=None):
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
    if not plan['mineral_kinetics'].get('passage'):
        m['residence']=rm_throughflow.policy()
    set_phase_weights(m,phase_error_weights)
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
    if 'phase_error_weights' in m:
        require('residence' in m and m['rm_implementation']==implementation(),'Unsupported mineral priorities')
        rm_resolution.policy(m)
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
        if len(m['phases'])==24:
            from . import ht_illite
            require(ht_illite.verify(t,m['phases']),'Invalid equilibrium illite thermodynamics')
        require(meta['version']==VERSION and t['P_Pa']>t['Psat_Pa'] and 498.15<=t['T_K']<=613.15
                and fingerprint(database(t,m['phases'],meta['gamma'],meta['correction']))==meta['identity']
                and all(v['system']==fingerprint([meta['identity'],v['inventory']]) for v in item['waters'].values()),
                'Wrong temperature, database or feed inventory')
    return p
