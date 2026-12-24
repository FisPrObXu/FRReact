"""Restartable CT step control for the finite-rate model only."""
from math import isclose, isfinite

import numpy as np

from .gem_system import require

VERSION='frreact.ct-reaction-clock/1'
PASSAGE='frreact.ct-advective-interval/1'


def passage_profile(max_turnover):
    return dict(version=PASSAGE,max_turnover=max_turnover,minimum_s=60.)


def check_passage(rule):
    require(isinstance(rule,dict) and set(rule)=={'version','max_turnover','minimum_s'}
            and rule['version']==PASSAGE and rule['minimum_s']==60.
            and type(rule['max_turnover']) in (float,int) and 0.<rule['max_turnover']<=1.,
            'Invalid throughflow step controls')


def advective_step(rule,flow,pore,wanted):
    """Limit the transport/chemistry splitting interval using the last
    committed effective pore space and the *next* discharge schedule.
    This is independent of the internal BDF and PETSc error tests.
    """
    check_passage(rule)
    require(all(isfinite(x) and x>0 for x in (flow,pore,wanted)),'Bad CT passage duration')
    cap=pore*rule['max_turnover']/flow
    require(cap>=2*rule['minimum_s'],'Throughflow not resolved at minimum step')
    return min(wanted,float(int(cap)))


def check_delivery(rule,proof):
    check_passage(rule)
    require(isinstance(proof,dict) and type(proof.get('turnover')) in (float,int)
            and 0.<proof['turnover']<=rule['max_turnover']*(1.+1.e-5),
            'CT transport step spans too many pore volumes')


def check_interval(rule,interval,flow):
    """Validate the same passage on forward commit and independent recovery."""
    if rule is not None:
        check_passage(rule)
    require(all(type(interval.get(k)) in (float,int) and isfinite(interval[k])
                for k in ('start_s','duration_s','end_s'))
            and isinstance(interval.get('transport'),dict),'Missing kinetic interval')
    start,dt=interval['start_s'],interval['duration_s']
    if interval['end_s']==0:
        require(start==dt==0 and not interval['transport'],'Unexpected transport at A0')
        return
    proof=interval['transport'].get('throughflow')
    if rule is not None:
        check_delivery(rule,proof)
    require(isinstance(proof,dict) and start>=0 and dt==interval['end_s']-start
            and dt>0. and (rule is None or dt>=rule['minimum_s'])
            and proof.get('elapsed_s')==dt and isfinite(flow) and flow>0
            and isclose(proof.get('net_inlet_m3_s',0.),flow,rel_tol=1.e-5)
            and isclose(proof.get('net_volume_m3',0.),dt*proof['net_inlet_m3_s'],
                        rel_tol=1.e-12),'Inconsistent advective clock or discharge')


def check_feedback(interval,feedback):
    if not interval['end_s']:
        return
    proof=interval['transport']['throughflow']
    pore=feedback.get('pore_before_m3',0.)
    require(pore>0 and proof==feedback.get('throughflow') and
            isclose(proof['net_volume_m3']/pore,proof['turnover'],rel_tol=1.e-11)
            and feedback.get('reaction_clock',{}).get('duration_s')==interval['duration_s']
            and feedback.get('cumulative_water_per_rock',-1.)>=proof['inlet_water_per_initial_rock']>0.,
            'Changed kinetic clock or throughflow ledger')


def limits(original,rule=None):
    # Retain the declared first-day trial and stage ceiling. Resolve early
    # transients below a day without changing the legacy equilibrium clock.
    if rule is not None:
        check_passage(rule)
        return dict(original,minimum_s=rule['minimum_s'])
    return dict(original,minimum_s=original['minimum_s']/64.)


def indicators(before,after,previous,now):
    """Use extensive solid turnover, not a ratio to a vanishing mineral."""
    reacted=abs(after.stock-before.stock)*before.vm
    bulk=before.volume.sum(1)
    change=np.divide(reacted.sum((1,2)),bulk,out=np.zeros_like(bulk),where=bulk>0)
    k0,k1=previous['effective_K_m2'],now['effective_K_m2']
    require(k0>0 and k1>0,'Throughflow lost')
    return dict(max_cell_reacted_fraction=float(change.max()),
                permeability_change=float(abs(k1-k0)/k0))


def controller(last,metrics,dt,limit,*,rejected=False):
    """A bounded PI proposal from the previous two *committed* changes.

    These design targets bound growth, not the chemistry acceptance tests.
    A rejected trial cannot affect the parent's controller state.
    """
    load=max(metrics['max_cell_reacted_fraction']/.02,metrics['permeability_change']/.05,1.e-8)
    require(isfinite(load) and isfinite(dt) and dt>0.,'Invalid reaction step feedback')
    if last is not None:
        require(last['version']==VERSION and isfinite(last['load']) and last['load']>0
                and type(last['hold']) is int and 0<=last['hold']<=2,'Invalid reaction clock')
    hold=2 if rejected else max(0,last['hold']-1) if last else 0
    prior=last['load'] if last else load
    factor=max(.25,min(1. if hold else 2.,.9*load**(-.65)*prior**.2))
    wanted=max(limit['minimum_s'],min(limit['maximum_s'],dt*factor))
    return dict(version=VERSION,load=load,hold=hold,duration_s=dt,next_s=wanted,**metrics)


def next_dt(record,previous,limit):
    require(record.get('version')==VERSION and record['duration_s']==previous
            and limit['minimum_s']<=record['next_s']<=limit['maximum_s'],
            'Mismatched kinetic step recommendation')
    return record['next_s']


def amr_step(record,prior,interval,report,*,diagnostic_only=False):
    """Use actual discharged compositions and solid extents to bound PI growth.

    Compare like intervals before acceleration. A rate drop while enlarging
    the step can be a splitting artefact. Never extrapolate reacted amounts.
    """
    dt=record['duration_s']
    transported=interval['transport']
    outlet=np.asarray(transported['outlet_mol'][1:],float)
    inlet=np.asarray(transported['inlet_mol'][1:],float)
    require(np.isfinite(outlet).all() and np.isfinite(inlet).all(),'Nonfinite CT boundary totals')
    mineral=np.subtract(report['precipitated_mol'],report['dissolved_mol'])/dt
    discharge=transported['throughflow']['net_volume_m3']
    require(discharge>0,'AMR step has no throughflow')
    record.update(mineral_mol_s=mineral.tolist(),
                  effluent_mol_m3=(outlet/discharge).tolist(),
                  inlet_mol_m3=(inlet/discharge).tolist(),
                  discharge_m3_s=discharge/dt)
    peak=max(report['peak_capacity_fraction'])
    proposal=record['next_s']
    reason='PI'
    if prior is None or 'mineral_mol_s' not in prior or not isclose(
            prior['discharge_m3_s'],discharge/dt,rel_tol=1.e-5):
        proposal=min(proposal,dt)
        reason='new_feed'
    else:
        previous=np.asarray(prior['mineral_mol_s'])
        minerals=float(np.linalg.norm(mineral-previous)/
                       max(np.linalg.norm(mineral),np.linalg.norm(previous),1.e-30))
        here=outlet/discharge
        there=np.asarray(prior['effluent_mol_m3'])
        incoming=inlet/discharge
        # Exclude solvent H and O from the magnitude normalization.
        names=transported['names'][1:]
        mask=np.asarray([name not in ('H','O') for name in names])
        scale=np.maximum.reduce([abs(here),abs(there),abs(incoming)])
        chemistry=float(np.linalg.norm((here-there)[mask])/max(np.linalg.norm(scale[mask]),1.e-30))
        record.update(phase_rate_change=minerals,effluent_change=chemistry)
        if minerals>.50 or chemistry>.10:
            proposal=min(proposal,dt)
            reason='transient'
        elif minerals>.20 or chemistry>.025:
            proposal=min(proposal,1.3*dt)
            reason='varying'
    record['peak_capacity']=peak
    if peak>.90 and (prior is None or peak>prior.get('peak_capacity',0.)+.01):
        proposal=min(proposal,dt)
        reason='limited_capacity'
    record.update(next_s=proposal,limiter=reason)
    if report.get('engine')=='PhreeqcRM':
        record['turnover']=transported['throughflow']['turnover']
        if not diagnostic_only:
            recover_growth(record,prior)
    return record


def flushed_growth(record,prior):
    """Test rate sensitivity after quiet commits, without extrapolating mass.

    A growth probe costs at most a 5% interval increase. Compare rates to
    their pre-probe values, then return to the reference duration if rates
    or effluent respond sharply. A probe is a real accepted reaction, not
    a substitute for a refinement test at the same end time.
    """
    dt=record['duration_s']
    record['flushed_cutback']=True
    cooldown=prior.get('probe_wait',6)
    require(type(cooldown) is int and 2<=cooldown<=96,'Invalid probe wait')
    steady=(record['hold']==0 and record['limiter']=='PI'
            and record.get('load',1.)<.25 and record.get('phase_rate_change',1.)<.012
            and record.get('effluent_change',1.)<.002)
    age=prior.get('quiet_commits',0)+1 if steady else 0
    reference=prior.get('probe_reference_s')
    if reference is None and prior.get('flushed_cutback'):
        # Also assess a first diagnostic probe from a pre-upgrade restart.
        reference=prior.get('duration_s')
    if record['hold']==2:
        cooldown=6
    if reference and dt>reference*(1.+1.e-8) and not record['hold']:
        if not steady:
            record.update(next_s=min(record['next_s'],reference),limiter='rate_sensitive',
                          quiet_commits=0,probe_wait=min(96,2*cooldown))
            return
        cooldown=2
        age=0
    record.update(quiet_commits=age,probe_wait=cooldown)
    if record['next_s']<=dt:
        return
    if steady and prior.get('flushed_cutback') and dt<prior.get('duration_s',0.)*(1.-1.e-8):
        # An exact output time may shorten a quiet interval. Only recover
        # within the PI envelope and never undo a physical rejection.
        record.update(next_s=min(record['next_s'],prior['duration_s']),
                      limiter='recover_interval',quiet_commits=0)
        return
    if steady and age>=cooldown:
        record.update(next_s=min(record['next_s'],1.05*dt),limiter='rate_probe',
                      probe_reference_s=dt,quiet_commits=0)
    else:
        record.update(next_s=dt,limiter='flushed_cutback')


def recover_growth(record,prior):
    """Damp repeated failed doubling. Only committed steps age the guard.

    During retry the runner halves dt. Twice the successful dt is a proxy
    for the rejected scale, not an error estimate. Forget across feeds.
    """
    from transport_runtime.contract import LIMITS
    record['growth_policy']='rm-cutback/3'
    if prior is None or record['limiter']=='new_feed':
        return
    dt=record['duration_s']
    # Once a cutback still passes a whole pore volume, equal rates at
    # equal dt do not establish that another increase resolves chemistry.
    # In a flushed cell equilibrium can consume one liquid inventory per
    # split, even while multiple volumes of feed have crossed the grid.
    # Limit growth until a small increase demonstrates a stable response.
    if (record.get('turnover',0.)>=1. and any(record['mineral_mol_s']) and
            (record['hold']==2 or prior.get('hold') in (1,2)
             or prior.get('flushed_cutback'))):
        flushed_growth(record,prior)
        return
    if record['hold']==2:
        record.update(cutback_reference_s=dt,steps_since_cut=0)
        return
    if 'cutback_reference_s' in prior:
        reference=prior['cutback_reference_s']
        age=prior['steps_since_cut']+1
    elif prior.get('hold') in (1,2):
        # A pre-upgrade checkpoint still has a valid committed hold counter.
        reference=prior['duration_s']
        age=3-prior['hold']
    else:
        return
    require(isfinite(reference) and 0.<reference and type(age) is int and age>=1,'Invalid recovery history')
    if age>6:
        return
    record.update(cutback_reference_s=reference,steps_since_cut=age)
    if record['limiter'] in ('limited_capacity','transient'):
        return
    target=record['next_s']
    if (age==1 and record['hold']==1 and record['load']<.25
            and record['phase_rate_change']<.1 and record['effluent_change']<.01):
        # A second quiet step at full domain resolution can leave the hold
        # early. Never outrun the unconstrained PI recommendation.
        pi=.9*record['load']**(-.65)*prior['load']**.2
        target=min(dt*min(pi,1.3),LIMITS['maximum_s'])
    ceiling=reference*(1.3,1.5,1.65,1.8,1.9,2.1)[age-1]
    target=min(target,max(dt,ceiling))
    if target!=record['next_s']:
        record.update(next_s=target,limiter='cutback_ramp')


def permanent_failure(exc):
    """Shrinking the physical interval cannot fix a changed archive or model."""
    return any(k in str(exc) for k in (
        'Changed kinetic archive','Wrong kinetic contact input','Changed kinetic engine',
        'Noncanonical kinetic aqueous record','Wrong intermediate aqueous system',
        'Wetted surface differs','Wetted film area mismatch','Changed CT',
        'Changed hydraulic state','Parent changed during reaction','Wrong kinetic aqueous basis',
        'Different mineral kinetics','Different surface or kinetic calibration',
        'Changed kinetic model or rate library','No directed path through the CT sample'))
