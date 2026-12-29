"""Build distinct, dose-defined PhreeqcRM HT experiments from immutable CT controls."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from . import gem_conditions, gem_design, rm_ht_plan, rm_precipitation
from .gem_system import require, fingerprint, canonical
from .rm_ht_reaction import Reactor

# Hypotheses, expressed as millimoles of neutral additions per original kg H2O.
# The water inventory includes all atoms including the redox equivalents of sulphate.
SALT = {'HCl':dict(H=1, Cl=1), 'NaCl':dict(Na=1,Cl=1), 'KCl':dict(K=1,Cl=1),
        'CaCl2':dict(Ca=1,Cl=2), 'MgCl2':dict(Mg=1,Cl=2), 'SiO2':dict(Si=1,O=2),
        'Na2SO4':dict(Na=2,S=1,O=4), 'CO2':dict(C=1,O=2), 'O2':dict(O=2)}
LEACH=dict(HCl=15.,NaCl=100.,KCl=2.,CaCl2=2.,MgCl2=1.,Na2SO4=.2,SiO2=8.,CO2=12.)
SULFATE=dict(HCl=1.,NaCl=250.,KCl=3.,CaCl2=25.,MgCl2=1.,Na2SO4=15.,SiO2=6.,CO2=2.)
RECIPES={'L':LEACH, 'D':dict(LEACH,KCl=.1), 'A':dict(LEACH,HCl=5.), 'S':SULFATE,
         'V':dict(LEACH,CaCl2=.1,NaCl=20.,MgCl2=.1,Na2SO4=.02),
         'Q':dict(LEACH,HCl=1.,SiO2=14.,KCl=10.), 'O':dict(LEACH,O2=.1)}
PYROXENES=['Enstatite','Ferrosilite','Diopside']
HOT=PYROXENES+['Montmorillonite-Na']
PRIMARY=HOT+['Albite','Anorthite','Microcline']
RELICT=HOT+['Ilmenite','Magnetite']


def assay(reactor, code):
    table=reactor.table
    mw=reactor.cell.a['H2O(aq)']['mass_kg_mol']
    inv=dict(H=2/mw,O=1/mw)
    recipe=RECIPES[code]
    for salt,mmol in recipe.items():
        require(np.isfinite(mmol) and mmol>=0,'Nonphysical dose')
        for key,n in SALT[salt].items():
            inv[key]=inv.get(key,0.)+n*mmol*1.e-3
    z=np.array([inv.get(k,0.) for k in reactor.keys])
    result=reactor.solve(z)
    mass=sum(table['kg_mol'][k]*v for k,v in inv.items())
    return dict(source=dict(code=code, key='scenario-'+code, synthetic=True,
                           additions_mmol_per_kg_H2O=recipe),
                inventory=inv,free_water_mol=result.water,ionic_strength=result.ionic_strength,
                pH=result.ph,charge_mol_eq=result.checks[1],checks=result.checks.tolist(),
                density_kg_m3=mass/result.volume,solution_m3=result.volume,
                chloride_mol_kg=inv['Cl']/(result.water*mw),
                system=fingerprint([table['rm_ht']['identity'],inv]))


def reactants(plan, dissolve):
    model=plan['model']
    model['dissolution_only']=list(dissolve)
    model['phase_permissions']={k:'dissolve_only' if k in dissolve else 'equilibrium' for k in model['phases']}
    model['precipitation']=rm_precipitation.policy(model,plan['mineral_kinetics'])
    plan['initial']['retain_dissolution_axes']=list(dissolve)
    plan['initial']['film_phases']=[k for k in plan['initial']['film_phases'] if k not in dissolve]


def quantities(plan):
    model=plan['model']
    s={r['key']:r for r in plan['table']['species'] if r['state']=='Solid'}
    return {k:sum(v*s[j]['atoms'].get(k,0.) for j,v in plan['initial_mol'].items())
            for k in model['components'][1:]}


def sequence(plan, early, late, case, dose, first, last):
    """case is a unique sequence of labels. N uses Fe/A0(Fe), others use free water/dry rock."""
    require(len(set(case))==len(case) and set(case)<=set(RECIPES)|set('NGW')
            and ('N' in case)==(dose>0.) and dose>=0.,'Ambiguous stage endpoints')
    q=plan['initial']['boundary']['inlet_flow_m3_s']
    dry=plan['initial']['dry_kg']
    mw=gem_design.water_species(plan['table'])['mass_kg_mol']
    fe=quantities(plan)['Fe']
    stages=[]
    t=0
    for i,bath in enumerate(case):
        s=deepcopy(early if not i else late)
        feed=gem_conditions.at_point(plan,s.get('point'))['waters'][bath]
        rate=q/feed['solution_m3']
        kg_s=rate*feed['free_water_mol']*mw
        if bath=='N':
            dt=dose*fe/(rate*feed['inventory']['Fe'])
        else:
            wr=first if not i else (last[bath] if isinstance(last,dict) else last)
            dt=wr*dry/kg_s
        seconds=round(dt)
        require(seconds>=86400,'Dose shorter than one day')
        s.update(bath=bath,start_s=t,end_s=t+seconds)
        t+=seconds
        stages.append(s)
    return stages


def prepare(parent, reference=None, dissolve=PYROXENES, codes='LASQOV', *, unmodified_rock=False, illite=False):
    """Only modify a private copy. Original source inventories and G/W/N assays remain archived."""
    from .ht_parent import apply_parent
    rm_ht_plan.verify(parent)
    plan=deepcopy(parent['plan'])
    if not unmodified_rock:
        apply_parent(plan,reference)
    reactants(plan,dissolve)
    model=plan['model']
    model['rm_implementation']=rm_ht_plan.implementation()
    for item in [plan,*plan['points'].values()]:
        reactor=Reactor(dict(rm_ht_plan.config(plan),table=item['table']))
        for k in codes:
            require(k not in item['waters'],'Pre-existing assay')
            item['waters'][k]=assay(reactor,k)
    if illite:
        from .ht_illite_plan import add_illite
        add_illite(plan)
    return plan


def partitions(plan):
    """Derive CT domain memberships from new stocks and growth sites, including dry films."""
    from .capacity_extension import ReactionOwners
    from .interface_domains import Layout
    g,_,material=gem_design.geometry(plan)
    site=plan['physical']['target']
    pore=material.pore()
    layout=Layout.create(pore.sum(1),pore[:,site],g['wall_area_m2'],**plan['initial']['film_settings'])
    require(np.array_equal(layout.cells,g['film_parent']),'Film topology changed')
    shared=ReactionOwners.from_material(material,layout,int(g['film_label'])).shared_body_capacity()
    masks={}
    for axes in [plan['waters']['W']['inventory'],plan['model']['components'][1:]]:
        for key in gem_design.groups(material,layout,shared,plan['initial'],plan['table'],axes):
            masks[gem_design.partition_name(key)]=list(key[2])
            # No inlet Ti. The last Ti-bearing relict may disappear with or
            # without secondary rutile left in the mobile control volume.
            kind,wet,names=key
            if kind=='mobile' and 'Ilmenite' in names and 'Ilmenite' in plan['model']['dissolution_only']:
                for keep in (True,False):
                    mask=tuple(k for k in names if k!='Ilmenite' and (keep or k!='Rutile'))
                    free=tuple(k for k in wet if keep or k!='Ti')
                    masks[gem_design.partition_name((kind,free,mask))]=list(mask)
    volume=dict(original_pore_m3=g['pore_m3'].sum(),projected_pore_m3=pore.sum(),
                retained_fraction=pore.sum()/g['pore_m3'].sum(),film_cells=len(layout.cells))
    require(abs(volume['retained_fraction']-1.)<1.e-11,'Changed initial pore volume')
    for item in [plan,*plan['points'].values()]:
        item.update(volume=volume,permissions=masks,
                    systems={k:dict(point=item['table']['rm_ht']['identity']) for k in masks})


def compile_experiment(parent,folder,*,case,fe,first,last,dissolve,reference,qualification,illite=False,
                       phase_error_weights=None):
    """Re-index existing verified T/P tables, regenerate assays, permissions and rock receipts."""
    from .ct_verification_store import hashfile
    from .ht_parent import bind_parent
    p=prepare(parent,reference,dissolve,[v for v in case if v in RECIPES],illite=illite)
    d=deepcopy(parent)
    stages=sequence(p,d['schedule'][0],d['schedule'][1],case,fe,first,last)
    m=p['model']
    rm_ht_plan.set_phase_weights(m,phase_error_weights)
    m.update(first_feed=case[0],initial_water='W',initial_bath='W')
    if not illite:
        partitions(p)
    bind_parent(p,folder,'W')
    old=p['points']
    # T/P projection identities bind to the new composition and spatial controls.
    keys={k:gem_conditions.point_key(p,v['table']['T_K']-273.15,v['table']['P_Pa']) for k,v in old.items()}
    p['points']={keys[k]:v for k,v in old.items()}
    for stage in stages:
        if stage.get('point'):
            stage['point']=keys[stage['point']]
    p['experiment']=dict(version='ht-dose-history/1',control=fingerprint(parent),qualification=qualification,
                         source_sha256=hashfile(Path(__file__)),schedule=deepcopy(stages),
                         nominal_N_Fe_to_solid_Fe=fe,initial_WR=first,late_WR=last,
                         assumption='Active supply only. Synthetic feeds. No Paleo-age interpretation.')
    if illite:
        from . import ht_illite, ht_illite_plan
        p['experiment']['equilibrium_illite']=dict(phase=ht_illite.PHASE,rule=rm_precipitation.ILLITE_RULE,
            thermo=hashfile(Path(ht_illite.__file__)),projection=hashfile(Path(ht_illite_plan.__file__)))
    d.update(plan=p,source_request=fingerprint(parent),schedule=stages,
             database_sha256=rm_ht_plan.database_identity(p),model_sha256=fingerprint(p))
    d['revision']='rev_'+d['model_sha256'][:16]
    frozen=json.loads(canonical(d))
    rm_ht_plan.verify(frozen)
    return frozen
