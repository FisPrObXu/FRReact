"""Ancestry and interval inventories shared by the CT result viewer and batch reducer."""
from hashlib import sha256
from math import isfinite,fsum
import json
import math
from pathlib import Path

from .gem_system import require
from .ct_verification_store import load as read,hashfile as digest

ELEMENTS=('Al','Si','Mg','Na','Ca','S','Sred')
EXTENDED_ELEMENTS=ELEMENTS+('P','F')
WHOLE_ELEMENTS=('Al','Si','Mg','Ca','Na','P','F')


def _element_axis(elements):
    require(isinstance(elements, (list, tuple)) and elements
            and all(isinstance(x, str) and x for x in elements)
            and len(set(elements)) == len(elements), 'Invalid ledger elements')
    return tuple(elements)


def plan_elements(plan):
    """Keep legacy plans on their historical axes; enable P/F for hosted solid pairs."""
    model = (plan or {}).get('model') or {}
    components = set(model.get('components') or [])
    if ((plan or {}).get('table') or {}).get('balance_basis'):
        return tuple(sorted(components - {'water_tracer'}))
    if not {'P', 'F'} <= components:
        return ELEMENTS
    solids = {r.get('key'): r for r in (plan.get('table') or {}).get('species') or []
              if isinstance(r, dict) and r.get('state') == 'Solid'}
    phases = set(model.get('phases') or [])
    if any(set((solids.get(p) or {}).get('atoms') or {}) & {'P', 'F'}
           for p in phases if p in solids):
        return EXTENDED_ELEMENTS
    return ELEMENTS

def chain(root,request,tip,expected):
    model=request['plan']['model']
    phases=model['phases']
    components=model['components']
    events={}
    with (root/'ledger.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            require(r['task']=='run_'+root.name[:16],'Wrong ledger task')
            if r['event']=='ACCEPTED':
                signature=(r['accepted_s'],r['bath'],r['K_m2'])
                require(events.setdefault(r['checkpoint'],signature)==signature,'Conflicting commit')
                if r['checkpoint']==tip:
                    break
    stages=request['schedule']
    seen=set()
    backwards=[]
    while tip:
        require(tip in events and len(tip)==32 and all(c in '0123456789abcdef' for c in tip)
                and tip not in seen,'Commit missing or cyclic')
        seen.add(tip)
        path=root/'balances'/(tip+'.json')
        data=path.read_bytes()
        row=json.loads(data)
        t=row['clock_s']
        require(row['checkpoint']==tip and t>=0 and (t,row['bath'])==events[tip][:2]
                and row['components']==components and row['solid_phases']==phases
                and ((row['parent'] is None)==(t==0)),'Balance identity mismatch')
        if not backwards:
            require(row['manifest_sha256']==expected,'Balance for another manifest')
        if backwards:
            later=backwards[-1]
            require(later['clock_s']>t and any(s['start_s']<=t<later['clock_s']<=s['end_s']
                and later['bath']==s['bath'] for s in stages),'Step crosses a stage boundary')
        if t>0:
            require(row['advection']['names']==components,'Wrong transported axes')
        row.update(balance_sha256=sha256(data).hexdigest(),K_m2=events[tip][2])
        backwards.append(row)
        tip=row['parent']
    require(backwards and backwards[-1]['clock_s']==0,'Missing conditioning record')
    return backwards[::-1]


def inventory(plan,rock,amount,elements=None):
    """Retain the inactive pools on the same dry basis as the four-day series.

    ``elements=None`` preserves the historical seven-axis inventory used by
    signed preflight receipts. Pass ``elements=EXTENDED_ELEMENTS`` (or an
    explicit tuple) to include hosted P/F and their whole-rock totals.
    """
    if elements is None and plan['table'].get('balance_basis'):
        elements = plan_elements(plan)
    legacy = elements is None
    axes = ELEMENTS if legacy else _element_axis(elements)
    solids={v['key']:v for v in plan['table']['species'] if v['state']=='Solid'}
    held=rock['pools']['isolated']
    require(set(amount)==set(plan['model']['phases']) and all(isfinite(x) and x>=0 for x in amount.values())
            and plan['initial']['held_isolated_mol']==held['original_mol']
            and plan['initial']['omitted_accessible_mol']==rock['omitted_mol']
            and plan['initial']['dry_kg']==rock['dry_kg']
            and all(plan['initial_mol'].get(k,0)==rock['mapped_mol'].get(k,0) for k in amount),
            'Changed precursor or phase list')
    kg=rock['dry_kg']+fsum((v-rock['mapped_mol'].get(k,0))*solids[k]['mass_kg_mol']
                           for k,v in amount.items())
    require(isfinite(kg) and kg>0,'Invalid remaining dry mass')
    active=fsum(amount.get(k,0.) for k in ('Albite','Microcline','Anorthite'))
    fixed=fsum(held['original_mol'].get(k,0.) for k in ('Albite','K-Feldspar','Anorthite'))
    r=dict(dry_mg=kg*1e6,active_feld_umol=active*1e6,whole_feld_umol=(active+fixed)*1e6)
    for k in ('Quartz','Diaspore','Pyrophyllite','Muscovite','Kaolinite','Clinochlore,ordered',
              'Anhydrite','Diopside','Albite','Microcline','Anorthite'):
        if k in amount:
            r[k.split(',')[0]+'_umol']=amount[k]*1e6
    for el in axes:
        if el not in plan['model']['components']:
            continue
        r['active_'+el+'_umol']=1e6*fsum(v*solids[k]['atoms'].get(el,0.) for k,v in amount.items())
        whole = ('Al','Si','Mg','Ca','Na') if legacy else tuple(
            k for k in WHOLE_ELEMENTS if k in axes)
        if el in whole or plan['table'].get('balance_basis'):
            fixed=held['atoms_mol'].get(el,0.)+rock['omitted_atoms_mol'].get(el,0.)
            r['whole_'+el+'_umol']=r['active_'+el+'_umol']+1e6*fixed
    if 'whole_Al_umol' in r:
        r['Al_wt_pct']=100*r['whole_Al_umol']*plan['table']['kg_mol'].get('Al',0.)/r['dry_mg']
    return r

def trajectory(request,records,elements=None):
    """Per-commit inventories and cumulative fluxes within the current bath."""
    p=request['plan']
    axes_list = plan_elements(p) if elements is None else _element_axis(elements)
    source=p['inputs']['rock']
    require(digest(Path(source['path']))==source['sha256'],'Changed rock reference')
    rock=read(Path(source['path']))
    names=p['model']['components']
    axes={k:names.index(k) for k in axes_list if k in names}
    host={v['key']:v['atoms'] for v in p['table']['species'] if v['state']=='Solid'}
    host_elements = ['Al','Mg','Si'] + [k for k in ('P','F')
                     if k in axes_list and any(k in v for v in host.values())]
    require(records[0]['clock_s']==0,'Missing A0')
    bath=None
    for i,r in enumerate(records):
        amounts=dict(zip(r['solid_phases'],r['solid_mol'],strict=True))
        now=inventory(p,rock,amounts,elements=axes_list)
        info=dict(sample=p['model']['sample'],step=i,stage=r['bath'] if i else 'A0',
                  clock_s=r['clock_s'],years=r['clock_s']/31557600,checkpoint=r['checkpoint'],
                  parent=r['parent'],manifest_sha256=r['manifest_sha256'],balance_sha256=r['balance_sha256'],
                  K_m2=r['K_m2'],pore_m3=r['pore_after_m3'],throat_m3=r['throat_fill_m3'],
                  capacity_m3=r['throat_capacity_m3'],**now)
        for k,amount in amounts.items():
            info[k+'_stock_umol']=1e6*amount
            for el in host_elements:
                if el in host[k]:
                    info[el+'_in_'+k+'_umol']=1e6*host[k][el]*amount
        if i:
            before=records[i-1]
            require(before['checkpoint']==r['parent'],'Noncontiguous trajectory')
            if bath!=r['bath']:
                bath=r['bath']
                stage_start=before
                origin=last
                flux={}
                q=next(v.get('inlet_flow_m3_s',p['initial']['boundary']['inlet_flow_m3_s'])
                       for v in request['schedule'] if v['bath']==bath)
            info.update(start=stage_start['checkpoint'],dt_s=r['clock_s']-before['clock_s'],
                        dose_m3=q*(r['clock_s']-stage_start['clock_s']))
            for el,j in axes.items():
                for name,v in [('in',r['advection']['inlet_mol']),('out',r['advection']['outlet_mol']),
                               ('pressure_in',r['bath_in_mol']),('pressure_out',r['bath_out_mol'])]:
                    key=el+'_'+name+'_umol'
                    flux.setdefault(key,[]).append(v[j])
                    info[key]=1e6*math.fsum(flux[key])
                for k in ('mobile','film'):
                    info[el+'_'+k+'_change_umol']=1e6*(r[k+'_mol'][j]-stage_start[k+'_mol'][j])
                key='active_'+el+'_umol'
                info[el+'_solid_change_umol']=now[key]-origin[key]
                info[el+'_residual_umol']=math.fsum(sign*info[el+'_'+axis+'_umol'] for sign,axis in
                    [(1,'mobile_change'),(1,'film_change'),(1,'solid_change'),(-1,'in'),(1,'out'),
                     (-1,'pressure_in'),(1,'pressure_out')])
        last=now
        require(all(math.isfinite(x) for x in info.values() if isinstance(x,float)),'Nonfinite trajectory')
        yield info


