"""Opt-in CT surface constraints and high-temperature mineral fits.

The CT partition measures resolved contact geometry only. A multiplier for
chemical accessibility is identifiable only with independent reactivity data.
"""
import csv
import math
from pathlib import Path

import numpy as np

from .ct_verification_store import hashfile
from .gem_system import fingerprint, require
from .interface_domains import wall_area

DATA=Path(__file__).with_name('calibration')/'REFLECT-WP1-D1.4.csv'
SHA='7906fc006fe1963d94f52e21eec12c62873c5eb73ea2e22bedde5cfc67eadfd5'
VERSION='frreact.ct-surface-reflect/1'


def area_basis(plan):
    """Split each class-specific surface by initial mineral volume share.

    Use the original voxel indices, not the potentially remapped CT slots.
    Count each intra-reactor face once. Check against the signed film area.
    """
    files=plan['inputs']
    initial=plan['initial']
    model=plan['model']
    for k in ('grid','labels'):
        require(hashfile(Path(files[k]['path']))==files[k]['sha256'],'Changed CT '+k)
    require(model['grid']==files['grid']['sha256'],'Unbound CT projection')
    with np.load(files['grid']['path'],allow_pickle=False) as z:
        ids=z['class_ids'].tolist()
        shape=z['shape_zyx']
        film=int(z['film_label'])
        reference=z['wall_area_m2']
        counts=z['count'].sum(0)
    factor=plan['physical']['grid']['factor']
    labels=np.fromfile(files['labels']['path'],dtype=np.uint8).reshape(tuple(shape*factor))
    roles=dict(zip(ids,initial['roles'],strict=True))
    pore=[i for i in ids if roles[i]=='pore']
    fill=[i for i in ids if roles[i]=='fill']
    rock=[i for i in ids if roles[i] in ('rock','dense')]
    spacing=np.array(initial['spacing_m'])
    require(film in pore+fill and len(pore)+len(fill)+len(rock)==len(ids)
            and len(ids)==len(set(ids)) and counts.sum()==labels.size
            and np.array_equal(np.bincount(labels.ravel(),minlength=256)[ids],counts),
            'Incorrect CT class support')
    check=wall_area(labels,factor,spacing,film,rock)
    require(np.allclose(check,reference,rtol=1.e-12,atol=0.),'CT wall reference mismatch')
    phases=model['phases']
    rows={r['key']:r for r in plan['table']['species'] if r['state']=='Solid'}
    vm=np.array([rows[k].get('V_geometry_m3_mol',rows[k]['V_m3_mol']) for k in phases])
    mw=np.array([rows[k]['mass_kg_mol'] for k in phases])
    mass=np.zeros(len(phases))
    allocated=np.zeros((2,len(phases)))
    classes={}
    for i in rock:
        stock=np.array([model['class_stock_mol'][str(i)][k] for k in phases])
        require((stock>=0).all(),'Negative class inventory')
        if not stock.any():
            continue
        require(initial['label_to_slot'][str(i)] in model['body_ids'],'Unowned rock')
        volume=stock*vm
        require((volume>=0).all() and volume.sum()>0,'Empty volume basis')
        faces=np.array([float(wall_area(labels,factor,spacing,i,wet).sum()) if wet else 0.
                        for wet in (pore,fill)])
        classes[str(i)]=dict(pore_m2=faces[0],fill_m2=faces[1],mass_kg=float(stock@mw))
        allocated+=faces[:,None]*(volume/volume.sum())
        mass+=stock*mw
    require(mass.sum()>0 and np.allclose(mass/mw,[plan['initial_mol'][k] for k in phases],
            rtol=1.e-12,atol=0.),'Incomplete CT mass allocation')
    def specific(weights):
        area=np.array(weights)@allocated
        ssa=np.divide(area,mass,out=np.zeros_like(mass),where=mass>0.)
        require(math.isclose(float(ssa@mass),sum(v['pore_m2']+weights[1]*v['fill_m2']
                for v in classes.values()),rel_tol=2.e-13),'Nonconservative surface allocation')
        return {k:float(v) for k,v in zip(phases,ssa) if v>0}
    return dict(sample=model['sample'],grid=model['grid'],labels=files['labels']['sha256'],
                inventory=fingerprint(model['class_stock_mol']),mass_kg=float(mass.sum()),
                film_m2=float(reference.sum()),pore_m2=float(allocated[0].sum()),
                fill_m2=float(allocated[1].sum()),classes=classes,
                phase_kg=dict(zip(phases,mass.tolist())),pore=specific([1,0]),restored=specific([1,1]))


def observations():
    """Use the published rates. The last column is derived from k+, not measured."""
    require(hashfile(DATA)==SHA,'Changed REFLECT rate series')
    with DATA.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.reader(stream,delimiter=';')
        header,units=next(reader),next(reader)
        require(header[-2:]==['k+','k-'] and units[-2:]==['mol/m^2 s']*2,'REFLECT units')
        for line,row in enumerate(reader,3):
            if not row or not row[0]:
                continue
            t,p,s,q=map(float,row[:4])
            if (t,p) not in ((300,100),(350,180)) or not all(row[-2:]):
                continue
            yield dict(line=line,celsius=t,bar=p,salt_g_l=s,flow_ml_min=q,
                       omega_approx=float(row[8])/float(row[10]),
                       forward=float(row[-2]),reverse=float(row[-1]))


def fit_quartz():
    """Two-point liquid branch. T, P and flow co-vary, so Ea is apparent."""
    series=list(observations())
    anchors=[]
    for t in (300.,350.):
        candidates=[row for row in series if row['celsius']==t and row['salt_g_l']==1.
                    and 0<row['omega_approx']<.5]
        anchors.append(max(candidates,key=lambda d:d['flow_ml_min']))
    a,b=anchors
    fit=dict(source=SHA,lines=[a['line'],b['line']],T0_K=573.15,T1_K=623.15,
             below_300_slope_K=dict(forward=90.9/.00831446261815324,
                                    reverse=2598.*math.log(10.)))
    for key in ('forward','reverse'):
        slope=math.log(b[key]/a[key])/(1/fit['T0_K']-1/fit['T1_K'])
        fit[key]=dict(k0=a[key],slope_K=slope,E_app_kJ_mol=slope*.00831446261815324)
    return fit


def quartz(fit,t,key):
    # Use the earlier PK and Rimstidt-Barnes temperature dependences below
    # the first anchor, retaining the same normalization at the junction.
    require(273.15<=t<=fit['T1_K'],'Outside quartz scenario interval')
    row=fit[key]
    slope=row['slope_K'] if t>=fit['T0_K'] else fit['below_300_slope_K'][key]
    return row['k0']*math.exp(slope*(1./fit['T0_K']-1./t))


# THERMOCHIMIE Kaolinite 1.2, table 3, converted to dissolution-positive sign.
KAOLINITE=dict(k25=5.47e-13,Ea_kJ_mol=66.38,theta=.06,eta=1.68,
               source='THERMOCHIMIE/kaolinite_v1.2/T3')


def kaolinite(t,si,extrapolate):
    """Only growth on an actual specified substrate. No missing Ea extrapolation."""
    require(extrapolate or 295.15<=t<=423.15,'Kaolinite growth outside 22-150 C')
    require(math.isfinite(si) and si>=0,'Kaolinite growth needs supersaturation')
    m=KAOLINITE
    return -m['k25']*math.exp(m['Ea_kJ_mol']/.00831446261815324*(1/298.15-1/t))*(
            math.expm1(math.log(10.)*si*m['theta'])**m['eta'])


def profile(basis,geometry,*,accessibility=1.,rtol=.001,max_trials=4096,
            kaolinite_ssa=None,kaolinite_seed=None):
    """The two geometric hypotheses have no fitted site reactivity multiplier."""
    from . import gem_rates as rates
    require(geometry in ('pore','restored') and rates._number(accessibility)
            and 0<accessibility<=1.,'Invalid resolved surface fraction')
    area={k:v*accessibility for k,v in basis[geometry].items() if k!='Rutile'}
    growth={'Quartz':'silica'} if 'Quartz' in area else {}
    seed={}
    if kaolinite_ssa is not None:
        require(rates._number(kaolinite_ssa) and kaolinite_ssa>0,'Invalid kaolinite growth area')
        area['Kaolinite']=kaolinite_ssa
        growth['Kaolinite']='thermochimie'
        if kaolinite_seed is not None:
            seed['Kaolinite']=kaolinite_seed
    else:
        require(kaolinite_seed is None,'Unbound kaolinite seed')
    spec=rates.profile(area,analogues=True,extrapolate=True,rtol=rtol,max_trials=max_trials)
    stamp={k:basis[k] for k in ('sample','grid','labels','inventory')}
    stamp.update(geometry=geometry,area_basis_sha256=fingerprint(basis),accessibility=accessibility,
                 quartz=fit_quartz(),kaolinite=KAOLINITE.copy() if kaolinite_ssa is not None else None)
    spec.update(model=VERSION,calibration=stamp,growth=growth,seed_m2_kg_water=seed)
    stamp['surface_sha256']=fingerprint([area,growth,seed,geometry,accessibility,stamp['area_basis_sha256']])
    rates.validate(spec)
    return spec


def check_profile(spec,plan=None):
    """Bind a fit to one sample and block stale area, coefficient or thermodynamic inputs."""
    from . import gem_rates as rates
    m=spec.get('calibration')
    require(isinstance(m,dict) and set(m)=={'sample','grid','labels','inventory','geometry',
            'area_basis_sha256','accessibility','quartz','kaolinite','surface_sha256'}
            and m['geometry'] in ('pore','restored') and rates._number(m['accessibility'])
            and 0<m['accessibility']<=1 and m['quartz']==fit_quartz()
            and m['surface_sha256']==fingerprint([spec['area_m2_kg'],spec['growth'],spec['seed_m2_kg_water'],
                                                  m['geometry'],m['accessibility'],m['area_basis_sha256']]
                                                 +([spec['wetted']] if 'wetted' in spec else []))
            and m['kaolinite']==(KAOLINITE if spec['growth'].get('Kaolinite')=='thermochimie' else None),
            'Different surface or kinetic calibration')
    if plan is not None:
        model=plan['model']
        require(m['sample']==model['sample'] and m['grid']==model['grid']==plan['inputs']['grid']['sha256']
                and m['labels']==plan['inputs']['labels']['sha256']
                and m['inventory']==fingerprint(model['class_stock_mol']),'Calibration sample mismatch')
        for item in (plan,*plan.get('points',{}).values()):
            require(item['table']['T_K']<=623.15,'No REFLECT liquid branch above 350 C')
