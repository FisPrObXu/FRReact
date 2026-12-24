"""CT face budget for local dissolution, heterogeneous nucleation and growth.

The voxel surface is resolved, the mineral footprint is a volume-share
estimate. No reactive surface can be transferred between coarse cells.
"""
import numpy as np

from .gem_system import require, fingerprint
from .interface_domains import wall_area

VERSION='frreact.ct-wet-wall/1'
# Use the neutral forward coefficient as an explicit sensitivity scale when
# there is no independent precipitation fit. No pyrite oxidation in reverse.
GROWTH={'Quartz':'silica','Kaolinite':'thermochimie',
        **dict.fromkeys(('Diaspore','Pyrophyllite','Clinochlore,ordered','Daphnite',
                         'Anhydrite'),'bounded-neutral')}


def profile(basis,*,site_fraction=.01,rtol=.001,atol=1.e-10,accessibility=1.):
    from . import gem_calibration as cal,gem_rates as rates
    spec=cal.profile(basis,'restored',accessibility=accessibility,rtol=rtol,kaolinite_ssa=7500.)
    # Only the positive keys select phases in local mode. No sample-average
    # SSA is multiplied into the resolved face areas.
    spec['area_m2_kg'].update({k:0. for k in GROWTH if k not in spec['area_m2_kg']})
    spec['growth']=GROWTH.copy()
    spec.update(integrator=rates.IMPLICIT,atol_mol_kg=atol,
                wetted=dict(version=VERSION,site_fraction=site_fraction,nucleation_si=.01,
                            area_m2=basis['pore_m2']+basis['fill_m2']))
    c=spec['calibration']
    c['surface_sha256']=fingerprint([spec['area_m2_kg'],spec['growth'],spec['seed_m2_kg_water'],
                         c['geometry'],accessibility,c['area_basis_sha256'],spec['wetted']])
    rates.validate(spec)
    return spec


def continuous(basis,*,max_turnover,**options):
    """Water-only A0, finite mineral rates and signed mobile/film coupling.

    max_turnover is a numerical resolution choice in advected pore volumes.
    It never replaces the specified boundary discharge or elapsed time.
    """
    from . import gem_film_exchange,gem_coupling_clock,gem_rates
    spec=profile(basis,**options)
    spec.update(film_response=gem_film_exchange.VERSION,
                passage=gem_coupling_clock.passage_profile(max_turnover))
    gem_rates.validate(spec)
    return spec


def check(spec):
    from . import gem_rates as rates
    w=spec['wetted']
    from .gem_amr import VERSION as AMR
    require(spec.get('integrator') in (rates.IMPLICIT,AMR) and 'calibration' in spec and
            spec['calibration']['geometry']=='restored' and spec['growth']==GROWTH
            and not spec['seed_m2_kg_water'] and isinstance(w,dict)
            and set(w)=={'version','site_fraction','nucleation_si','area_m2'}
            and w['version']==VERSION and w['nucleation_si']==.01 and
            rates._number(w['site_fraction']) and 0<w['site_fraction']<1
            and rates._number(w['area_m2']) and w['area_m2']>0,
            'Invalid CT wet-wall controls')


def faces(grid):
    """Resolved wall per rock/water class, in remapped slot coordinates."""
    m=grid.material
    slots=grid.initial['label_to_slot']
    with np.load(grid.p['inputs']['grid']['path'],allow_pickle=False) as source:
        ids=source['class_ids'].tolist()
    roles={m.ids.index(str(slots[str(i)])):role for i,role in
           zip(ids,grid.initial['roles'],strict=True)}
    require(len(roles)==len(ids) and set(roles.values())<={'pore','fill','rock','dense'},
            'Unknown wetted class')
    rows={}
    for i,r in roles.items():
        if r not in ('rock','dense') or not m.initial_stock[:,i].any():
            continue
        for j,s in roles.items():
            if s in ('pore','fill'):
                rows[i,j]=wall_area(grid.labels,grid.inp['grid']['factor'],grid.initial['spacing_m'],
                                     int(m.ids[i]),[int(m.ids[j])])
    require(rows and np.allclose(sum(a for (i,j),a in rows.items() if j==grid.site),
            grid.g['wall_area_m2'],rtol=2.e-12,atol=0.),'Wetted film area mismatch')
    return rows


def surfaces(grid,spec):
    """One wall budget shared by rock and any deposits on the pore side.

    A narrowed water class uses a similar-shape (V/V0)^(2/3) correction.
    Keep the substrate on the rock owner, reserving a fraction on actual
    film faces for heterogeneous growth. Never seed a dry or absent film.
    """
    if not hasattr(grid,'_wet_faces'):
        grid._wet_faces=faces(grid)
    rows=grid._wet_faces
    w=spec['wetted']
    require(np.isclose(sum(a.sum() for a in rows.values()),w['area_m2'],atol=0.,rtol=2.e-12),
            'Wetted surface differs from signed projection')
    m=grid.material
    pore=grid.old['pore_m3']
    if getattr(grid,'model',{}).get('chemistry_engine')=='PhreeqcRM':
        # The signed material ledger can contain either sign at closure.
        # Wetting and the deposition space must agree on a closed site.
        pore=m.usable_pore()
        if getattr(grid,'dry_films',None) is not None:
            pore[grid.dry_films,grid.site]=0.
    open_area=np.clip(np.divide(pore,m.initial_pore,out=np.zeros_like(pore),
                                 where=m.initial_pore>0.),0.,1.)**(2./3.)
    v=(m.stock-m.fixed_stock)*m.vm
    require((v>=0).all(),'Negative exposed volume')
    total=v.sum(2)
    area=np.zeros_like(grid.shared.stock)
    substrate=np.zeros(len(area))
    mobile=grid.layout.n_mobile
    cells=grid.layout.cells
    scale=spec['calibration']['accessibility']
    available=0.
    for (i,j),reference in rows.items():
        a=reference*open_area[:,j]*scale
        available+=a.sum()
        # Relative coverage by material on the pore side, starting at zero.
        coverage=np.divide(total[:,j],m.initial_pore[:,j],out=np.zeros_like(a),
                           where=m.initial_pore[:,j]>0).clip(0.,1.)**(2./3.)
        side=a*coverage
        if j==grid.site:
            side[cells]+=w['site_fraction']*(a[cells]-side[cells])
            film=side[cells]
            substrate[mobile:]+=film
            area[mobile:]+=v[cells,j]*np.divide(film,total[cells,j],out=np.zeros_like(film),
                                                where=total[cells,j]>0)[:,None]
            side[cells]=0.
            a[cells]-=film
        substrate[:mobile]+=a
        for host,amount in ((i,a-side),(j,side)):
            area[:mobile]+=v[:,host]*np.divide(amount,total[:,host],out=np.zeros_like(a),
                                               where=total[:,host]>0)[:,None]
    require(np.isclose(substrate.sum(),available,rtol=1.e-12,atol=0.) and
            (area>=0).all() and (area.sum(1)<=substrate*(1+1.e-12)).all()
            and not ((area>0)&(grid.shared.stock<=0)).any(),'Invalid local reactive area ownership')
    return area,substrate


def reactive_area(c,job,state,stock):
    """Split newly available growth sites and existing crystal footprints.

    New nuclei require SI above the nucleation threshold. Existing material
    grows already at positive SI. New products occupy volume on the same
    wall. Both rates compete for area, with no added seed mass.
    """
    w=c.config['spec']['wetted']
    wall=job['wall']
    area=job['wet'].copy()
    if not wall:
        return area
    initial=job['stock']
    ratio=np.divide(stock,initial,out=np.zeros_like(stock),where=initial>0.)
    area*=ratio**(2./3.)
    minerals=[j for j,k in enumerate(c.phases) if k in GROWTH and job['grow'][j]]
    if minerals:
        # Heterogeneous sites persist during growth. The saturation gate is
        # continuous for nucleation, preventing a jump at the threshold.
        pool=wall*w['site_fraction']/len(minerals)
        volume=stock*job['vm']
        bulk=volume.sum()+job['available'][0]
        for j in minerals:
            si=state.saturation[c.phases[j]]
            if initial[j]==0 and bulk>0:
                area[j]+=wall*(volume[j]/bulk)**(2./3.)
            if si>w['nucleation_si']:
                area[j]+=pool*(-np.expm1(-np.log(10.)*(si-w['nucleation_si'])))
    return area*(wall/max(wall,area.sum()))
