"""Conservative CT domain reactions, with one PhreeqcRM instance per worker and point."""
from time import perf_counter
import numpy as np

from . import gem_amr, gem_design, gem_wetted
from .gem_system import require, fingerprint
from .gem_film_exchange import rates
from .gem_kinetics import cell_input
from .gem_kinetic_contact import rejected_inputs
from .ct_inlet import put
from .ct_verification_store import hashfile,load
from .interior_seed import InteriorWorld
from .petsc_coupling import dispatch_gem_jobs
from .rm_ht_plan import config
from .rm_ht_reaction import Reactor


def film_support(material,site):
    """Use the signed ledger for total water. A closed site has zero film."""
    from .gem_contact_limits import EPS
    pore=material.pore()
    total=pore.sum(axis=1)
    require(np.all(pore>=-EPS*material.volume) and np.all(total>0.),
            'Nonpositive water or negative class volume beyond closure precision')
    target=pore[:,site]
    # At a saturated constraint subtracting changes from initial pore volume
    # can leave a signed ulp. This affects only film support, never inventory.
    if np.any(target<0.) or np.any(target>total):
        print('RM_FILM_ROUNDOFF',int(np.count_nonzero((target<0.)|(target>total))),
              float(max(np.max(-target),np.max(target-total))),flush=True)
    return total,np.clip(target,0.,total)


class HydrothermalWorld(InteriorWorld):
    def _local(self,command,options,part):
        if command!='gem_kinetic_rows':
            return super()._local(command,options,part)
        started=perf_counter()
        cfg,seconds,cold=options
        key=(cfg['table']['rm_ht']['identity'],fingerprint([cfg['spec'],cfg.get('precipitation')]))
        require(not cold,'Unexpected RM contact replay')
        if getattr(self,'rm_key',None)!=key:
            self.rm=Reactor(cfg)
            self.rm_key=key
        records=[]
        try:
            for jobs in part:
                try:
                    records.append(self.rm.contact(jobs,seconds))
                except (ValueError,RuntimeError,ArithmeticError) as exc:
                    self.rm.reset()
                    records.append((None,jobs[0]['index'],str(exc)[:400]))
            return records
        finally:
            self.chemistry_s+=perf_counter()-started


class PointContact:
    def __init__(self,grid,interval):
        self.grid=grid
        self.seconds=interval['duration_s']
        self.config=config(grid.p)
        self.controls=dict(scope='CT_PRODUCTION',engine='PhreeqcRM',parent=grid.parent,
            chemical_s=grid.end,accepted_s=0,request=grid.model['request'],interval=fingerprint(interval),
            initialization=gem_design.AQUEOUS_INITIALIZATION,mineral_kinetics=self.config['spec'],
            kinetic_input=fingerprint(self.config),database=grid.table['rm_ht']['identity'])
        if 'precipitation' in self.config:
            self.controls['precipitation']=self.config['precipitation']
        from .gem_production import _array_digest
        self.controls['inputs']=[_array_digest(x) for x in (grid.aq,grid.shared.stock,grid.layout.volume_m3)]
        self.pairs={}
        self.groups={}
        if not grid.end:
            require(not self.seconds and grid.parent is None and not interval['transport'] and
                    interval['bath']=='W' and np.array_equal(grid.material.stock,grid.reference.stock) and
                    np.array_equal(grid.aq,grid.vectors['W']*(1000*grid.layout.volume_m3[:,None])),
                    'Invalid PhreeqcRM A0')
            return
        require(self.seconds>0 and grid.parent is not None,'Invalid reaction time')
        grid.kinetic_surfaces=gem_wetted.surfaces(grid,self.config['spec'])
        for group,ids in grid.groups.items():
            allowed=grid.p['permissions'][group]
            for i in ids:
                self.groups[int(i)]=allowed
        require(set(self.groups)==set(range(len(grid.aq))),'Incomplete contact partition')
        for offset,cell in enumerate(grid.layout.cells):
            if grid.layout.exchange_m3_s[offset]>0:
                r=rates(grid.layout,offset)
                if sum(r)*self.seconds>=gem_amr.EXCHANGE_TIMES:
                    self.pairs[int(cell)]=grid.layout.n_mobile+offset,r

    def execute(self,world,folder):
        folder.mkdir()
        p=self.grid
        n=len(p.aq)
        meta=dict(controls=self.controls,domains=n,substeps=0,peak_substeps=0)
        if not p.end:
            put(folder/'chemical.json',dict(meta,water=p.p['waters']['W'],mineral_contacts=0))
            return
        arrays=dict(extent=np.empty_like(p.shared.stock),liquid=np.empty_like(p.aq),
                    volume=np.empty(n),ph=np.empty(n),checks=np.empty((n,4)))
        seen=np.zeros(n,dtype=bool)
        films={v[0] for v in self.pairs.values()}
        calls=events=0
        failed=[]
        def job(i):return cell_input(p,i,self.groups[i])
        try:
            width=max(2048,world.size*256)
            for start in range(0,n,width):
                work=[]
                for i in range(start,min(n,start+width)):
                    if i not in films:
                        work.append([job(i),job(self.pairs[i][0])] if i in self.pairs else [job(i)])
                if not work:continue
                work.sort(key=lambda group:-np.count_nonzero(group[0]['wet']))
                chunks=dispatch_gem_jobs(world,'gem_kinetic_rows',(self.config,self.seconds,False),work)
                for chunk in chunks:
                    for result,count,hits in chunk:
                        if result is None:
                            failed.append(f'Kinetic domain {count}: {hits}')
                            continue
                        calls+=count
                        events+=hits
                        for i,extent,aq,volume,ph,checks in result:
                            require(not seen[i],'Duplicate CT reaction')
                            seen[i]=True
                            arrays['extent'][i]=extent
                            arrays['liquid'][i]=aq
                            arrays['volume'][i]=volume
                            arrays['ph'][i]=ph
                            arrays['checks'][i]=checks
                if len(failed)>=12:break
            if failed:
                raise ValueError(' | '.join(failed[:24]))
        except (ValueError,RuntimeError) as exc:
            info=rejected_inputs(self,exc)
            if info:put(folder/'rejected.json',info)
            raise
        require(seen.all(),'Incomplete RM returns')
        p.check_head()
        path=folder/'rm.npz'
        np.savez(path,**arrays)
        put(folder/'chemical.json',dict(meta,amr_native_calls=calls,capacity_events=events,
            native=hashfile(path),exchange_pairs=len(self.pairs)))

    def readback(self,world,folder):
        start=perf_counter()
        p=self.grid
        meta=load(folder/'chemical.json')
        n=len(p.aq)
        require(meta['controls']==self.controls and meta['domains']==n,'Invalid RM contact identity')
        if not p.end:
            water=p.p['waters']['W']
            require(meta['water']==water and meta['mineral_contacts']==0,'Changed A0 speciation')
            result=(p.shared.stock.copy(),p.aq.copy(),p.layout.volume_m3.copy(),
                    np.full(n,water['pH']),np.tile(water['checks'],(n,1)))
        else:
            path=folder/'rm.npz'
            require(hashfile(path)==meta['native'] and len(self.pairs)==meta['exchange_pairs'],
                    'Changed PhreeqcRM archive')
            with np.load(path,allow_pickle=False) as data:
                delta,aq,v,ph,checks=[data[k] for k in ('extent','liquid','volume','ph','checks')]
            require(delta.shape==p.shared.stock.shape and aq.shape==p.aq.shape and
                    v.shape==ph.shape==(n,) and checks.shape==(n,4) and
                    all(np.isfinite(x).all() for x in (delta,aq,v,ph,checks))
                    and (aq>=0).all() and (v>0).all() and (checks[:,1]<1e-12).all()
                    and (checks[:,2:]<.01).all(),'Invalid PhreeqcRM state')
            p.reaction_delta=delta
            result=p.shared.stock+delta,aq,v,ph,checks
        return (*result,dict(seconds=perf_counter()-start,ranks=world.dispatch('resources')))
