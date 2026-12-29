"""Conservative CT domain reactions, with one PhreeqcRM instance per worker and point."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import numpy as np

from . import gem_design, gem_wetted, rm_throughflow, rm_contact, rm_precipitation
from .gem_system import require, fingerprint
from .gem_kinetics import cell_input
from .gem_kinetic_contact import rejected_inputs
from .ct_inlet import put
from .ct_verification_store import hashfile,load
from .interior_seed import InteriorWorld
from .petsc_coupling import dispatch_gem_jobs
from .rm_ht_plan import config
from .rm_ht_reaction import Reactor, BURST_RULE, WATER_RULE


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
                    trials,resolved=self.rm.trace_trials,self.rm.trace_resolved
                    cold_count,shifts=self.rm.cold_cells,self.rm.corrections
                    slot=jobs[0].get('_feed_water')
                    result=self.rm.contact(jobs,seconds)
                    record=None
                    if slot is not None:
                        if slot.get('new'):
                            record=slot['record']
                        elif slot.get('refresh') and len(slot['record'])==4:
                            # Only a new pivot travelled. The water itself
                            # was re-audited on this worker, not re-solved.
                            record=slot['record'][3]
                    records.append((*result,self.rm.trace_trials-trials,self.rm.trace_resolved-resolved,
                                    record,self.rm.cold_cells-cold_count,self.rm.corrections-shifts))
                except (ValueError,RuntimeError,ArithmeticError) as exc:
                    self.rm.reset()
                    records.append((None,jobs[0]['index'],str(exc)[:400],0,0,None,0,0))
            return records
        finally:
            self.chemistry_s+=perf_counter()-started


class TrialProgress:
    """One atomic, replaceable display record. Never consumed by the solver."""
    def __init__(self,root,grid,interval,nodes,attempts,reason):
        request=grid.model.get('request')
        self.path=None
        # Isolated analyses and cold readback must never publish to the
        # registered request merely because they share the same model.
        if not request or root.name!=request or len(request)!=64:
            return
        self.path=root/'internal-progress.json'
        self.info=dict(schema='rm-ht-progress/1',task='run_'+request[:16],
                       parent=interval['parent'],accepted_s=interval['start_s'],
                       trial_s=interval['end_s'],nodes=nodes,reason=reason,attempts=attempts)
        self.previous=sum(row['calls'] for row in attempts)

    def update(self,phase,node,calls,**detail):
        if self.path is None:
            return
        row=dict(self.info,at=datetime.now(timezone.utc).isoformat(),phase=phase,
                 node=node,completed=node if phase=='solving' else node+1,
                 calls=self.previous+calls,**detail)
        tmp=None
        try:
            with NamedTemporaryFile(mode='w',dir=self.path.parent,delete=False) as f:
                tmp=Path(f.name)
                json.dump(row,f,allow_nan=False)
            tmp.replace(self.path)
        except (OSError,ValueError,TypeError):
            # An unavailable progress display cannot invalidate chemistry.
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


class PointContact:
    def __init__(self,grid,interval,*,plan=None):
        self.grid=grid
        self.interval=interval
        self.seconds=interval['duration_s']
        self.parcel=interval.get('parcel_contact')
        self.site_rule=interval.get('site_rule')
        exchange_s=rm_throughflow.exchange_duration(interval)
        self.config=config(grid.p)
        self.controls=dict(scope='CT_PRODUCTION',engine='PhreeqcRM',parent=grid.parent,
            chemical_s=grid.end,accepted_s=0,request=grid.model['request'],interval=fingerprint(interval),
            initialization=gem_design.AQUEOUS_INITIALIZATION,mineral_kinetics=self.config['spec'],
            kinetic_input=fingerprint(self.config),database=grid.table['rm_ht']['identity'])
        if 'precipitation' in self.config:
            self.controls['precipitation']=self.config['precipitation']
        from .gem_production import _array_digest
        self.controls['inputs']=[_array_digest(x) for x in (grid.aq,grid.shared.stock,grid.layout.volume_m3)]
        if self.site_rule is not None:
            rm_contact.check(self.site_rule==rm_precipitation.SITE_RULE and 'precipitation' in self.config,
                             'Unknown CT pore budget')
            grid.old['pore_m3']=grid.material.usable_pore()
            self.controls.update(site_rule=self.site_rule,sites=[_array_digest(x) for x in
                (grid.shared.available_m3,grid.shared.dissolution,grid.shared.precipitate,
                 grid.old['pore_m3'][grid.layout.cells,grid.site])])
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
        if self.parcel==rm_throughflow.CONTACT_RULE:
            rm_contact.check(plan is not None and self.site_rule==rm_precipitation.SITE_RULE,
                             'Missing CT parcel plan')
            plan.verify(grid.layout,interval,grid.aq)
            self.pairs=plan.pairs
        else:
            rm_contact.check(plan is None,'Unexpected CT parcel plan')
            self.pairs=rm_contact.pairs(grid.layout,exchange_s)

    def execute(self,world,folder,*,progress=None,previous_calls=0,water=None):
        folder.mkdir()
        p=self.grid
        n=len(p.aq)
        meta=dict(controls=self.controls,domains=n,substeps=0,peak_substeps=0)
        if not p.end:
            put(folder/'chemical.json',dict(meta,water=p.p['waters']['W'],mineral_contacts=0))
            return
        if progress is None and self.parcel is None and 'residence' in p.model:
            progress=TrialProgress(folder.parent.parent,p,self.interval,1,[],None)
        node=self.interval.get('node',0)
        local=getattr(self,'local',None)
        active=local.record['domains'] if local is not None else n
        if progress:
            progress.update('solving',node,previous_calls,domains_done=0,domains=active)
        arrays=dict(extent=np.empty_like(p.shared.stock),liquid=np.empty_like(p.aq),
                    volume=np.empty(n),ph=np.empty(n),checks=np.empty((n,4)))
        seen=np.zeros(n,dtype=bool)
        if local is not None:
            local.fill(arrays,node)
            seen[local.skip]=True
        films={v[0] for v in self.pairs.values()}
        calls=events=0
        trace_trials=trace_resolved=extensions=0
        hits_water=misses_water=cold_cells=corrections=refreshed=0
        failed=[]
        def job(i):
            row=cell_input(p,i,self.groups[i])
            if self.site_rule is not None:
                row['site_rule']=self.site_rule
            elif self.parcel==rm_throughflow.LEGACY_CONTACT:
                row['coupled_replacement']=True
            return row
        try:
            width=max(2048,world.size*256)
            for start in range(0,n,width):
                work=[]
                for i in range(start,min(n,start+width)):
                    if i not in films and not seen[i]:
                        group=[job(i),job(self.pairs[i][0])] if i in self.pairs else [job(i)]
                        if water is not None:
                            refresh=node==0 and i in water
                            if refresh:
                                # Discard the previous order's pivot even
                                # when the new contact cannot nominate one.
                                water[i]=water[i][:3]
                            group[0]['_feed_water']=dict(record=water.get(i),refresh=refresh)
                        work.append(group)
                if not work:continue
                work.sort(key=lambda group:-np.count_nonzero(group[0]['wet']))
                chunks=dispatch_gem_jobs(world,'gem_kinetic_rows',(self.config,self.seconds,False),work)
                for chunk in chunks:
                    for result,count,hits,trials,resolved,record,cold,shifts in chunk:
                        if result is None:
                            failed.append(f'Kinetic domain {count}: {hits}')
                            continue
                        calls+=count
                        cold_cells+=cold
                        corrections+=shifts
                        if water is not None:
                            if isinstance(record,bytes):
                                i=result[0][0]
                                rm_contact.check(node==0 and i in water and len(water[i])==3,
                                                 'Unexpected CT pivot refresh')
                                water[i]=(*water[i],record)
                                refreshed+=1
                                hits_water+=1
                            elif record is None:
                                hits_water+=1
                            else:
                                water[result[0][0]]=record
                                misses_water+=1
                        events+=hits
                        trace_trials+=trials
                        trace_resolved+=resolved
                        extensions+=int(hits>=10)
                        for i,extent,aq,volume,ph,checks in result:
                            require(not seen[i],'Duplicate CT reaction')
                            seen[i]=True
                            arrays['extent'][i]=extent
                            arrays['liquid'][i]=aq
                            arrays['volume'][i]=volume
                            arrays['ph'][i]=ph
                            arrays['checks'][i]=checks
                if progress:
                    progress.update('solving',node,previous_calls+calls,
                                    domains_done=int(seen.sum())-(n-active),domains=active)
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
            speciation=dict(version=WATER_RULE,water_reused=hits_water,water_solved=misses_water,
                            phase_refreshed=refreshed,
                            cold_restarts=cold_cells,logk_corrections=corrections),
            contact_recovery=dict(version=BURST_RULE,trace_trials=trace_trials,
                                  trace_resolved=trace_resolved,extended_contacts=extensions),
            native=hashfile(path),exchange_pairs=len(self.pairs)))
        if progress and self.parcel is None:
            progress.update('checking',node,calls)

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
            local=getattr(self,'local',None)
            valid=((v>0).all() if local is None else
                   local.audit(self.interval['node'],delta,aq,v,ph,checks))
            require(delta.shape==p.shared.stock.shape and aq.shape==p.aq.shape and
                    v.shape==ph.shape==(n,) and checks.shape==(n,4) and
                    all(np.isfinite(x).all() for x in (delta,aq,v,ph,checks))
                    and (aq>=0).all() and valid and (checks[:,1]<1e-12).all()
                    and (checks[:,2:]<.01).all(),'Invalid PhreeqcRM state')
            if self.site_rule is not None:
                rm_contact.audit_films(p,delta)
            p.reaction_delta=delta
            result=p.shared.stock+delta,aq,v,ph,checks
        return (*result,dict(seconds=perf_counter()-start,ranks=world.dispatch('resources')))
