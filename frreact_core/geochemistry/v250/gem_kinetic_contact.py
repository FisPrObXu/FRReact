"""Opt-in kinetic CT batches with bounded memory and native endpoint readback."""
import gzip
from contextlib import nullcontext
import json
import re
from time import perf_counter
import zlib

import numpy as np

from .ct_inlet import put
from .ct_verification_store import load, hashfile
from .gem_kinetics import Aqueous, chemistry, cell_input, integrate, _state, _balance
from .gem_system import canonical, fingerprint, require


def _identity(job, seconds):
    data={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in job.items()}
    return fingerprint([data,seconds])


def rejected_inputs(contact,exc):
    """Keep only implicated domains and their coupled partners for replay."""
    ids=sorted(set(map(int,re.findall(r'Kinetic domain (\d+):',str(exc)))))
    if not ids:
        return None
    related=set(ids)
    pairs=[]
    for m,(f,r) in contact.pairs.items():
        if m in related or f in related:
            related.update((m,f))
            pairs.append([m,f,list(r)])
    cases=[]
    for i in sorted(related):
        q=cell_input(contact.grid,i,contact.groups[i])
        cases.append(dict(input_sha256=_identity(q,contact.seconds),
                          job={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in q.items()}))
    return dict(schema='frreact.kinetic-reject/1',failed=ids,domains=cases,
                pairs=pairs,controls=contact.controls,seconds=contact.seconds)


def _forward(c, job, seconds):
    from . import gem_amr
    if c.config['spec'].get('integrator')==gem_amr.VERSION:
        _,_,record=gem_amr.contact(c,job,seconds)
        return dict(record,input=_identity(job,seconds))
    _,_,_,trace=integrate(c,job,seconds)
    steps=trace['steps']
    # Keep the terminal DBR, clock, extent and trajectory digest. The full
    # predictor DBRs are only needed during integration/diagnostic replay.
    return dict(input=_identity(job,seconds), delta=trace['delta'],
                extent_basis='exact-disappearance/1',
                endpoint=steps[-1]['endpoint'], trajectory_sha256=fingerprint(trace),
                clock=[[s['dt_s'],s['error']] for s in steps])


def _restore(c, job, seconds, record, paired_state=None):
    require(record['input']==_identity(job,seconds), 'Wrong kinetic contact input')
    if 'transfer_mol' in record:
        shift=np.asarray(record['transfer_mol'])
        require(('film_response' in c.config['spec'] or paired_state is not None) and shift.shape==job['liquid'].shape
                and np.isfinite(shift).all(),'Invalid interfacial transfer')
        job=dict(job,liquid=job['liquid']+shift/job['dose'],
                 parent_elements=job['parent_elements']+shift)
    clock=0.
    require(0<len(record['clock'])<=c.config['spec']['max_trials'], 'Invalid kinetic step count')
    for h,error in record['clock']:
        require(0<h<=seconds-clock and clock+h>clock and 0<=error<=1.,'Invalid kinetic clock')
        clock = seconds if h==seconds-clock else clock+h
    require(clock==seconds, 'Incomplete kinetic clock')
    delta=np.asarray(record['delta'],dtype=float)
    require(delta.shape==job['stock'].shape and np.isfinite(delta).all(),'Invalid kinetic extent')
    for i,k in enumerate(c.phases):
        if delta[i]<0:
            require(k in job['allowed'] and (job['wet'][i]>0 if 'wet' in job else
                    c.config['spec']['area_m2_kg'].get(k,0.)>0.),
                    'Dissolution outside kinetic permissions')
        if delta[i]>0:
            require(job.get('wall',1.)>0 and job['grow'][i] and (k=='Rutile' or k in c.config['spec']['growth']),
                    'Precipitation outside kinetic permissions')
    if 'Ti' in c.keys:
        require((delta@c.stoich)[c.keys.index('Ti')]==0.,'Mobile titanium in kinetic return')
    from . import gem_amr
    mixed=c.config['spec'].get('integrator')==gem_amr.VERSION
    if paired_state is not None:
        require(mixed and 'transfer_mol' in record,'Invalid AMR pair')
        state=paired_state
    elif mixed:
        _,state,_=gem_amr.contact(c,job,seconds,{k:v for k,v in record.items() if k!='input'})
    else:
        require(isinstance(record['endpoint'],dict) and 'interior' not in record['endpoint'],
                'Missing native kinetic endpoint')
        state,_=_state(c,job,delta,record['endpoint'])
    _balance(c,job,delta,state,record)
    dose=job['dose']
    # Avoid a divide/multiply round trip for inert phases and spectator ions.
    extent=delta*dose
    # An exact disappearance in solvent units is the entire dimensional
    # parent. A divide/multiply round trip can otherwise overdraft one ulp.
    exhausted=(delta<0.) & (delta==-job['stock'])
    if 'extent_basis' not in record:
        # Preserve bitwise recovery of previously accepted dimensional
        # records. Negative inventories were never eligible for acceptance.
        exhausted &= extent < -job['parent_solid']
    else:
        require(record['extent_basis']=='exact-disappearance/1','Changed kinetic extent basis')
    extent[exhausted]=-job['parent_solid'][exhausted]
    if 'Ilmenite' in c.phases:
        src=c.phases.index('Ilmenite')
        if exhausted[src]:
            extent[c.phases.index('Rutile')]=-extent[src]
    solid=job['parent_solid']+extent
    consumed=(delta@c.stoich)*dose
    if exhausted.any():
        consumed+=(extent-delta*dose)@c.stoich
    liquid=job['parent_elements']-consumed
    if mixed and hasattr(state,'elements'):
        # Reconstruct dissolved totals from the returned native species.
        # Independently verify the direct mineral exchange, including
        # dissolution of the very last carrier of a trace element.
        physical=state.elements*dose
        tolerance=1.e-12*dose+1.e-11*(abs(job['parent_elements'])+job['parent_solid']@c.stoich)
        require((abs(physical-liquid)<=tolerance).all(),'AMR dimensional element balance')
        liquid=physical
    require((solid>=0).all() and (liquid>=0).all(), 'Negative dimensional inventory')
    return (solid,np.r_[state.water*dose,liquid],state.volume*dose,state.ph,state.checks,extent)


def batch(options, work, context=None):
    from . import gem_amr
    config,seconds,cold=options
    rows=[]
    with (Aqueous(config) if context is None else nullcontext(context)) as c:
        for job,saved in work:
            i=job['index']
            try:
                if cold and 'amr_partner' in job:
                    own=job.copy()
                    other,rates,index=own.pop('amr_partner')
                    pair=(other,own) if index else (own,other)
                    both,state=gem_amr.paired(c,*pair,rates,seconds,saved)
                    require(both[index]==saved,'Changed AMR pair record')
                    result=_restore(c,own,seconds,saved,state)
                elif cold:
                    result=_restore(c,job,seconds,saved)
                elif 'partner' in job:
                    from .gem_film_exchange import forward
                    mobile=job.copy()
                    film,rates=mobile.pop('partner')
                    if config['spec'].get('integrator')==gem_amr.VERSION:
                        (first,second),_=gem_amr.paired(c,mobile,film,rates,seconds)
                    else:
                        first,second=forward(c,mobile,film,rates,seconds)
                    result=zlib.compress(canonical(first))
                    rows.append((film['index'],zlib.compress(canonical(second))))
                else:
                    result=zlib.compress(canonical(_forward(c,job,seconds)))
                rows.append((i,result))
            except (KeyError,ValueError,RuntimeError,ArithmeticError) as exc:
                raise ValueError(f'Kinetic domain {i}: {exc}') from exc
    return rows


class KineticContact:
    """Use the CT transport fields, permissions, dissolution credits and pore budgets."""

    def __init__(self,grid,interval):
        self.grid=grid
        self.config=chemistry(grid.p)
        if 'wetted' in self.config['spec']:
            from .gem_wetted import surfaces
            grid.kinetic_surfaces=surfaces(grid,self.config['spec'])
        self.seconds=interval['duration_s']
        self.controls=dict(scope='CT_PRODUCTION',engine='GEMS3K',parent=grid.parent,
                           chemical_s=grid.end,accepted_s=0,request=grid.model['request'],
                           interval=fingerprint(interval),kinetic_input=fingerprint(self.config),
                           mineral_kinetics=self.config['spec'])
        self.groups={}
        for group,ids in grid.groups.items():
            allowed=grid.p['permissions'][group]
            for i in ids:
                require(i not in self.groups,'Duplicate kinetic domain')
                self.groups[int(i)]=allowed
        require(set(self.groups)==set(range(len(grid.aq))), 'Incomplete kinetic partition')
        self.pairs={}
        from . import gem_amr
        self.amr=self.config['spec'].get('integrator')==gem_amr.VERSION
        if 'film_response' in self.config['spec'] or self.amr:
            from .gem_film_exchange import rates
            for offset,cell in enumerate(grid.layout.cells):
                if grid.layout.exchange_m3_s[offset]>0:
                    r=rates(grid.layout,offset)
                    if not self.amr or sum(r)*self.seconds>=gem_amr.EXCHANGE_TIMES:
                        self.pairs[int(cell)]=(grid.layout.n_mobile+offset,r)

    def _run(self,world,source=None):
        from .petsc_coupling import dispatch_gem_jobs
        cold=source is not None
        options=self.config,self.seconds,cold
        total=len(self.groups)
        width=min(8192,max(256,world.size*128))
        films={f:i for i,(f,r) in self.pairs.items()}
        pending={}
        transfers={}
        for start in range(0,total,width):
            indexes=range(start,min(start+width,total))
            work=[]
            for i in indexes:
                saved=json.loads(source.readline()) if cold else None
                if not cold and i in films:
                    continue
                job=cell_input(self.grid,i,self.groups[i])
                if cold:
                    require(('transfer_mol' in saved)==(i in self.pairs or i in films),
                            'Changed kinetic film pairing')
                    if self.amr and 'transfer_mol' in saved:
                        m=films.get(i,i)
                        f,r=self.pairs[m]
                        other=m if i==f else f
                        job['amr_partner']=cell_input(self.grid,other,self.groups[other]),r,int(i==f)
                    if i in self.pairs:
                        transfers[i]=saved['transfer_mol'],saved['trajectory_sha256'],saved['clock']
                    if i in films:
                        amount,key,clock=transfers.pop(films[i])
                        require(key==saved['trajectory_sha256'] and clock==saved['clock'] and
                                np.array_equal(amount,-np.asarray(saved['transfer_mol'])),
                                'Unbalanced kinetic film transfer')
                elif i in self.pairs:
                    f,r=self.pairs[i]
                    job['partner']=cell_input(self.grid,f,self.groups[f]),r
                work.append((job,saved))
            if not cold:
                # Start the multicomponent reactions early. Restore logical
                # order below regardless of work stealing or rank count.
                work.sort(key=lambda item:-np.count_nonzero(item[0].get('wet',item[0]['stock'])))
            if work:
                parts=dispatch_gem_jobs(world,'gem_kinetic_rows',options,work)
                for part in parts:
                    for i,row in part:
                        require(i not in pending and start<=i<total,'Mixed kinetic domain results')
                        pending[i]=row
            for i in indexes:
                require(i in pending,'Missing kinetic domain')
                yield i,pending.pop(i)
        require(not pending and not transfers,'Extra kinetic domain results')

    def execute(self,world,folder):
        folder.mkdir()
        path=folder/'kinetics.jsonl.gz'
        count=peak=calls=0
        try:
            with gzip.open(path,'xb',compresslevel=2) as stream:
                for i,payload in self._run(world):
                    row=zlib.decompress(payload)
                    record=json.loads(row)
                    calls+=record.get('native_calls',0)
                    n=0 if 'amr' in record else len(record['clock'])
                    count+=n
                    peak=max(peak,n)
                    stream.write(row+b'\n')
        except (ValueError,RuntimeError) as exc:
            try:
                inputs=rejected_inputs(self,exc)
                if inputs:
                    put(folder/'rejected.json',inputs)
            except (OSError,KeyError,ValueError,IndexError,TypeError) as err:
                exc.add_note('Failed to record kinetic inputs: '+str(err))
            raise
        put(folder/'chemical.json',dict(controls=self.controls,domains=len(self.groups),
            substeps=count,peak_substeps=peak,native=hashfile(path),
            **(dict(amr_native_calls=calls) if calls else {})))

    def readback(self,world,folder):
        start=perf_counter()
        path=folder/'kinetics.jsonl.gz'
        meta=load(folder/'chemical.json')
        n=len(self.groups)
        require(meta['controls']==self.controls and meta['domains']==n and meta['native']==hashfile(path),
                'Changed kinetic archive')
        solid=np.empty_like(self.grid.shared.stock)
        delta=np.empty_like(solid)
        aqueous=np.empty_like(self.grid.aq)
        volume,ph=np.empty((2,n))
        checks=np.empty((n,4))
        with gzip.open(path,'rb') as stream:
            for i,item in self._run(world,stream):
                solid[i],aqueous[i],volume[i],ph[i],checks[i],delta[i]=item
            require(not stream.read(1),'Extra kinetic rows')
        require(np.isfinite(ph).all() and np.isfinite(checks).all() and (volume>0).all(),
                'Incomplete kinetic state')
        self.grid.check_head()
        self.grid.reaction_delta=delta
        timing=dict(seconds=perf_counter()-start,ranks=world.dispatch('resources'),
                    kinetic_substeps=meta['substeps'],max_kinetic_substeps=meta['peak_substeps'])
        return solid,aqueous,volume,ph,checks,timing
