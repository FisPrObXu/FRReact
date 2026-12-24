"""Finite upper-face initial guesses for native CT contacts.

The auxiliary solve omits an inherited amount of dissolution-only minerals.
Adding that exact amount to its solid vector recovers a feasible candidate
for the original problem. Only an audited full-system result is returned.
"""
from itertools import combinations
from time import perf_counter,sleep
import numpy as np

from .gem_ct_batch import Audit
from .gem_node import GemNode,domain_key
from .gem_finite import initial_guess
from .gem_nested import Ledger
from .gem_nested_batch import nested_batch
from .gem_system import fingerprint,require
from .refined_transport import ConservativeWorld


def reserve_seed(node,template,check,cell,fluid,stock,dissolve,held,q):
    reserve=dict(stock)
    for name in held:
        reserve[name]=0.
    sub=check.trial(template,cell,fluid,reserve,dissolve)
    seed,_=node.solve(sub)
    for name in held:
        phase=check.solids.index(name)
        j=check.n+phase
        require(seed['xDC'][j]==0.,'Reserved solid must be absent')
        seed['xDC'][j]=seed['xPH'][phase+1]=stock[name]
    x=np.asarray(seed['xDC'])
    seed.update(bIC=q['bIC'],dul=q['dul'],bSP=(x[check.n:]@check.A[check.n:]).tolist(),
                Ms=float(x@check.mass),Vs=float(x@check.volume))
    require((abs(x@check.A-q['bIC'])<=1.e-12+1.e-11*np.abs(q['bIC'])).all(),
            'Reconstructed guess violates inventory')
    return seed


def reserve(options,job,prior):
    binding,doc,dissolve,cold=options
    i,domain,dose,fluid,stock,budget,saved=job
    domain_key(i,domain)
    require(binding['mode']=='SIA' and cold==(saved is not None),'Invalid reserve request')
    rows={r['key']:r for r in doc['species'] if r['state']=='Solid'}
    ledger=Ledger(budget)
    ledger.validate(dose,stock,rows,dissolve)
    key=fingerprint([list(job[:5]),budget,[binding['sha256'],binding['mode'],fingerprint(doc),sorted(dissolve)]])
    eligible=sorted(k for k in dissolve if stock.get(k,0.)>0.)
    attempts=list(prior)
    faces=[face for size in range(1,min(len(eligible),3)+1)
           for face in combinations(eligible,size)]
    normalizations=[1.,3.]+[1./stock[k] for k in eligible]
    candidates=[(f,names) for f in normalizations for names in faces if np.isfinite(f)]
    if cold:
        route=saved['factor'],tuple(saved['reserve'])
        require(saved['contact']==key and saved['method']=='reserve' and route in candidates,
                'Unknown reserve face or changed parent')
        candidates=[route]
    with GemNode(binding) as node:
        tmpl=node.dump()
        check=Audit(binding,tmpl,doc)
        indices=[check.n+check.solids.index(k) for k in ledger.phases]
        for f,held in candidates:
            liquid={k:v*f for k,v in fluid.items()}
            solid={k:v*f for k,v in stock.items()}
            q=check.trial(tmpl,i,liquid,solid,dissolve)
            if cold:
                node.restore(saved['node'],i,domain)
                result=node.dump()
                require(result==saved['node']['payload']['dbr'],'Changed reserve DBR')
                metrics=check.check(q,result,f)
                record=saved
            else:
                try:
                    seed=reserve_seed(node,tmpl,check,i,liquid,solid,dissolve,held,q)
                    trial=initial_guess(binding,q,seed)
                    result,stats=node.solve(trial,same_domain_guess=True)
                    try:
                        metrics=check.check(q,result,f)
                    except ValueError as exc:
                        # Only a primal-feasible full solution with a failed
                        # affinity test is eligible for one further SIA pass.
                        if not str(exc).startswith('Affinity '):
                            raise
                        attempts.append(['polish',list(held),f,str(exc)])
                        trial=initial_guess(binding,q,result)
                        result,stats=node.solve(trial,same_domain_guess=True)
                        metrics=check.check(q,result,f)
                except (ValueError,RuntimeError) as exc:
                    attempts.append(['reserve',list(held),f,str(exc)])
                    continue
                record=dict(contact=key,method='reserve',factor=f,reserve=list(held),solver=stats,
                            node=node.snapshot(i,domain),attempts=attempts)
                require(record['node']['payload']['dbr']==result,'Unstable native state')
            x=np.asarray(result['xDC'])[indices]*(dose/f)
            require(ledger.valid(x,np.zeros(2)),'Reserve solution requires a constrained solve')
            return i,domain,record,metrics
    return i,domain,None,attempts


def batch(options,jobs):
    cold=options[-1]
    def custom(job):
        return cold and job[-1]['method']=='reserve'
    regular=iter(nested_batch(options,[job for job in jobs if not custom(job)]))
    result=[]
    for job in jobs:
        if custom(job):
            row=reserve(options,job,[])
        else:
            row=next(regular)
            if not cold and row[2] is None and options[0]['mode']=='SIA' and row[3][0][0]!='volume':
                row=reserve(options,job,row[3])
        result.append(row)
    return result


class ReserveWorld(ConservativeWorld):
    def _local(self,command,option,part):
        if command!='gem_nested':
            out=super()._local(command,option,part)
            if command=='resources':
                out['batch_wait_s']=getattr(self,'wait_s',0.)
                out['gem_dynamic']=getattr(self,'gem_dynamic_stats',None)
            return out
        started=perf_counter()
        try:
            require(self.exchange is None and not self.workers and self.gem_worker is None,'Rank already bound')
            return batch(option,part)
        finally:
            self.chemistry_s+=perf_counter()-started
            if not getattr(self,'_gem_dynamic_active',False):
                start=perf_counter()
                ready=self.comm.Ibarrier()
                while not ready.Test():
                    sleep(.002)
                self.wait_s=getattr(self,'wait_s',0.)+perf_counter()-start
