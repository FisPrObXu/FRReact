"""Native CT contacts with per-owner finite volume and immutable trial inputs."""
from itertools import combinations
from time import perf_counter
import numpy as np
from .gem_ct_batch import Audit,rank_batch
from . import gem_hydration
from .gem_finite import initial_guess
from .gem_node import GemNode,domain_key
from .gem_system import fingerprint,require
from .gem_nested import Contact,Ledger
from .petsc_coupling import CoupledWorld


def paired(binding,doc,dissolve,job,saved,failed):
    """Try the intersections of two inherited mineral bounds as SIA seeds."""
    i,d,scale,fluid,stock=job
    require(binding['mode']=='SIA','SIA not enabled')
    failures=list(failed)
    pairs=list(combinations(sorted(k for k in dissolve if stock.get(k,0)>0),2))
    if saved is not None:
        pair=tuple(saved['pair'])
        require(pair in pairs and saved['factor']==1.,'Unknown initial face')
        pairs=[pair]
    with GemNode(binding, native_defaults=saved is None) as node:
        tmpl=node.dump()
        check=Audit(binding,tmpl,doc)
        q=check.trial(tmpl,i,fluid,stock,dissolve)
        for pair in pairs:
            if saved is not None:
                node.restore(saved['node'],i,d)
                result=node.dump()
                require(result==saved['node']['payload']['dbr'],'Unstable DBR')
                return saved,check.check(q,result,1.)
            limits=q['dul'].copy()
            for name in pair:
                limits[check.n+check.solids.index(name)]=0.
            try:
                seed,_=node.solve(dict(q,dul=limits))
                x,stats=node.solve(initial_guess(binding,q,seed),same_domain_guess=True)
                metrics=check.check(q,x,1.)
            except (ValueError,RuntimeError) as exc:
                failures.append(['pair',list(pair),str(exc)])
                continue
            record=dict(node=node.snapshot(i,d),pair=list(pair),method='pair',factor=1.,
                        solver=stats,attempts=failures)
            require(record['node']['payload']['dbr']==x,'Unstable native state')
            return record,metrics
    return None,failures


def nested_batch(options,requests):
    binding,doc,dissolve,cold=options
    rows={r['key']:r for r in doc['species'] if r['state']=='Solid'}
    indices={name:i for i,name in enumerate(binding['system']['species'])}
    common=[binding['sha256'],binding['mode'],fingerprint(doc),sorted(dissolve)]
    work=[]
    plain=[]
    for i,d,scale,fluid,stock,budget,saved in requests:
        domain_key(i,d)
        job=[i,d,scale,fluid,stock]
        require(cold==(saved is not None),'Unexpected cached state')
        ledger=Ledger(budget)
        ledger.validate(scale,stock,rows,dissolve)
        key=fingerprint([job,budget,common])
        if cold:
            require(saved['contact']==key,'Changed CT parent or volume')
        if not cold or saved['method'] not in ('pair','nested'):
            plain.append((*job,saved))
        work.append((job,ledger,key,saved))
    raw=iter(rank_batch(options,plain) if plain else ())
    output=[]
    for job,l,key,saved in work:
        i,d,scale,fluid,stock=job
        if cold and saved['method']=='nested':
            solver=Contact(binding,doc,dissolve,job,l.budget)
            record=saved['certificate']
            solver.restore(record)
            result=record['payload']['result']
            require(saved['node']==result['snapshot'] and saved['factor']==result['factor'],
                    'Changed constrained return')
            output.append((i,d,saved,result['audit']))
            continue
        if cold and saved['method']=='pair':
            r,metrics=paired(binding,doc,dissolve,job,saved,[])
        else:
            cell,domain,r,metrics=next(raw)
            require((i,d)==(cell,domain),'Batch order changed')
            if r is None and binding['mode']=='SIA':
                r,metrics=paired(binding,doc,dissolve,job,None,metrics)
            if r is None and not cold and gem_hydration.eligible(binding,d,dissolve,metrics):
                try:
                    record=gem_hydration.solve(Contact(binding,doc,dissolve,job,l.budget),metrics)
                except (ValueError,RuntimeError) as exc:
                    metrics=[*metrics,[gem_hydration.MODEL,str(exc)]]
                else:
                    result=record['payload']['result']
                    r=dict(node=result['snapshot'],method='nested',factor=result['factor'],
                           certificate=record,contact=key)
                    output.append((i,d,r,result['audit']))
                    continue
        if r is None:
            output.append((i,d,None,metrics))
            continue
        q=r['node']['payload']['dbr']
        x=np.array([q['xDC'][indices[rows[k]['label']]] for k in l.phases])*(scale/r['factor'])
        if not l.valid(x,np.zeros(2)):
            require(not cold,'Restored unconstrained DBR exceeds volume')
            try:
                record=Contact(binding,doc,dissolve,job,l.budget).solve(r if 'key' in r else None)
            except (ValueError,RuntimeError) as exc:
                output.append((i,d,None,[['volume',str(exc)]]))
                continue
            result=record['payload']['result']
            r=dict(node=result['snapshot'],method='nested',factor=result['factor'],certificate=record)
            metrics=result['audit']
        output.append((i,d,dict(r,contact=key),metrics))
    return output


class NestedWorld(CoupledWorld):
    def _local(self,command,option,part):
        if command=='gem_native_rows':
            from .ct_contact import pack_native
            require(not option[-1],'Production encoding requires a forward batch')
            return pack_native(self._local('gem_nested',option,part))
        if command=='gem_cold_audit':
            require(option[-1],'Cold audit needs saved DBRs')
            # Dispatch through the complete subclass chain, including activity,
            # volume and interior checks. Only the verified digest needs to travel back.
            rows=self._local('gem_nested',option,part)
            return [(i,d,fingerprint(r) if r is not None else None,metrics)
                    for i,d,r,metrics in rows]
        if command=='gem_nested':
            if self.exchange is not None or self.workers or self.gem_worker is not None:
                raise ValueError('Rank already has chemistry')
            started=perf_counter()
            try:
                return nested_batch(option,part)
            finally:
                self.chemistry_s+=perf_counter()-started
        return super()._local(command,option,part)
