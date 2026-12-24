"""Restore certified native contacts and return only physical CT quantities."""
from math import fsum
import numpy as np
from .gem_nested_batch import NestedWorld
from .petsc_coupling import dispatch_gem_jobs
from .gem_system import require,fingerprint,verified,parse


def trace_weights(binding,table,*,iron,phosphorus,files=None):
    """Select the same native species for memory and archived readback."""
    base=binding['system']
    axes=set(base['components'])
    elements=[]
    if 'trace_parent' in binding and 'Al' in axes:
        elements.append('Al')
    if iron and 'Fe' in axes:
        elements.append('Fe')
    if phosphorus and 'P' in axes and any(
            r['state']=='Solid' and r['label'] in base['phases'][1:] and r['atoms'].get('P')
            for r in table['species']):
        elements.append('P')
    if not elements:
        return {}
    if files is None:
        files=verified(binding)[1]
    _,dch=parse(files['dch'],'dch')
    trace={}
    for el in elements:
        require(el in dch['ICNL'],'Missing trace independent component')
        index=dch['ICNL'].index(el)
        weights=dch['A'][index::dch['nIC']]
        require(len(weights)==dch['nDC'] and min(weights)>=0,'Invalid stoichiometry for '+el)
        trace[el]=(dch['nDCs'],weights)
    return trace


def project_traces(solute,x,trace):
    # GEMS3K 5.4.1 phase_bcs skips individual DCs below 1e-16 mol.
    # Only aqueous species enter transport. The remaining DCs can hold all
    # of a positive input, but the element may never disappear from both.
    for el,(n,weights) in trace.items():
        solute[el]=fsum(x[j]*weights[j] for j in range(n))
        require(solute[el]>0 or any(x[j]*weights[j]>0 for j in range(n,len(weights))),
                'Positive inventory lost in trace speciation: '+el)


def recover(world,binding,table,dissolve,requests,components,phases,*,digests=None,iron=False,phosphorus=False):
    """Validate a complete batch before exposing any quantity to the caller.

    A temporary auxiliary DCH is never used to start another contact.
    Its native snapshot is preserved unchanged alongside the parent identity.
    """
    jobs=list(requests)
    parents={(j[0],j[1]):j for j in jobs}
    require(len(parents)==len(jobs) and all(j[-1] is not None for j in jobs),'Duplicate or missing native parent')
    base=binding['system']
    trace=trace_weights(binding,table,iron=iron,phosphorus=phosphorus)
    require(components[0]=='water_tracer' and len(components)==len(set(components)) and
            set(base['components'])==set(components[1:])|{'Zz'} and 'Zz' not in components and
            len(phases)==len(set(phases)),'Incompatible CT axes')
    labels={r['label']:r['key'] for r in table['species']}
    column=[phases.index(labels[k]) for k in base['phases'][1:]]
    options=(binding,table,dissolve,True)
    if digests is not None:
        require(digests.keys()==parents.keys(),'Incomplete archived digest set')
    command='gem_nested' if digests is None else 'gem_cold_audit'
    parts=dispatch_gem_jobs(world,command,options,jobs)
    checked={}
    for part in parts:
        for i,d,r,metrics in part:
            key=(i,d)
            require(key in parents and key not in checked and r is not None,'Unexpected or failed native return')
            job=parents[key]
            if digests is None:
                require(fingerprint(r)==fingerprint(job[-1]),'Native DBR changed in transit')
            else:
                require(r==digests[key],'Native DBR changed in transit')
                r=job[-1]
            payload=r['node']['payload']
            identity=payload['identity']
            actual=identity['system_sha256']
            require(all(identity[k]==base[k] for k in ('species','components','phases')) and
                    (actual==binding['sha256'] or r['method']=='nested'),'Unverified chemical identity')
            q=payload['dbr']
            unit=job[2]/r['factor']
            solid=np.zeros(len(phases))
            solid[column]=np.asarray(q['xPH'][1:])*unit
            solute=dict(zip(base['components'],q['bPS'],strict=True))
            if trace:
                project_traces(solute,q['xDC'],trace)
            require(abs(solute.pop('Zz')/r['factor'])<1.e-12,'Non-neutral transport return')
            water=np.array([q['xPA'][0],*(solute[k] for k in components[1:])])*unit
            volume=q['vPS'][0]*unit
            require(np.isfinite(volume) and volume>0 and (water>=0).all() and np.isfinite(water).all()
                    and (solid>=0).all() and np.isfinite(solid).all(),'Invalid physical quantity')
            receipt=dict(cell=i,domain=d,base=binding['sha256'],native=actual,
                         contact=r['contact'],snapshot=r['node']['sha256'],audit=metrics)
            checked[key]=(solid,water,volume,receipt)
    require(checked.keys()==parents.keys(),'Incomplete physical batch')
    return checked
