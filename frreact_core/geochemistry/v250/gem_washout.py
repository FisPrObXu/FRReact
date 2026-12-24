"""Contact-local elemental support and finite aqueous ICs during washout.

An IC with no possible solid host has exactly one reservoir in a contact.
Transport supplies its analytical total directly. Unfed ICs with no host in
any of the solids stay in aqueous transport below the original pa_DB floor.
The earlier pa_DcMin policy is retained for reading archived states.
"""
from collections import Counter
from copy import copy
from hashlib import sha256
import json
import numpy as np
from .gem_system import require,verified,fingerprint
from .gem_design import partition_name,assemble,_activity_options
from .gem_numerics import local_basis

def signature(a):
    return sha256(np.asarray(a,dtype='<f8').tobytes()).hexdigest()


def _activity(binding):
    ipm=json.loads(verified(binding)[1]['ipm'])[0]['ipm']
    return [ipm[k] for k in ('sMod','LsMod','PMc')]


def _subspace(path,p,parent,axes,solids):
    """Keep the exact model coefficients, including the parent IPM precision."""
    code,params,background,mode=_activity_options(p.model)
    totals={k:p.p['template_totals'][k] for k in axes}
    # Both current and archived subspaces must match the parent's signed DK.
    # The series1 template on disk can have a different default today.
    dk = parent['system']['DK']
    derived=assemble(path,p.table,totals,solids,background,mode,code=code,params=params,
                     convergence=dk)
    require(_activity(parent)==_activity(derived['binding']),'Changed activity parameters in subspace')
    return derived


def _restrict_empty(contact,work,phases):
    """An allowed mineral with zero stock cannot supply a missing element.

    Restrict only this contact's feasible phases. Rebuild from the original
    permissions at the next step, so inflow can restore an axis and its hosts.
    """
    p=contact.parent
    plan=p.p
    systems=plan['systems'].copy()
    permissions=plan['permissions'].copy()
    groups={}
    routes={}
    stock=contact.shared.stock
    labels={r['key']:r['label'] for r in p.table['species'] if r['state']=='Solid'}
    columns={s:i for i,s in enumerate(p.phases)}
    for group,ids in contact.rows.items():
        spec=systems[group]
        binding=spec['binding']
        axes=set(binding['system']['components'])-{'Zz'}
        solids=permissions[group]
        hosts={k:[columns[s] for s in solids if phases[s].get(k)]
               for k in sorted(axes-{'H','O'})}
        # Host-free axes belong to the existing aqueous washout policy.
        missing={}
        for k,cols in hosts.items():
            if not cols:
                continue
            dry=contact.aq[ids,p.keys.index(k)]==0.
            if dry.any():
                dry &= (stock[np.ix_(ids,cols)]==0.).all(axis=1)
                if dry.any():
                    missing[k]=dry
        if not missing:
            groups[group]=ids
            continue
        require(binding['source'].endswith(fingerprint(p.table)) and
                spec['identity']['system_sha256']==binding['sha256'] and
                set(binding['system']['phases'][1:])=={labels[s] for s in solids},
                'Changed parent of empty partition')
        masks,index=np.unique(np.column_stack(list(missing.values())),axis=0,return_inverse=True)
        for i,mask in enumerate(masks):
            cells=ids[index.ravel()==i]
            empty=[k for k,off in zip(missing,mask) if off]
            if not empty:
                groups[group]=cells
                continue
            retained=[s for s in solids if not any(phases[s].get(k) for k in empty)]
            excluded=[s for s in solids if s not in retained]
            kept=sorted(axes-set(empty))
            key=partition_name((group.split('-')[0],'empty-v1',group,kept,retained))
            require(key not in systems and key not in groups,'Ambiguous empty partition')
            derived=_subspace(work/key,p,binding,kept,retained)
            identity=derived['identity']
            system=derived['binding']['system']
            require(all(identity[k]==spec['identity'][k] for k in
                        ('chemistry_engine','engine_version','engine_sha256','bridge_sha256',
                         'mode','native_threads','DHB','DK')) and
                    all(system[k]==binding['system'][k] for k in ('pressure_Pa','temperature_C','models'))
                    and set(system['components'])==set(kept)|{'Zz'}
                    and set(identity['species'])<=set(spec['identity']['species'])
                    and set(identity['phases'][1:])=={labels[s] for s in retained},
                    'Changed native model in empty partition')
            systems[key]=derived
            permissions[key]=retained
            groups[key]=cells
            routes[key]=dict(original=group,source=binding['sha256'],empty=empty,excluded=excluded,
                             system=derived['binding']['sha256'],cells=len(cells),
                             rows_sha256=sha256(cells.astype('<i8').tobytes()).hexdigest())
    if not routes:
        return contact
    require(np.array_equal(np.sort(np.concatenate(list(groups.values()))),np.arange(len(contact.aq))),
            'Incomplete empty partition')
    result=copy(contact)
    result.parent=copy(p)
    result.parent.p=dict(plan,systems=systems,permissions=permissions)
    result.rows=groups
    result.sources={g:systems[g]['binding']['sha256'] for g in groups}
    result.reference=dict(contact.reference,empty_basis=dict(version=1,routes=routes))
    return result


def select(contact,work,*,legacy=False):
    p=contact.parent
    if not p.end:
        return contact
    phases={s['key']:s['atoms'] for s in p.table['species'] if s['state']=='Solid'}
    exact=local_basis(p.p)
    require(not (legacy and exact),'Legacy washout cannot use a new contact basis')
    if exact:
        contact=_restrict_empty(contact,work,phases)
        p=contact.parent
    plan=p.p
    feed=plan['waters'][contact.bath]['inventory']
    # Even a bulk amount above pa_DB can be distributed over species
    # omitted by the native phase subtotal. Preserve solute-only tracers
    # during the entire washout, before any individual DC is lost.
    tracers={k for k in p.keys[1:] if not feed.get(k) and
             not any(phases[s].get(k) for s in p.phases)}
    # A component may have a host in rock and none in a film. Keep its
    # exact transported amount in the latter, without changing the native
    # speciation floor used for components that can react elsewhere.
    preserve=tracers.copy()
    if contact.reference.get('unhosted_phosphorus')=='transported-v1':
        preserve.add('P')
    specs=plan['systems'].copy()
    permissions=plan['permissions'].copy()
    pending=[]
    for group,ids in contact.rows.items():
        spec=specs[group]
        b=spec['binding']
        controls=json.loads(verified(b)[1]['ipm'])[0]['ipm']
        limit,minimum=controls['pa_DB'],controls['pa_DcMin']
        require(0<minimum<limit,'Unexpected washout controls')
        solids=permissions[group]
        axes=set(b['system']['components'])-{'Zz'}
        alone=sorted(k for k in axes if not any(phases[s].get(k) for s in solids))
        # Work per domain, never infer depletion from a sample average.
        j=[p.keys.index(k) for k in alone]
        values=contact.aq[np.ix_(ids,j)]/contact.dose[ids,None]
        if not (values<limit).any() and not preserve.intersection(alone):
            pending.append((group,group,ids,None))
            continue
        floors=[limit if k in tracers and not legacy else minimum for k in alone]
        masks,idx=np.unique(values<np.array(floors),axis=0,return_inverse=True)
        for index,mask in enumerate(masks):
            select_rows=idx.ravel()==index
            cells=ids[select_rows]
            omitted=[k for k,off in zip(alone,mask,strict=True) if off]
            kept=sorted(axes-set(omitted))
            key=group
            if omitted:
                origin=(group,) if group in contact.reference.get('empty_basis',{}).get('routes',{}) else ()
                key=partition_name((group.split('-')[0],tuple(kept),tuple(solids),*origin))
                if key not in specs:
                    if exact:
                        specs[key]=_subspace(work/key,p,b,kept,solids)
                    else:
                        totals={k:plan['template_totals'][k] for k in kept}
                        specs[key]=assemble(work/key,p.table,totals,solids,p.model['background'],p.model['mode'],
                                            convergence=b['system']['DK'])
                    permissions[key]=list(solids)
                require(permissions[key]==solids and
                        set(specs[key]['binding']['system']['components'])==set(kept)|{'Zz'},
                        'Changed access in aqueous subspace')
                derived=specs[key]
                if exact and key in plan['systems']:
                    # Existing projections can also be shared by several panels.
                    require(_activity(b)==_activity(derived['binding']),
                            'Changed activity parameters in reused partition')
                identity=derived['identity']
                require(all(identity[k]==spec['identity'][k] for k in
                            ('chemistry_engine','engine_version','engine_sha256','bridge_sha256',
                             'mode','native_threads','phases','DHB','DK')) and
                        all(derived['binding']['system'][k]==b['system'][k] for k in
                            ('pressure_Pa','temperature_C','models')) and
                        set(identity['species'])<=set(spec['identity']['species']),
                        'Changed native model in aqueous subspace')
            small=values[select_rows]<limit
            conserved={}
            for col,name in enumerate(alone):
                if small[:,col].any() or name in preserve:
                    a=contact.aq[cells,p.keys.index(name)]
                    conserved[name]=dict(sha256=signature(a),total_mol=float(a.sum()),
                                         max_normalized=float(values[select_rows,col].max()))
            route=dict(original=group,excluded_from_speciation=omitted,aqueous=conserved,
                       lower_floor=bool(small[:,~mask].any()),pa_DB=limit,pa_DcMin=minimum,
                       cells=len(cells),rows_sha256=sha256(cells.astype('<i8').tobytes()).hexdigest())
            if not legacy:
                route['speciation_floor']={k:x for k,x in zip(alone,floors) if k in omitted}
            pending.append((key,group,cells,route))
    # A trace-bearing parent and an already depleted parent can project onto
    # the same native system. Share its chemistry but never its aqueous ledger.
    # Count first so row traversal order cannot affect archive names.
    counts=Counter(key for key,_,_,_ in pending)
    groups={}
    routes={}
    for key,group,cells,route in pending:
        if exact and counts[key]>1 and group!=key:
            alias=partition_name((group.split('-')[0],'washout-v1',group,key))
            require(alias not in specs and alias not in counts,'Ambiguous washout alias')
            require(_activity(specs[group]['binding'])==_activity(specs[key]['binding']),
                    'Changed activity parameters in shared partition')
            specs[alias]=specs[key]
            permissions[alias]=permissions[key]
            key=alias
        require(key not in groups,'Ambiguous washout partition')
        groups[key]=cells
        if route is not None:
            routes[key]=route
    if not routes:
        return contact
    require(np.array_equal(np.sort(np.concatenate(list(groups.values()))),np.arange(len(contact.aq))),
            'Incomplete washout partition')
    result=copy(contact)
    result.parent=copy(p)
    result.parent.p=dict(plan,systems=specs,permissions=permissions)
    result.rows=groups
    result.sources={g:specs[g]['binding']['sha256'] for g in groups}
    result.reference=dict(contact.reference,aqueous_washout=routes)
    if exact:
        result.reference['local_basis']=plan['local_basis']
    if not legacy:
        result.reference['aqueous_policy']='unfed-solute-pa_DB'
    return result
