"""Rank-local finite mineral contacts, one static aqueous system per batch.

Every trial includes liquid and solids exactly once. Native DBRs use a stable
extensive scale per row. Only the aqueous return is eligible for transport.
"""
from contextlib import ExitStack
import math
import numpy as np
from .gem_aqueous import oxygen
from . import gem_numerics as controls
from .gem_finite import _table, implied_upper, initial_guess
from .gem_node import GemNode
from .gem_system import require, fingerprint


class Audit:
    def __init__(self, binding, template, table):
        d, _ = _table(binding, template)
        self.affinity_limit = controls.AFFINITY
        self.n = d['nDCs']
        self.names = d['ICNL']
        self.labels = d['DCNL']
        self.A = np.array(d['A']).reshape(-1,len(self.names))
        self.mass = np.array(d['DCmm'])
        self.volume = np.array(d['V0'])
        self.g = np.array(d['G0'])/(8.31451*template['TK'])
        self.valence = table['valence']
        self.redox = 'O' in self.names
        if self.redox:
            ref = np.array([-1 if k == 'Zz' else self.valence[k] for k in self.names])
            self.equivalents = self.A @ ref
            self.reference = ref
            self.oxygen_reference = table['oxygen_gas_reference_J_mol']
        rows = {r['label']:r for r in table['species']}
        self.o = np.array([rows[k]['atoms'].get('O',0) for k in self.labels])
        if self.redox:
            require(np.array_equal(self.A[:,self.names.index('O')], self.o),
                    'Wrong native O axis')
        self.solids = [rows[k]['key'] for k in self.labels[self.n:]]
        require(binding['source'].endswith(fingerprint(table)) and
                self.labels[self.n-1]=='H2O(aq)' and self.names[-1]=='Zz',
                'Wrong thermodynamic source or basis')

    def redox_state(self, out):
        if not self.redox:
            return {}
        # uIC is the dimensionless GEMS dual chemical potential per O atom.
        log_f = (2*out['uIC'][self.names.index('O')] -
                 self.oxygen_reference/(8.31451*out['TK']))/math.log(10.)
        return dict(pe=out['pe'], Eh_V=out['Eh'], log10_fO2_bar=log_f,
                    reducing_eq_mol=math.fsum(out['xDC']*self.equivalents),
                    residual_eq_mol=math.fsum(out['xDC']*self.equivalents) -
                    math.fsum(out['bIC']*self.reference))

    def trial(self, template, cell, aqueous, solid, dissolve):
        require(set(solid)==set(self.solids) and set(aqueous)<=set(self.names[:-1])
                and all(math.isfinite(v) and v>=0 for v in (*aqueous.values(),*solid.values())),
                'Missing stock or unexpected component')
        if self.redox:
            require(aqueous.get('O',0)>0 and not aqueous.get('Ti',0),
                    'Finite redox requires explicit O and immobile Ti')
        n = self.n
        amounts = [solid[k] for k in self.solids]
        b = [math.fsum([aqueous.get(k,0.)]+[x*a for x,a in zip(amounts,row,strict=True)])
             for k,row in zip(self.names,self.A[n:].T,strict=True)]
        require(min(b[:-1])>0 and b[-1]==0,'Invalid IC axes')
        upper = template['dul'].copy()
        for j,k in enumerate(self.solids,n):
            if k in dissolve:
                upper[j]=float(solid[k])
        return dict(template,NodeHandle=cell,bIC=b,dul=upper)

    def check(self, q, out, factor):
        n = self.n
        require(out['NodeStatusCH'] in (2,6) and all(out[k]==q[k] for k in
                ('TK','P','NodeHandle','dt')) and all(
                math.isclose(x,y,rel_tol=1.e-14) for k in ('bIC','dll','dul')
                for x,y in zip(out[k],q[k],strict=True)), 'Changed input')
        # Check physical residuals per original unit of solvent at every scale.
        out = dict(out, **{k:np.asarray(out[k])/factor for k in
                   ('xDC','bPS','bSP','Ms','Vs','vPS','mPS','xPH','xPA')})
        x = out['xDC']
        total = np.array(q['bIC'])/factor
        err = x@self.A-total
        tol = 1.e-12+abs(total)*1.e-11
        require((x>=0).all() and (abs(err)<=tol).all() and
                (abs(x[:n]@self.A[:n]-out['bPS'])<=tol).all() and
                (abs(x[n:]@self.A[n:]-out['bSP'])<=tol).all() and abs(err[-1])<1.e-12,
                'Mole or charge balance')
        if self.redox:
            de = math.fsum(x*self.equivalents) - math.fsum(total*self.reference)
            require(abs(de)<1e-10, 'Finite reducing equivalents imbalance')
        o = x@self.o-oxygen(self.valence,dict(zip(self.names,total)))
        require(abs(o)<1.e-10 and abs(x@self.mass-out['Ms'])<1.e-11 and
                abs(x@self.volume-out['Vs'])<1.e-13 and
                abs(x[:n]@self.volume[:n]-out['vPS'][0])<1.e-13 and
                abs(x[:n]@self.mass[:n]-out['mPS'][0])<1.e-11 and
                abs(x[:n].sum()-out['xPH'][0])<1.e-10 and
                abs(x[n-1]-out['xPA'][0])<1.e-10,'O, mass, water or volume balance')
        kg = x[n-1]*self.mass[n-1]
        i = self.labels.index('H+')
        require(kg>0 and out['vPS'][0]>0 and
                abs(math.log10(x[i]*out['gam'][i]/kg)+out['pH'])<controls.PH_EXPORT and
                abs((x@(self.A[:,-1]**2))/(2*kg)-out['IS'])<1.e-8, 'Activity or ionic strength')
        om = (self.A[n:]@out['uIC']-self.g[n:])/math.log(10.)
        cap = np.array(q['dul'][n:])/factor
        at = np.isclose(cap,x[n:],rtol=1.e-14,atol=0)
        # GEMS3K 5.4.1 has two exports for pure phases. ipm_main.cpp
        # evaluates mu/ln(10) directly. StabilityIndexes() in ipm_chemical.cpp
        # goes through Y_la (ipm_chemical2.cpp) and the two rounded constants
        # in m_const_base.h. Require one consistent encoding for the entire
        # solid vector. The physical complementarity check below uses om only.
        exported=out['omPH'][1:]
        consistent=(abs(om-exported)<1.e-7).all() or (
            abs(om*(0.434294481*2.302585093)-exported)<1.e-7).all()
        require(((x[n:]<=cap)|at).all() and
                np.allclose(x[n:],out['xPH'][1:],rtol=1.e-14,atol=0) and
                consistent,'Stock or dual inconsistency')
        gap = np.where(cap==0,0.,np.where(at,np.maximum(-om,0.),
                         np.where(x[n:]==0,np.maximum(om,0.),abs(om))))
        if gap.size and gap.max()>=self.affinity_limit:
            raise ValueError(f'Affinity {self.solids[gap.argmax()]} {gap.max():.9g}')
        return [float(abs(err).max()),float(abs(o)),float(abs(err[-1])),float(gap.max(initial=0))]


def _affinity_guess(native,check,q,phase,amount):
    """Bracket zero affinity on a feasible stock interval for a warm start only.

    At each point the native solver redistributes the original IC inventory.
    Never accept a constrained iterate. The caller releases both limits and
    audits the unrestricted return against q.
    """
    j=check.n+check.solids.index(phase)
    if phase=='Ferrosilite':
        # No inherited phase. Try the midpoint of the interval allowed by
        # the *existing* IC vector. No independent component is supplied.
        amount=.5*min(n/a for n,a in zip(q['bIC'],check.A[j],strict=True) if a>0)
    require(q['dll'][j]==0 and 0<amount<q['dul'][j],'No admissible '+phase+' interval')

    def point(n):
        lower,upper=q['dll'].copy(),q['dul'].copy()
        lower[j]=upper[j]=float(n)
        seed,_=native.solve(dict(q,dll=lower,dul=upper))
        si=float((check.A[j]@seed['uIC']-check.g[j])/math.log(10.))
        require(math.isfinite(si),'Invalid '+phase+' affinity')
        return seed,si

    lo,hi=0.,amount
    _,yl=point(lo)
    _,yh=point(hi)
    require(yl>0>yh,'No '+phase+' affinity crossing')
    best=None
    for _ in range(6):
        n=lo+(hi-lo)*yl/(yl-yh)
        if not lo<n<hi:
            break
        seed,y=point(n)
        if best is None or abs(y)<abs(best[1]):
            best=seed,y
        if y==0:
            break
        if y>0:
            lo,yl=n,y
        else:
            hi,yh=n,y
    require(best is not None,'No interior '+phase+' estimate')
    return best[0]


def can_retry_stock(mode, dissolve, stock, first_error, *, preview_divergence=False):
    """Only recover a native mass-balance refinement failure at a finite bound.

    The single-cell desktop preview may additionally retry a cold IPM dual
    divergence when a positive dissolution-only stock bound exists.  The retry
    only constructs a feasible seed and always certifies the original trial.
    """
    base = (mode == "SIA" and isinstance(first_error, str)
            and first_error.startswith("GEM_run (4) E03IPM:") and "MBR" in first_error
            and any(stock.get(k, 0.) > 0. for k in dissolve))
    divergence = (preview_divergence and mode == "SIA"
                  and isinstance(first_error, str)
                  and first_error.startswith("GEM_run ")
                  and "W14IPM:" in first_error
                  and "Divergence in dual solution approximation" in first_error
                  and any(stock.get(k, 0.) > 0. for k in dissolve))
    return base or divergence


def valid_stock_retry_history(mode, dissolve, stock, history):
    """The stock retry is only eligible immediately after the unscaled AIA."""
    return (isinstance(history, list) and len(history) == 1
            and isinstance(history[0], list) and len(history[0]) == 3
            and history[0][:2] == ["AIA", 1.] and type(history[0][1]) in (int, float)
            and can_retry_stock(mode, dissolve, stock, history[0][2]))


def solve_stock_retry(node, binding, audit, template, trial, dissolve):
    """Construct a same-contact guess, then solve and certify the original trial.

    Only the seed search may reopen positive dissolution-only bounds. Other
    caps (including zero), lower bounds, ICs and the thermodynamic point stay
    fixed. Never clip a seed to the original interval or publish it directly.
    """
    require(node.mode == "SIA", "Stock retry requires SIA")
    upper = trial["dul"].copy()
    for j, phase in enumerate(audit.solids, audit.n):
        if phase in dissolve and trial["dll"][j] == 0 < upper[j] < template["dul"][j]:
            upper[j] = template["dul"][j]
    require(upper != trial["dul"], "No positive inherited phase bound")
    auxiliary = dict(trial, dul=upper)
    seed, _ = node.solve(auxiliary)
    audit.check(auxiliary, seed, 1.)
    guess = initial_guess(binding, trial, seed)
    require(all(x >= lo for x, lo in zip(guess["xDC"], trial["dll"], strict=True)),
            "Stock seed below original limits")
    out, stats = node.solve(guess, same_domain_guess=True)
    audit.check(trial, out, 1.)
    return out, stats


def repeated_ipm_failure(failures):
    """Require the first three cold scales to exhaust the IPM iterations."""
    return len(failures)==3 and all(
        method=='AIA' and factor==expected and 'E06IPM:' in message
        for (method,factor,message),expected in zip(failures,(1.,3.,10.),strict=True))


INITIAL_STOCK='initial-stock-v1'


def initial_stock_candidate(binding,check,water,stock):
    """Select a starting method only. The ratio is not a reaction limit."""
    return (binding.get('initial_equilibrium') is True and check.redox
            and stock.get('Ilmenite',0.)>0 and math.fsum(stock.values())>water.get('H',math.inf))


def _initial_stock(node,binding,check,q,stock):
    """Speciate this A0 inventory with most inherited solids held, then release all."""
    lower=q['dll'].copy()
    for i,name in enumerate(check.solids,check.n):
        lower[i]=max(lower[i],.97*stock[name])
    seed,_=node.solve(dict(q,dll=lower))
    guess=initial_guess(binding,q,seed)
    out,stats=node.solve(guess,same_domain_guess=True)
    require(stats['SIA_error'] is None and out['NodeStatusCH']==6,'Initial SIA did not converge')
    return out,stats


def water_failure(reason):
    """Recognize native aqueous-axis divergence or the explicit solvent collapse diagnostic."""
    if not isinstance(reason,str):
        return None
    if 'W14IPM:' in reason and 'ICs:' in reason:
        axes=reason.split('ICs:')[-1].split()
        if {'B','C','Cl','Li'}<=set(axes):
            return 'W14IPM: ICs: '+' '.join(axes)
    # An audited pH/ionic strength discrepancy is a different error. Only
    # accept a native failure that explicitly exceeded the activity model range.
    prefix='the ionic strength of the aqueous phase is '
    marker=' mol/kg, above 100 mol/kg'
    if reason.startswith(('GEM_run (3) '+prefix,'GEM_run (7) '+prefix)) and marker in reason:
        detail=reason.split(marker,1)[0]
        try:
            strength=float(detail.split(prefix,1)[1])
        except ValueError:
            return None
        if math.isfinite(strength) and strength>100.:
            return detail+marker
    return None


def _water_axes_diverged(history):
    return all(isinstance(r,list) and len(r)==3 and water_failure(r[-1]) for r in history)


def _initial_history(history):
    return (isinstance(history,list) and len(history)==3 and _water_axes_diverged(history) and
            [r[:2] for r in history]==[['AIA',f] for f in (1.,3.,10.)])


def _same_bulk_divergence(history):
    """Repeated aqueous-axis failure, including a fully released same-cell guess."""
    return (isinstance(history,list) and len(history)==6 and _water_axes_diverged(history)
            and history[3][:2]==[INITIAL_STOCK,1.] and
            [r[:2] for r in history[:3]+history[4:]]==[['AIA',f] for f in (1.,3.,10.,.1,.01)])


def rank_batch(options, requests, *, native_defaults=True):
    """All candidates stay local until checked. No cross-cell SIA or fallback engine."""
    from .gem_redox import BASIS
    binding, table, dissolve, cold = options
    records = []
    from . import gem_trace_retry as trace
    retry = None
    with ExitStack() as stack, GemNode(binding, native_defaults=native_defaults and not cold) as native:
        tmpl = native.dump()
        check = Audit(binding,tmpl,table)
        from .activity_world import ActivityAudit
        activity = ActivityAudit(binding)
        for cell,domain,scale,water,stock,saved in requests:
            require(scale>0 and math.isfinite(scale),'Invalid normalization')
            key = fingerprint([cell,domain,scale,water,stock,sorted(dissolve)])
            record = None
            failures = []
            # Extensive rescaling only. Cold attempts never use a previous cell's guess.
            factors = (1.,3.,10.,5.,7.,11.,13.,17.,19.)
            attempts = [('AIA',f) for f in factors]
            if native.mode=='SIA' and 'Ferrosilite' in stock and 'Ferrosilite' in dissolve:
                if water.get('Fe',0.)==0.:
                    attempts += [('Fe-seed',f) for f in factors]
                else:
                    # With advected Fe the upper limit is not redundant. Generate
                    # feasible starting points on faces of the original polytope.
                    # When a cold solve diverges, retry from the interior before
                    # testing more remote faces. No physical cap is committed here.
                    attempts = [('AIA',1.),('AIA',3.),('AIA',.7),('AIA',.1),
                                ('Fs-start',1.),('Fs-half',1.),('Fs-near',1.),('Fs-zero',1.)]
                    attempts += [('AIA',f) for f in factors[2:]]
                    for method in ('Fs-half','Fs-near','Fs-zero','pyroxene-zero','Di-zero'):
                        attempts += [(method,f) for f in (1.,3.,10.,.7,.1) if (method,f) not in attempts]
            if native.mode=='SIA' and not dissolve:
                attempts.extend(('AIA',f) for f in (.7,.1,.5,2.,.3,.01,1.5,4.,8.,.2))
                # A reseed starts with the same AIA solve. If all AIA scales
                # diverged in Al/Mg/Si, first try the inherited pyrophyllite
                # face. Only the final unrestricted native solve can be used.
                reseed = [('reseed',f) for _,f in attempts]
                if not cold and stock.get('Pyrophyllite',0.)>0:
                    attempts.append(('dual-divergence',1.))
                attempts += reseed
                # Seed only a specifically rejected face, then remove the temporary
                # bound and solve the unmodified problem. Keep all native checks.
                if cold:
                    attempts += [(saved['method'],saved['factor'])] if (
                        saved['method'].startswith('face:') and saved['method'].split(':')[1] in check.solids
                        and saved['factor'] in (1.,3.,10.,.1)) else []
                else:
                    attempts.append(('rejected-faces',1.))
                    if table.get('balance_basis')==BASIS and stock.get('Anorthite',0.)>0:
                        # A repeated IPM iteration failure can persist across
                        # scales. Use the existing face seed protocol, releasing
                        # the temporary bound before solving the original trial.
                        attempts.insert(3,('anorthite-start',1.))
                if table.get('balance_basis')==BASIS:
                    if cold and saved['method']==trace.METHOD:
                        trace.validate(binding, saved)
                        attempts.append((trace.METHOD,1.))
                    elif not cold:
                        attempts.insert(3,('trace-start',1.))
                if stock.get('Albite',0.)>0:
                    attempts.insert(1,('Albite-bracket',1.))
                if (stock.get('Muscovite',0.)>0 and stock.get('Annite',0.)>0
                        and stock.get('Ferrosilite')==0.):
                    attempts.insert(1,('Ferrosilite-bracket',1.))
                    if not cold:
                        attempts.insert(1,('Fe-divergence',10.))
            if native.mode == "SIA" and any(stock.get(k, 0.) > 0. for k in dissolve):
                attempts.insert(1, ("stock-seed", 1.))
            if native.mode=='SIA' and not dissolve and initial_stock_candidate(binding,check,water,stock):
                if cold and saved['method']==INITIAL_STOCK:
                    require(_initial_history(saved.get('attempts')),'Missing initial stock divergence')
                attempts.insert(attempts.index(('AIA',10.))+1,(INITIAL_STOCK,1.))
            if cold:
                method = saved['method']
                factor = saved['factor']
                require(saved['key']==key and (method,factor) in attempts,'Cold input mismatch')
                attempts = [(method,factor)]
            for method,factor in attempts:
                if not cold and _same_bulk_divergence(failures):
                    break
                if not cold and method==INITIAL_STOCK:
                    if not _initial_history(failures):
                        continue
                    # Use both smaller normalizations before repeating any large solve.
                    for f in (.01,.1):
                        attempts.remove(('AIA',f))
                        attempts.insert(attempts.index((INITIAL_STOCK,1.))+1,('AIA',f))
                if method=='trace-start':
                    if trace.diopside_start(failures,stock):
                        method='face:Diopside:0.0'
                    elif trace.eligible(failures):
                        method=trace.METHOD
                    else:
                        continue
                if method=='anorthite-start':
                    if not repeated_ipm_failure(failures):
                        continue
                    method='face:Anorthite:0.0'
                if method == "stock-seed":
                    history = saved.get("attempts", []) if cold else failures
                    eligible = valid_stock_retry_history(native.mode, dissolve, stock, history)
                    if cold:
                        require(eligible, "Missing original stock retry failure")
                    elif not eligible:
                        continue
                if not cold and method in ('Fe-divergence','Ferrosilite-bracket'):
                    # Move an existing retry forward for the failure at muscovite
                    # exhaustion. This only constructs a feasible starting point.
                    error=failures[0][-1] if failures else ''
                    if not (('W14IPM:' in error and error.split()[-6:]==['Al','Fe','H','K','Mg','Si'])
                            or (method=='Ferrosilite-bracket' and error.startswith('Affinity Ferrosilite '))):
                        continue
                    if method=='Fe-divergence':
                        method='face:Ferrosilite:0.001'
                if method=='Albite-bracket' and not cold:
                    # Observed near the last increment of feldspar dissolution.
                    error=failures[0][-1] if failures else ''
                    if not (error.startswith('Affinity Albite ') or
                            ('W14IPM:' in error and error.split()[-7:]==['Al','Ca','Fe','H','K','Mg','Si'])):
                        continue
                if method=='dual-divergence':
                    if failures and all(r[0]=='AIA' and 'W14IPM:' in r[-1] and
                                        r[-1].split()[-3:]==['Al','Mg','Si'] for r in failures):
                        method='face:Pyrophyllite:0.0'
                    else:
                        continue
                if method=='rejected-faces':
                    faces = {r[-1].split()[1] for r in failures if r[-1].startswith('Affinity ')}
                    for name in sorted(faces):
                        for weight in (0.,1e-5,1e-3,.1,.5,1e-7):
                            attempts.extend((f'face:{name}:{weight}',f) for f in (1.,3.,10.,.1)
                                            if not any(v[:2]==[f'face:{name}:{weight}',f] for v in failures))
                    continue
                def scaled(values):
                    return {k:v*factor for k,v in values.items()}
                q = check.trial(tmpl,cell,scaled(water),scaled(stock),dissolve)
                if cold:
                    native.restore(saved['node'],cell,domain)
                    out = native.dump()
                    require(out==saved['node']['payload']['dbr'],'Native cold read mismatch')
                    metrics = check.check(q,out,factor)
                    record = saved
                    break
                require(saved is None,'Unexpected cached state')
                try:
                    if method==trace.METHOD:
                        if retry is None:
                            retry=stack.enter_context(trace.open_retry(binding,native.identity))
                        node,alt,activity_retry=retry
                        out,stats=trace.solve(node,alt,check,activity_retry,q)
                        # Transfer the unmodified DBR to the original checkpoint node.
                        # The producing package and its IPM digest remain in stats.
                        native.load(out)
                        require(native.dump()==out,'Trace DBR transfer changed the result')
                    elif method==INITIAL_STOCK:
                        out,stats=_initial_stock(native,binding,check,q,stock)
                    elif method == "stock-seed":
                        out,stats=solve_stock_retry(native,binding,check,tmpl,q,dissolve)
                    elif method in ('Albite-bracket','Ferrosilite-bracket'):
                        phase=method.split('-')[0]
                        seed=_affinity_guess(native,check,q,phase,stock[phase])
                        out,stats=native.solve(initial_guess(binding,q,seed),same_domain_guess=True)
                    elif method.startswith('face:'):
                        _,name,weight = method.split(':')
                        j = check.n+check.solids.index(name)
                        bound = 'dll' if float(weight)>0 else 'dul'
                        limit = q[bound].copy()
                        limit[j] = float(float(weight)*min(n/a for n,a in zip(q["bIC"],check.A[j]) if a>0))
                        seed,_ = native.solve(dict(q,**{bound:limit}))
                        out,stats = native.solve(initial_guess(binding,q,seed),same_domain_guess=True)
                    elif method=='reseed':
                        seed,_=native.solve(q)
                        out,stats=native.solve(initial_guess(binding,q,seed),same_domain_guess=True)
                    elif method!='AIA':
                        # Every seed must fit q, even when calculated in a larger
                        # initial search region. Never publish a seed as a result.
                        # Submit the exact original q for the final equilibrium.
                        if method=='Fe-seed':
                            init=implied_upper(binding,q,'Ferrosilite','Fe')
                        elif method=='Fs-start':
                            upper=q['dul'].copy()
                            j=check.n+check.solids.index('Ferrosilite')
                            upper[j]=min(upper[j]*1.1,tmpl['dul'][j])
                            init=dict(q,dul=upper)
                        elif method in ('Fs-half','Fs-near'):
                            upper=q['dul'].copy()
                            upper[check.n+check.solids.index('Ferrosilite')]*=(
                                .5 if method=='Fs-half' else .9)
                            init=dict(q,dul=upper)
                        else:
                            fixed={'Fs-zero':{'Ferrosilite'},'Di-zero':{'Diopside'},
                                   'pyroxene-zero':{'Ferrosilite','Enstatite','Diopside'}}[method]
                            upper=q['dul'].copy()
                            for k in fixed.intersection(dissolve,stock):
                                upper[check.n+check.solids.index(k)]=0.
                            init=dict(q,dul=upper)
                        seed,_=native.solve(init)
                        trial=initial_guess(binding,q,seed)
                        out,stats=native.solve(trial,same_domain_guess=True)
                    else:
                        out,stats=native.solve(q)
                    metrics=check.check(q,out,factor)
                    activity.check(dict(method=method,node=dict(payload=dict(
                        identity=native.identity,dbr=out))))
                except (ValueError,RuntimeError) as exc:
                    failures.append([method,factor,str(exc)])
                    continue
                snap=native.snapshot(cell,domain)
                require(out==snap['payload']['dbr'],'Unstable native state')
                record=dict(key=key,node=snap,attempts=failures,method=method,factor=factor,solver=stats)
                break
            # A looser IPM stop can leave a dissolved species inconsistent
            # after every allowed scale and SIA correction. Refine this one
            # original row once at the registered DK. Never reuse a failed DBR.
            if (record is None and not cold and native_defaults and not dissolve
                    and native.actual_controls['DK']>native.frozen_controls['DK']
                    and len(failures)>=3 and all(str(f[-1]).startswith('Dissolved activity ')
                                               for f in failures[:3])):
                request=(cell,domain,scale,water,stock,None)
                refined,=rank_batch(options,[request],native_defaults=False)
                if refined[2] is not None:
                    record,metrics=refined[2:]
                    record['ipm_refinement']=dict(initial=native.actual_controls,
                        final=native.frozen_controls,attempts=len(failures),first=failures[0])
                else:
                    failures.append(['registered-DK',1.,str(refined[3][:1])])
            records.append((cell,domain,record,failures if record is None else metrics))
    return records
