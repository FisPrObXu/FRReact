"""GEMS3K replay with the same nested growth masks as the class CT operator.

Prices are log10 activity shifts per 1e-4 m³/mol. They change neither the
database nor liquid pressure. Dissolution credits are recomputed per trial.
"""
from copy import deepcopy
from itertools import combinations
from math import log, fsum
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np

from .gem_ct_batch import Audit
from . import gem_numerics as controls
from .gem_node import GemNode,domain_key,ipm_controls
from .gem_system import fingerprint,verified,register,require

EPS=96*np.finfo(float).eps


def _activity_exhausted(failures,factor,reason):
    """Only retry a complete, uniform sequence of five failed activity checks."""
    return (reason=='Activity or ionic strength' and factor==10.
            and failures==[[v,reason] for v in (1.,.7,.1,3.)])


def _retry_activity(binding,node,check,q,out,factor):
    """Re-solve the target problem using only the supplied same-inventory guess."""
    from .gem_finite import initial_guess
    warm=dict(binding,mode='SIA')
    with GemNode(warm, native_defaults=node.actual_controls!=node.frozen_controls) as retry:
        require(retry.identity==dict(node.identity,mode='SIA'),'Changed activity retry system')
        result,stats=retry.solve(initial_guess(warm,q,out),same_domain_guess=True)
    require(stats['SIA_error'] is None and result['NodeStatusCH']==6,'Activity SIA failed')
    metrics=check.check(q,result,factor)
    node.load(result)
    require(node.dump()==result,'Activity DBR transfer mismatch')
    return result,metrics


# Hints are rank-local. They must never enter a persisted contact key or DBR.
_WARM_VERSION = 3
_WARM={}
_WARM_ORDER=[]
_WARM_MAX=4096
_WARM_STATS=dict(solves=0,hits=0,misses=0,stale=0,updates=0,evictions=0,
                 phase_switch_fallback=0,search_fallback=0,
                 active_additions=0,active_removals=0)


def warm_stats():
    """Passive counters for the accepted-step warm-start cache."""
    return dict(_WARM_STATS)


def reset_warm_cache():
    """Clear only the process-local warm-start hints; never chemical state."""
    _WARM.clear()
    _WARM_ORDER.clear()
    for key in _WARM_STATS:
        _WARM_STATS[key]=0


def bracketed_secant_bisect(func,lo,hi,*,flo=None,fhi=None,maxiter=64,
                            xtol=2e-13,rtol=1e-14,bisect_every=3):
    """Root in a proven sign-changing bracket, secant clamped with bisection fallback."""
    lo=float(lo); hi=float(hi)
    if lo>hi:
        lo,hi=hi,lo
        flo,fhi=fhi,flo
    if flo is None:
        flo=float(func(lo))
    if fhi is None:
        fhi=float(func(hi))
    require(np.isfinite([lo,hi,flo,fhi]).all(),'Invalid scalar bracket')
    if flo==0.:
        return lo
    if fhi==0.:
        return hi
    require((flo>0.)!=(fhi>0.),'Root not bracketed')
    for iteration in range(maxiter):
        width=hi-lo
        if width<=0. or width<=xtol+rtol*max(1.,abs(lo),abs(hi)):
            break
        if fhi==flo or iteration % bisect_every == bisect_every-1:
            x=.5*(lo+hi)
        else:
            x=lo-flo*(hi-lo)/(fhi-flo)
            if not np.isfinite(x) or not (lo<x<hi):
                x=.5*(lo+hi)
        fx=float(func(x))
        if not np.isfinite(fx):
            x=.5*(lo+hi)
            fx=float(func(x))
            require(np.isfinite(fx),'Non-finite bracket function')
        if fx==0.:
            return x
        if (fx>0.)==(flo>0.):
            lo,flo=x,fx
        else:
            hi,fhi=x,fx
    return .5*(lo+hi)


def support(shared,row,phases,selected):
    """Extract the owned physical volume and releasable amounts by phase name."""
    ids=[phases.index(k) for k in selected]
    require(len(set(ids))==len(ids) and
            not np.any(np.delete(shared.stock[row],ids)), 'Missing inherited phase')
    return dict(available=shared.available_m3[row].tolist(),
                mask=shared.precipitate[row][:,ids].tolist(),
                release=shared.dissolution[row][:,ids].tolist(),phases=list(selected),
                parent=shared.stock[row,ids].tolist(),vm=shared.molar_volume[ids].tolist())


def film_support(phases,stock,vm,free):
    """The whole target class is owned by the film. Throat placement is separate."""
    return dict(available=[float(free),0.],mask=[[True]*len(phases),[False]*len(phases)],
                release=[(stock*vm).tolist(),[0.]*len(phases)],phases=list(phases),
                parent=stock.tolist(),vm=vm.tolist())


class Ledger:
    def __init__(self,budget):
        self.budget=budget
        self.phases=budget['phases']
        self.free,self.mask,self.credit,self.old,self.vm=(
            np.asarray(budget[k]) for k in ('available','mask','release','parent','vm'))
        n=len(self.phases)
        if n==0 and self.mask.shape==(2,0):
            self.mask=self.mask.astype(bool)
        require(n==len(set(self.phases)) and self.free.shape==(2,) and
                self.mask.shape==self.credit.shape==(2,n) and self.vm.shape==self.old.shape==(n,)
                and self.mask.dtype==bool and not (self.mask[1]&~self.mask[0]).any()
                and (self.vm>0).all() and all(np.isfinite(v).all() and (v>=0).all()
                    for v in (self.old,self.vm,self.free,self.credit))
                and (self.credit<=self.old*self.vm*(1+EPS)).all()
                and (self.credit[1]<=self.credit[0]*(1+EPS)).all()
                and self.free[1]<=self.free[0]*(1+EPS),'Invalid nested volume ledger')
        self.enabled=self.mask.any(axis=1)
        # The site sum of n_i*vm and (sum n_i)*vm can round to adjacent
        # floats. This mask only selects trial equalities. balance() always
        # uses the original site sum, including its last bit.
        total=self.old*self.vm
        # Three fully wetted classes can also differ by two ulps. Only
        # native equality proposals use this mask, never ledger acceptance.
        toward=np.nextafter(self.credit[0],total)
        self.release_pivot=(self.credit[0]==total)|(
            (self.credit[0]>0)&(np.nextafter(toward,total)==total))

    def validate(self,scale,stock,rows,dissolve):
        require(np.isfinite(scale) and scale>0 and set(stock)==set(self.phases) and
                all(self.vm[j]==rows[k].get('V_geometry_m3_mol',rows[k]['V_m3_mol']) and
                    abs(stock[k]*scale-self.old[j])<=EPS*self.old[j] and
                    (self.mask[0,j] == (k not in dissolve)) for j,k in enumerate(self.phases)),
                'Volume, support or stock mismatch')

    def balance(self,x):
        change=x-self.old
        require(x.shape==self.old.shape and np.isfinite(x).all() and (x>=0).all() and
                (change[~self.mask[0]]<=EPS*self.old[~self.mask[0]]).all(),
                'Growth at a forbidden site')
        loss=np.divide(np.maximum(-change,0.),self.old,out=np.zeros_like(change),where=self.old>0)
        released=self.credit@loss
        used=self.mask@(np.maximum(change,0.)*self.vm)
        gap=self.free+released-used
        return gap,self.free+released,used

    def valid(self,x,p,slack=EPS):
        gap,space,_=self.balance(x)
        return (p>=0).all() and not (p[~self.enabled]>0).any() and (
            gap>=0).all() and (gap[p>0]<=slack*space[p>0]).all()


class UnresolvedVolume(ValueError):
    """No certified volume after the unmodified multiplier search."""


class Contact:
    refine_ipm=False

    def __init__(self,binding,table,dissolve,job,budget):
        self.binding,self.table,self.dissolve=binding,table,dissolve
        cell,domain,scale,fluid,stock=job
        domain_key(cell,domain)
        self.cell,self.domain,self.scale,self.fluid,self.stock=job
        self.ledger=l=Ledger(budget)
        self.rows={r['key']:r for r in table['species'] if r['state']=='Solid'}
        l.validate(scale,stock,self.rows,dissolve)
        self.key=fingerprint([job,budget,binding['sha256'],binding['mode'],fingerprint(table),sorted(dissolve)])
        self.bounded=controls.bounded(binding)
        if self.bounded:
            self.key=fingerprint([self.key,controls.BOUNDED])
        self.trace=[]
        self.cache={}
        self._singular_prices={}
        self._coarse_retry=False
        system,payload=verified(binding)
        require(binding['source'].endswith(fingerprint(table)), 'Base table mismatch')
        self.data=payload
        self.ids=[system['species'].index(self.rows[k]['label']) for k in l.phases]
        self.rt=8.31451*table['T_K']*log(10.)
        self._phase_switch=False
        self._warm_used=False

    def pack(self,val):
        payload=dict(key=self.key,result=val[3],trace=self.trace)
        record=dict(payload=payload,sha256=fingerprint(payload))
        if self.bounded:
            record['diagnostics']=self.diagnostics(np.asarray(val[3]['price'],dtype=float),val)
        return record

    def _warm_context(self):
        # One slot per owner so a newer parent supersedes the earlier hint.
        return int(self.cell), str(self.domain)

    def _warm_identity(self):
        # self.key already commits the entire job (including liquid and scale),
        # budgets, phase permissions, table and native binding. The dispatch
        # scope additionally distinguishes identical local inputs after a switch.
        return (self.key, self.binding.get('warm_scope'), _WARM_VERSION,
                controls.BOUNDED, controls.AFFINITY, controls.VOLUME, controls.ROOT,
                type(self)._search, type(self)._warm_active_search, type(self).evaluate,
                type(self).certify, Ledger.balance, Audit.check, GemNode.solve)

    def _warm_lookup(self):
        entry=_WARM.get(self._warm_context())
        if entry is None:
            _WARM_STATS['misses']+=1
            return None
        l=self.ledger
        if (entry.get('identity') != self._warm_identity() or
                entry.get('phases')!=list(l.phases) or
                entry.get('binding')!=self.binding['sha256'] or
                entry.get('table')!=fingerprint(self.table) or
                entry.get('dissolve')!=sorted(self.dissolve) or
                entry.get('bounded')!=bool(self.bounded) or
                len(entry.get('post_stock',()))!=len(l.old) or
                len(entry.get('old_stock',()))!=len(l.old)):
            _WARM_STATS['stale']+=1
            return None
        if not np.array_equal(entry['old_stock'], l.old):
            _WARM_STATS['stale']+=1
            return None
        price=np.asarray(entry.get('price',()),dtype=float)
        if price.shape!=(2,) or not np.isfinite(price).all() or (price<0.).any():
            _WARM_STATS['stale']+=1
            return None
        _WARM_STATS['hits']+=1
        return dict(entry,price=price,match='same_parent')

    def _remember_warm(self,record):
        result=record.get('payload',{}).get('result')
        if not isinstance(result,dict):
            return
        l=self.ledger
        try:
            x=np.asarray(result.get('stock',()),dtype=float)
            price=np.asarray(result.get('price',()),dtype=float)
        except (TypeError,ValueError):
            return
        if (x.shape!=l.old.shape or not np.isfinite(x).all() or (x<0.).any() or
                price.shape!=(2,) or not np.isfinite(price).all() or (price<0.).any()):
            return
        pivots={}
        for name,value in (result.get('pivots') or {}).items():
            try:
                val=float(value)
            except (TypeError,ValueError):
                continue
            if np.isfinite(val) and val>0.:
                pivots[str(name)]=val
        entry=dict(identity=self._warm_identity(),binding=self.binding['sha256'],table=fingerprint(self.table),
                   dissolve=sorted(self.dissolve),bounded=bool(self.bounded),
                   cell=int(self.cell),domain=str(self.domain),phases=list(l.phases),
                   old_stock=[float(v) for v in l.old],
                   post_stock=[float(v) for v in x],
                   price=[float(v) for v in price],pivots=pivots,
                   support=[int(v) for v in np.flatnonzero(x>0)],
                   factor=result.get('factor'),
                   equal_pivots=bool(result.get('equal_pivots',False)),
                   lower_face=result.get('lower_face'))
        key=self._warm_context()
        if key not in _WARM:
            _WARM_ORDER.append(key)
        _WARM[key]=entry
        _WARM_STATS['updates']+=1
        while len(_WARM_ORDER)>_WARM_MAX:
            old=_WARM_ORDER.pop(0)
            _WARM.pop(old,None)
            _WARM_STATS['evictions']+=1

    def _warm_active_search(self,warm,unconstrained):
        l=self.ledger
        price=np.asarray(warm['price'],dtype=float).copy()
        if price.shape!=(2,) or not np.isfinite(price).all() or (price<0.).any():
            _WARM_STATS['stale']+=1
            return None
        warm_support=set(int(v) for v in warm.get('support',[]))

        def support(value):
            return set(int(k) for k in np.flatnonzero(value[0]>0))

        class PhaseSwitch(Exception):
            pass

        def check_switch(value):
            if support(value)!=warm_support:
                raise PhaseSwitch

        # For an exact retry where the cached solution used
        # native pivot equalities, replay those exact active constraints
        # first.  The ordinary active-set path below treats small positive
        # pivots as upper bounds and drops them when they are not above the
        # inherited stock, losing the equality information and repeating the
        # full search.  A non-certifying equality replay falls through
        # unchanged to the active-set search.
        if warm.get('match')=='same_parent' and warm.get('equal_pivots'):
            cached={}
            valid=True
            for name,value in (warm.get('pivots') or {}).items():
                if name not in l.phases:
                    valid=False
                    break
                j=l.phases.index(name)
                try:
                    cap=float(value)
                except (TypeError,ValueError):
                    valid=False
                    break
                if not np.isfinite(cap) or cap<=0. or not l.mask[0,j]:
                    valid=False
                    break
                cached[j]=cap
            if valid and cached:
                factor=warm.get('factor')
                try:
                    factor=float(factor)
                    if not np.isfinite(factor) or factor<=0.:
                        factor=None
                except (TypeError,ValueError):
                    factor=None
                attempts=(factor,None) if factor is not None else (None,)
                for normalization in attempts:
                    try:
                        extra={} if normalization is None else dict(normalization=normalization)
                        value=self.evaluate(price,caps=cached,equalities=True,**extra)
                    except (ValueError,RuntimeError):
                        continue
                    try:
                        check_switch(value)
                    except PhaseSwitch:
                        _WARM_STATS['phase_switch_fallback']+=1
                        self._phase_switch=True
                        return None
                    if self.certify(price,value):
                        self._warm_used=True
                        return value

        caps={}
        for name,value in (warm.get('pivots') or {}).items():
            if name not in l.phases:
                continue
            j=l.phases.index(name)
            try:
                cap=float(value)
            except (TypeError,ValueError):
                continue
            if not np.isfinite(cap) or cap<=0.:
                continue
            # A warm pivot equal to the inherited stock cannot be passed to the
            # native solver as an upper bound; the constrained solve would be
            # degenerate.  Remove it from the active set and let the price
            # bracket reopen a fresh headroom for any phase that must grow.
            if cap<=l.old[j]:
                _WARM_STATS['active_removals']+=1
                continue
            if not l.mask[0,j]:
                _WARM_STATS['active_removals']+=1
                continue
            caps[j]=cap

        def evaluate_candidate(p,c):
            try:
                return self.evaluate(p,caps=c or None)
            except (ValueError,RuntimeError):
                return None

        def drop_worst_cap():
            if not caps:
                return False
            # Prefer dropping the pivot with the least headroom first, since a
            # nearly coincident old bound is the most likely stale constraint.
            j=min(caps,key=lambda k:(caps[k]-l.old[k],k))
            del caps[j]
            _WARM_STATS['active_removals']+=1
            return True

        value=evaluate_candidate(price,caps)
        while value is None and caps:
            drop_worst_cap()
            value=evaluate_candidate(price,caps)
        if value is None:
            _WARM_STATS['search_fallback']+=1
            return None
        try:
            check_switch(value)
        except PhaseSwitch:
            _WARM_STATS['phase_switch_fallback']+=1
            self._phase_switch=True
            return None
        if self.certify(price,value):
            self._warm_used=True
            return value
        for _ in range(3):
            gap,space,_=l.balance(value[0])
            changed=False
            for j in list(caps):
                if j>=len(l.phases) or value[0][j]<=l.old[j] or not l.mask[0,j]:
                    del caps[j]
                    _WARM_STATS['active_removals']+=1
                    changed=True
            trial_price=price.copy()
            trial_value=value
            gap,space,_=l.balance(trial_value[0])
            for axis in np.flatnonzero(l.enabled):
                if not (trial_price[axis]>0. or gap[axis]<0.):
                    continue
                cur=float(trial_price[axis])
                scale=max(l.free[axis]+float(l.credit.sum(axis=1)[axis])+abs(gap[axis]),1.)
                cap_map=caps

                def margin(a):
                    pp=trial_price.copy()
                    pp[axis]=float(a)
                    vv=evaluate_candidate(pp,cap_map)
                    if vv is None:
                        raise ValueError('native bracket failure')
                    check_switch(vv)
                    return float(vv[1][axis])/scale

                try:
                    if cur>0.:
                        fcur=float(trial_value[1][axis])/scale
                    else:
                        f0=margin(0.)
                        if f0>=0.:
                            trial_price[axis]=0.
                            trial_value=evaluate_candidate(trial_price,cap_map)
                            if trial_value is None:
                                _WARM_STATS['search_fallback']+=1
                                return None
                            check_switch(trial_value)
                            continue
                        fcur=None
                        lo=0.; flo=f0; hi=None; fhi=None
                    if cur>0.:
                        if fcur>=0.:
                            hi=cur; fhi=fcur
                            lo=cur*.5
                            flo=margin(lo)
                            for _ in range(20):
                                if flo<=0.:
                                    break
                                hi,lo=lo,lo*.5
                                fhi=flo
                                flo=margin(lo)
                            if flo>0.:
                                _WARM_STATS['search_fallback']+=1
                                return None
                        else:
                            lo=cur; flo=fcur
                            hi=max(cur*1.5,.125)
                            fhi=margin(hi)
                            for _ in range(24):
                                if fhi>=0.:
                                    break
                                lo,hi=hi,hi*2.
                                flo=fhi
                                fhi=margin(hi)
                            if fhi<0.:
                                _WARM_STATS['search_fallback']+=1
                                return None
                    else:
                        hi=.125
                        fhi=margin(hi)
                        for _ in range(24):
                            if fhi>=0.:
                                break
                            lo,hi=hi,hi*2.
                            flo=fhi
                            fhi=margin(hi)
                        if fhi<0.:
                            _WARM_STATS['search_fallback']+=1
                            return None
                    root=bracketed_secant_bisect(
                        margin,lo,hi,flo=flo,fhi=fhi,maxiter=32,
                        xtol=max(2e-13,1e-13*max(1.,hi)),rtol=1e-14)
                    trial_price[axis]=float(root)
                    vv=evaluate_candidate(trial_price,cap_map)
                    if vv is None:
                        _WARM_STATS['search_fallback']+=1
                        return None
                    check_switch(vv)
                    trial_value=vv
                except PhaseSwitch:
                    _WARM_STATS['phase_switch_fallback']+=1
                    self._phase_switch=True
                    return None
                except ValueError:
                    _WARM_STATS['search_fallback']+=1
                    return None
                gap,space,_=l.balance(trial_value[0])
            price=trial_price
            value=trial_value
            if self.certify(price,value):
                self._warm_used=True
                return value
            answer=self.volume_secant(price,value)
            if answer is None:
                answer=self.polish(price,value)
            if answer is not None:
                try:
                    check_switch(answer)
                except PhaseSwitch:
                    _WARM_STATS['phase_switch_fallback']+=1
                    self._phase_switch=True
                    return None
                if not self.certify(price,answer):
                    _WARM_STATS['search_fallback']+=1
                    return None
                names={l.phases[j] for j in caps}
                added_names={k for k in (answer[3].get('pivots') or {}) if k not in names}
                if added_names:
                    _WARM_STATS['active_additions']+=len(added_names)
                self._warm_used=True
                return answer
            if not changed and np.array_equal(price,trial_price):
                break
        _WARM_STATS['search_fallback']+=1
        return None

    def shifted(self,p,pivots,path):
        """Preserve every IPM and DBR input, modifying only the auxiliary solid potentials."""
        shift=(p@self.ledger.mask)*self.ledger.vm/1.e-4
        shift[list(pivots)]=0.
        return self.auxiliary(shift,path)

    def auxiliary(self,shift,path):
        """Create a local DCH for a proposed vector of log10 solid shifts."""
        if not np.any(shift):
            return self.binding,self.table
        doc=deepcopy(self.table)
        rows={r['key']:r for r in doc['species'] if r['state']=='Solid'}
        dch=json.loads(self.data['dch'])
        data=dch[0]['dch']
        for j,k in enumerate(self.ledger.phases):
            idx=self.ids[j]
            require(data['G0'][idx]==rows[k]['G_J_mol'] and data['V0'][idx]==rows[k]['V_m3_mol'],
                    'Unexpected base energy or molar volume')
            data['G0'][idx]=rows[k]['G_J_mol']=float(rows[k]['G_J_mol']+shift[j]*self.rt)
        for role in ('ipm','dbr'):
            (path/(role+'.json')).write_bytes(self.data[role])
        (path/'dch.json').write_text(json.dumps(dch,allow_nan=False))
        entry=path/'aux.lst'
        entry.write_text('-j "dch.json" "ipm.json" "dbr.json"\n')
        return register(entry,'CT nested '+fingerprint(doc)),doc

    def original_affinity(self,check,out):
        """Compute from original potentials, independent of the auxiliary solid shifts."""
        return np.array([fsum(a*u for a,u in zip(check.A[idx],out['uIC'],strict=True))/log(10.)
            -self.rows[k]['G_J_mol']/self.rt for idx,k in zip(self.ids,self.ledger.phases,strict=True)])

    def _price_seed(self,p):
        """Nearest audited, unpinned DBR of this contact, never another cell or step."""
        candidates=((np.linalg.norm(p-price),v[3]) for (price,caps,norm,fixed),v in self.cache.items()
                    if not caps and norm is None and not fixed and any(price)
                    and v[3]['sign_error']<controls.AFFINITY_SEARCH)
        return min(candidates,key=lambda pair:pair[0],default=(None,None))[1]

    def evaluate(self,p,*,caps=None,saved=None,normalization=None,equalities=False):
        p=np.asarray(p,dtype=float)
        l=self.ledger
        require(p.shape==(2,) and np.isfinite(p).all() and (p>=0).all(),'Invalid price')
        caps={} if caps is None else caps
        replay_equal=saved is not None and saved.get('equal_pivots') is True
        require(all(0<=j<len(l.phases) and l.mask[0,j] and np.isfinite(cap) and
                    (cap>=l.old[j] or (0<cap<l.old[j] and p[0]>0 and p[1]==0 and
                     (l.credit[0,j]==l.old[j]*l.vm[j] or ((equalities or replay_equal) and
                      l.release_pivot[j])))) for j,cap in caps.items()),'Invalid capacity pivot')
        # At the W/N change several pivots can have nearly coincident
        # active bounds. Solve those auxiliary equalities directly. Check
        # *both* signs of the original reduced affinity below, as for DUL.
        # Old certificates used only upper bounds and must replay as such.
        eligible=bool(caps) and p[0]>0 and p[1]==0 and min(caps.values())>0
        if (p[0]==0 and p[1]>0 and len(caps)==1 and (equalities or replay_equal)):
            j=next(iter(caps))
            # A body pivot is a trial equality for a growing, body-exclusive
            # phase. Its original affinity and both ledgers are still audited.
            eligible=bool(l.mask[1,j] and caps[j]>l.old[j] and not self.dissolve)
        fixed=(equalities or (eligible and len(caps)>=3)) if saved is None else replay_equal
        require(not fixed or eligible,'Invalid native pivot equalities')
        trial_key=(tuple(p),tuple(sorted(caps.items())),normalization,fixed)
        if saved is None and trial_key in self.cache:
            return self.cache[trial_key]
        # The Ti search and the general bracket can visit the same price.
        # Remember only a complete set of singular cold solves for this
        # contact. A failure has no margin or sign and cannot enter cache.
        unpinned=saved is None and not caps and normalization is None
        can_seed=(unpinned and p.any() and bool(self.cache) and self.binding['mode']=='SIA')
        seed=self._price_seed(p) if can_seed else None
        if unpinned and trial_key in self._singular_prices and seed is None:
            raise ValueError(self._singular_prices[trial_key])
        with TemporaryDirectory() as tmp:
            binding,doc=self.shifted(p,caps,Path(tmp))
            with GemNode(binding, native_defaults=saved is None and not self.refine_ipm) as node:
                tmpl=node.dump()
                check=Audit(binding,tmpl,doc)
                # A provisional shifted equilibrium determines the capacity bracket.
                # Keep the strict localization criterion unless this very candidate
                # already obeys both physical capacity ledgers. A recovered DBR
                # is checked against the user-configured final acceptance limit.
                if saved is None and p.any():
                    check.affinity_limit=controls.AFFINITY_SEARCH
                def checked_trial(q,out,factor):
                    try:
                        return check.check(q,out,factor)
                    except ValueError as exc:
                        if (not str(exc).startswith('Affinity ') or
                                not check.affinity_limit<controls.AFFINITY):
                            raise
                        stock=np.array([out['xDC'][i] for i in self.ids])*(self.scale/factor)
                        if not l.valid(stock,p,controls.VOLUME if self.bounded else EPS):
                            raise
                        prior=check.affinity_limit
                        try:
                            check.affinity_limit=controls.AFFINITY
                            return check.check(q,out,factor)
                        finally:
                            check.affinity_limit=prior
                allowed=(1.,.7,.1,3.,10.)
                if fixed:
                    # Other extensive scales already used in the native
                    # batch may represent a pair of equalities more closely.
                    allowed+=(5.,7.,11.,13.,17.,19.)
                if saved is not None and not caps and not p.any():
                    # Additional extensive normalisations used by rank_batch.
                    allowed+= (5.,7.,11.,13.,17.,19.,.5,2.,.3,.01,1.5,4.,8.,.2)
                if len(caps)==1 and next(iter(caps.values()))>0:
                    unit=self.scale/next(iter(caps.values()))
                    if np.isfinite(unit) and unit>0:
                        if len(l.phases)==1:
                            allowed=(unit,*allowed)
                        elif fixed:
                            allowed=(*allowed,unit)
                attempts=[(factor,None) for factor in allowed] if saved is None else [(saved['factor'],None)]
                if normalization is not None:
                    require(saved is None and caps,'Normalization only for a fresh volume pivot')
                    attempts=[(normalization,None)]
                if seed is not None and binding['mode']=='AIA':
                    # Cross a region of failed cold solves by continuation in
                    # the auxiliary chemical potentials. Keep q, TP, bounds,
                    # audit and the final certificate at the *target* price.
                    index=0 if 'price_sia' in seed else len(attempts)
                    attempts.insert(index,(seed['factor'],seed))
                failures=[]
                all_cold_failed=unpinned
                for factor,price_seed in attempts:
                    require(factor in allowed,'Unknown extensive normalization')
                    q=check.trial(tmpl,self.cell,{k:v*factor for k,v in self.fluid.items()},
                                  {k:v*factor for k,v in self.stock.items()},self.dissolve)
                    for j,cap in caps.items():
                        q['dul'][self.ids[j]]=(1. if cap>0 and factor==self.scale/cap else
                                               float(cap/self.scale*factor))
                        if fixed:
                            q['dll'][self.ids[j]]=q['dul'][self.ids[j]]
                    # At a phase disappearance IPM sometimes returns a trace
                    # with negative affinity. Test its lower face by solving
                    # again at the same bIC. Keep the shifted standard state
                    # and verify the sign independently, including on replay.
                    lower=saved.get('lower_face') if saved is not None else None
                    restarted=saved.get('interior_start') if saved is not None else None
                    activity_sia=False
                    def at_lower(name):
                        idx=self.ids[l.phases.index(name)]
                        require(p[0]>0 and name not in self.dissolve and
                                l.phases.index(name) not in caps and q['dll'][idx]==0,
                                'Invalid lower-face auxiliary solve')
                        upper=q['dul'].copy()
                        upper[idx]=0.
                        return dict(q,dul=upper)
                    try:
                        if price_seed is not None:
                            source=price_seed['snapshot']['payload']['dbr']
                            out,_=_retry_activity(binding,node,check,q,source,factor)
                            all_cold_failed=False
                        elif saved is None:
                            out,_=node.solve(q)
                            all_cold_failed=False
                        else:
                            node.restore(saved['snapshot'],self.cell,self.domain)
                            out=node.dump()
                            require(out==saved['snapshot']['payload']['dbr'],'Cold DBR mismatch')
                        if lower is not None:
                            q=at_lower(lower)
                        try:
                            metrics=checked_trial(q,out,factor)
                        except ValueError as exc:
                            if saved is not None or not p[0]>0:
                                raise
                            if (_activity_exhausted(failures,factor,str(exc)) and unpinned and not self.dissolve
                                    and self.binding['mode']=='SIA' and binding['mode']=='AIA'
                                    and check.redox):
                                failures.append([factor,str(exc)])
                                out,metrics=_retry_activity(binding,node,check,q,out,factor)
                                activity_sia=True
                            elif str(exc).startswith('Affinity '):
                                name=str(exc)[len('Affinity '):].rsplit(' ',1)[0]
                                idx=self.ids[l.phases.index(name)]
                                if not (out['xDC'][idx]>0 and out['omPH'][idx-check.n+1]<0):
                                    raise
                                lower=name
                                original_trial,interior=q,out
                                q=at_lower(name)
                                out,_=node.solve(q)
                                metrics=checked_trial(q,out,factor)
                            else:
                                raise
                        if lower is not None:
                            idx=self.ids[l.phases.index(lower)]
                            si=(check.A[idx]@out['uIC']-check.g[idx])/log(10.)
                            if (saved is None and out['xDC'][idx]==0 and si>0
                                    and self.binding['mode']=='SIA' and not self.dissolve and not caps):
                                # Exclusion supersaturates the solid. Reopen the original
                                # shifted problem with a same-cell interior guess, once.
                                from .gem_trace_retry import predictor
                                from .gem_finite import initial_guess
                                q=original_trial
                                warm=dict(binding,mode='SIA')
                                with GemNode(warm, native_defaults=node.actual_controls!=node.frozen_controls) as retry:
                                    require(retry.identity==dict(node.identity,mode='SIA'),
                                            'Changed interior retry system')
                                    guess=predictor(check,q,interior)
                                    out,_=retry.solve(initial_guess(warm,q,guess),same_domain_guess=True)
                                node.load(out)
                                require(node.dump()==out,'Interior DBR transfer mismatch')
                                metrics=checked_trial(q,out,factor)
                                restarted,lower=lower,None
                            else:
                                require(out['xDC'][idx]==0 and si<=0,'Unstable lower-face auxiliary solve')
                        if restarted is not None:
                            require(lower is None and p[0]>0 and not caps and not self.dissolve
                                    and self.binding['mode']=='SIA' and restarted in l.phases
                                    and out['xDC'][self.ids[l.phases.index(restarted)]]>0
                                    and out['NodeStatusCH']==6,'Invalid interior restart')
                        if fixed:
                            require(all(out['xDC'][self.ids[j]]==q['dul'][self.ids[j]]
                                        for j in caps),'Unmet native pivot equality')
                    except (RuntimeError,ValueError) as exc:
                        if saved is not None:
                            raise
                        failures.append([factor,str(exc)])
                        continue
                    break
                else:
                    message='Native equilibrium failed '+str(failures)
                    if all_cold_failed and all(reason.startswith('GEM_run (4) E07IPM:')
                                              for _,reason in failures):
                        self._singular_prices[trial_key]=message
                    raise ValueError(message)
                x=np.array([out['xDC'][j] for j in self.ids])*(self.scale/factor)
                gap,space,used=l.balance(x)
                original=self.original_affinity(check,out)
                residual=original-(p@l.mask)*l.vm/1.e-4
                error=0.
                for j,k in enumerate(l.phases):
                    if k in self.dissolve and l.old[j]==0:
                        continue
                    if x[j]==0:
                        e=max(0.,residual[j])
                    elif k in self.dissolve and abs(x[j]-l.old[j])<=1.e-14*l.old[j]:
                        e=max(0.,-residual[j])
                    else:
                        e=abs(residual[j])
                    error=max(error,e)
                report=dict(price=p.tolist(),factor=factor,pivots={l.phases[j]:v for j,v in caps.items()},
                            stock=x.tolist(),free=gap.tolist(),released=(space-l.free).tolist(),
                            occupied=used.tolist(),affinity=original.tolist(),effective=residual.tolist(),
                            sign_error=float(error),audit=metrics)
                if lower is not None:
                    j=l.phases.index(lower)
                    require(x[j]==0 and residual[j]<=0,'Unstable original lower face')
                    report['lower_face']=lower
                if restarted is not None:
                    report['interior_start']=restarted
                if fixed:
                    report['equal_pivots']=True
                if price_seed is not None or (saved is not None and 'price_sia' in saved):
                    origin=price_seed['price'] if price_seed is not None else saved['price_sia']
                    source=np.asarray(origin,dtype=float)
                    require(not caps and p.any() and self.binding['mode']=='SIA' and binding['mode']=='AIA'
                            and lower is None and restarted is None and out['NodeStatusCH']==6
                            and source.shape==(2,) and np.isfinite(source).all() and (source>=0).all()
                            and source.any() and not np.array_equal(source,p),'Invalid price SIA provenance')
                    report['price_sia']=origin
                if activity_sia or (saved is not None and 'activity_sia' in saved):
                    require((saved is None or saved['activity_sia'] is True) and not caps and p[0]>0
                            and self.binding['mode']=='SIA' and binding['mode']=='AIA' and check.redox
                            and not self.dissolve and lower is None and restarted is None
                            and factor==10. and out['NodeStatusCH']==6,'Invalid activity SIA provenance')
                    report['activity_sia']=True
                if saved is not None and 'pivot_sia' in saved:
                    require(fixed and self.binding['mode']=='SIA' and not self.dissolve
                            and lower is None and restarted is None and out['NodeStatusCH']==6
                            and type(saved['pivot_sia']) is int and 1<=saved['pivot_sia']<=12,
                            'Invalid pivot SIA provenance')
                    report['pivot_sia']=saved['pivot_sia']
                snap=node.snapshot(self.cell,self.domain) if saved is None else saved['snapshot']
                value=(x,gap,space,dict(report,snapshot=snap))
                if saved is None:
                    self.trace.append(dict(report,failed=failures))
                    self.cache[trial_key]=value
                return value

    def diagnostics(self,p,value):
        """Passive per-phase and volume-ledger evidence for a certified return."""
        l=self.ledger
        x,gap,space,report=value
        price=np.asarray(p,dtype=float)
        x=np.asarray(x,dtype=float)
        gap=np.asarray(gap,dtype=float)
        space=np.asarray(space,dtype=float)
        slack=controls.VOLUME if self.bounded else EPS
        correction=x-l.old
        abs_correction=np.abs(correction)
        scale=np.maximum(np.abs(x),np.abs(l.old))
        relative=np.divide(abs_correction,scale,out=np.zeros_like(abs_correction),where=scale>0)
        active=price>0
        priced_space=active & (space>0)
        relative_gap=np.divide(gap,slack*space,out=np.zeros_like(gap),where=priced_space)
        gap_ok=bool((gap>=0).all())
        priced_ok=bool((gap[active]<=slack*space[active]).all()) if active.any() else True
        sign_error=float(report['sign_error'])
        volume_ok=bool(l.valid(x,price,slack))
        certified=bool(self.certify(price,value))
        effective=[float(v) for v in report['effective']]
        return dict(profile=controls.BOUNDED if self.bounded else 'strict',
                    phases=list(l.phases),
                    evaluations=len(self.trace),coarse_retry=bool(self._coarse_retry),
                    sign_error=sign_error,sign_limit=controls.AFFINITY,
                    sign_ok=bool(sign_error<controls.AFFINITY),
                    affinity_residual=effective,
                    affinity_abs_max=float(np.max(np.abs(effective))) if effective else 0.,
                    correction_abs=abs_correction.tolist(),
                    correction_relative=relative.tolist(),
                    max_correction=float(abs_correction.max()) if abs_correction.size else 0.,
                    max_relative_correction=float(relative.max()) if relative.size else 0.,
                    volume_sites=['body','film'],
                    volume_free=gap.tolist(),volume_space=space.tolist(),
                    volume_relative_gap=relative_gap.tolist(),
                    volume_slack_limit=slack,
                    volume_positive_price=active.tolist(),
                    volume_all_nonnegative=gap_ok,
                    volume_priced_within_slack=priced_ok,
                    volume_valid=volume_ok,
                    saturation_fallback=bool(certified and not volume_ok),
                    certified=certified,
                    audit=report['audit'])

    def certify(self,p,value):
        if not value[3]['sign_error']<controls.AFFINITY:
            return False
        l=self.ledger
        x=value[0]
        if l.valid(x,p,controls.VOLUME if self.bounded else EPS):
            return True
        r=value[3]
        return self.saturated(p,x,r['snapshot']['payload']['dbr'],r['factor'],r['effective'])

    def saturated(self,p,x,native,factor,effective):
        """Check the same representable-volume boundary on a trial and on readback."""
        l=self.ledger
        gap,_,_=l.balance(x)
        # A nearly full site can exchange much less than its inherited
        # inventory. The spacing of x can then exceed EPS times the exchange.
        # Prove saturation directly for a single active facet. No positive
        # overshoot is allowed. The next representable amount of *each*
        # growing solid must exceed the same ledger at fixed dissolution.
        if not (p[0]>0 and p[1]==0 and (gap>=0).all() and np.isfinite(p).all()):
            return False
        physical=np.asarray(native['xPH'][1:])*(self.scale/factor)
        if not np.array_equal(x,physical):
            return False
        grow=np.flatnonzero((x>l.old)&l.mask[0])
        if not len(grow):
            # A retained solid can already fill the last representable
            # increment, even before this step. Exclude any exchange,
            # and rule out incipient growth of every absent competitor.
            if not np.array_equal(x,l.old):
                return False
            effective=np.asarray(effective)
            if not (effective[l.mask[0] & (x==0)] < -controls.AFFINITY_NEGATIVE_PROOF).all():
                return False
            grow=np.flatnonzero((x>0)&l.mask[0])
            if not len(grow):
                return False
        for j in grow:
            adjacent=x.copy()
            adjacent[j]=np.nextafter(x[j],np.inf)
            if l.balance(adjacent)[0][0]>=0:
                return False
        return True

    def seeded_pivots(self,p,value,ids,large,fine,reserve,cycles=None):
        """Retry at the same pressure multiplier, using this cell's priced DBR.

        Nonexact pivots supply direction only. A candidate must reopen under
        the full equality and activity checks before it can leave this method.
        """
        from .gem_finite import initial_guess
        from .activity_world import ActivityAudit
        l=self.ledger
        x,gap,space,r=value
        factor=r['factor']
        if self.binding['mode']!='SIA' or factor not in (1.,.7,.1,3.,10.):
            return None
        if not set(r['pivots']).issubset(l.phases[h] for h in ids):
            return None
        y=x.copy()
        y[large]+=(gap[0]-.4*EPS*space[0])/l.vm[large]
        prev=None
        with TemporaryDirectory() as tmp:
            binding,doc=self.shifted(p,ids,Path(tmp))
            warm=dict(binding,mode='SIA')
            native=bool(self.binding.get('initial_equilibrium') and not self.refine_ipm)
            with GemNode(warm,native_defaults=native) as node, GemNode(binding,native_defaults=native) as archive:
                require(node.identity==dict(archive.identity,mode='SIA'),'Changed pivot system')
                t=node.dump()
                check=Audit(warm,t,doc)
                original=check.trial(t,self.cell,{k:v*factor for k,v in self.fluid.items()},
                                     {k:v*factor for k,v in self.stock.items()},[])
                seen=set()
                for turn in range(1,13):
                    # The native constraints can repeat even when the physical
                    # guesses differ. Escape a rounding cycle by moving the
                    # other pivot one float and recomputing the fine cap.
                    key=tuple(y[ids]/self.scale*factor)
                    if large!=fine and key in seen and cycles is not None:
                        if large not in cycles:
                            cycles.append(large)
                    elif large!=fine and key in seen and not reserve:
                        y[large]=np.nextafter(y[large],np.inf)
                        delta,vol,_=l.balance(y)
                        y[fine]+=(delta[0]-.4*EPS*vol[0])/l.vm[fine]
                        key=tuple(y[ids]/self.scale*factor)
                    seen.add(key)
                    if not np.isfinite(y).all() or (y[ids]<=0).any():
                        return None
                    seed=deepcopy(r['snapshot']['payload']['dbr'])
                    trial=deepcopy(original)
                    for h in ids:
                        idx=self.ids[h]
                        z=float(y[h]/self.scale*factor)
                        trial['dul'][idx]=seed['xDC'][idx]=seed['xPH'][idx-check.n+1]=z
                    seed['bSP']=(np.array(seed['xDC'][check.n:])@check.A[check.n:]).tolist()
                    q=initial_guess(warm,trial,seed)
                    q['dll']=q['dll'].copy()
                    for h in ids:
                        idx=self.ids[h]
                        q['dll'][idx]=q['dul'][idx]
                    out,_=node.solve(q,same_domain_guess=True)
                    check.check(q,out,factor)
                    stocks=np.asarray(out['xDC'])[self.ids]*(self.scale/factor)
                    g,s,_=l.balance(stocks)
                    eff=np.array([(check.A[idx]@out['uIC']-check.g[idx])/np.log(10.)
                                  for idx in self.ids])
                    eff[ids]-=p[0]*l.vm[ids]/1.e-4
                    j=ids[np.argmax(np.abs(eff[ids]))]
                    if abs(eff[j])>=controls.AFFINITY_SEARCH and j!=large:
                        dx=np.copysign(y[j]*1.e-10,eff[j])
                        if prev and prev[0]==j and prev[2]!=eff[j]:
                            dx=-eff[j]*(y[j]-prev[1])/(eff[j]-prev[2])
                        if not np.isfinite(dx) or abs(dx)>1.e-5*y[j]:
                            return None
                        prev=(j,y[j],eff[j])
                        y[j]+=dx
                        delta,vol,_=l.balance(y)
                        y[large]+=(delta[0]-.4*EPS*vol[0])/l.vm[large]
                        continue
                    off=[h for h in ids if out['xDC'][self.ids[h]]!=q['dul'][self.ids[h]]]
                    exact=l.valid(stocks,p)
                    # Preserve the original search order. Keep at most one
                    # independently certified adjacent-float solution in case
                    # no pivot can meet the relative-volume test.
                    if not off and out['NodeStatusCH']==6 and (exact or (
                            not reserve and abs(eff[j])<controls.AFFINITY_SEARCH and
                            self.saturated(p,stocks,out,factor,eff))):
                        archive.load(out)
                        snap=archive.snapshot(self.cell,self.domain)
                        require(snap['payload']['dbr']==out,'Changed pivot DBR')
                        ActivityAudit(binding).check(dict(node=snap,method='nested'))
                        saved=dict(snapshot=snap,factor=factor,equal_pivots=True,pivot_sia=turn)
                        v=self.evaluate(p,caps={int(h):float(y[h]) for h in ids},saved=saved)
                        if self.certify(p,v):
                            if exact:
                                self.trace.append(dict(v[3],failed=[]))
                                return v
                            reserve.append(v)
                    for h in off:
                        y[h]=np.nextafter(y[h],np.inf)
                    y[fine]+=(g[0]-.4*EPS*s[0])/l.vm[fine]
        return None

    def moving_price(self,p,value,*,seeded):
        """Leave stationary phases free and refine a second, sensitive pivot.

        Fixing the sole host of a conserved component can leave its dual
        undetermined. Use a secant step on the largest affinity defect and
        compensate its volume on the largest growing phase. All caps are
        trial inputs only. Certify the unmodified native return.
        """
        l=self.ledger
        x=value[0]
        if not (p[0]>0 and p[1]==0 and not self.dissolve):
            return None
        moving=(x>0)&~np.isclose(x,l.old,rtol=EPS,atol=0.)
        ids=np.flatnonzero(moving)
        if (len(ids)<2 or not ((x>0)&~moving).any() or
                not ((x>=l.old)|l.release_pivot)[ids].all()):
            return None
        large=max(ids,key=lambda j:(x[j]-l.old[j])*l.vm[j])
        if x[large]<=l.old[large]:
            return None
        fine=min(ids,key=lambda j:np.spacing(x[j])*l.vm[j])
        if seeded:
            # A single ulp on the largest growing phase can exceed the
            # remaining volume tolerance. If refinement stalls, restart
            # from the same priced DBR. Try up to two growing phases,
            # then two dissolving phases with full volume credit.
            growing=sorted((j for j in ids if x[j]>l.old[j]),
                           key=lambda j:-(x[j]-l.old[j])*l.vm[j])
            releasing=sorted((j for j in ids if x[j]<l.old[j] and l.release_pivot[j]),
                             key=lambda j:-(l.old[j]-x[j])*l.vm[j])
            reserve=[]
            cycles=[]
            for pivot in growing[:2]+releasing[:2]:
                try:
                    answer=self.seeded_pivots(p,value,ids,pivot,fine,reserve,cycles)
                except (ValueError,RuntimeError):
                    continue
                if answer is not None:
                    return answer
            # Only restart pivots that repeated native bounds, and only if
            # the whole original search failed to certify a result.
            for pivot in cycles:
                if reserve:
                    break
                try:
                    answer=self.seeded_pivots(p,value,ids,pivot,fine,reserve)
                except (ValueError,RuntimeError):
                    continue
                if answer is not None:
                    return answer
            if reserve:
                self.trace.append(dict(reserve[0][3],failed=[]))
                return reserve[0]
            return None
        for factor in (1.,.7,.1,3.,10.):
            y=x.copy()
            prev=None
            seen=set()
            for turn in range(9):
                if turn==0 or prev is not None:
                    gap,space,_=l.balance(y)
                    y[large]+=(gap[0]-.4*EPS*space[0])/l.vm[large]
                if (y[ids]<=0).any() or not np.isfinite(y[ids]).all():
                    break
                key=tuple(y[ids])
                if key in seen:
                    break
                seen.add(key)
                caps={int(j):float(y[j]) for j in ids}
                try:
                    v=self.evaluate(p,caps=caps,normalization=factor,equalities=True)
                except (ValueError,RuntimeError):
                    break
                if self.certify(p,v):
                    return v
                eff=np.asarray(v[3]['effective'])
                j=ids[np.argmax(np.abs(eff[ids]))]
                if j==large:
                    break
                if abs(eff[j])<controls.AFFINITY_SEARCH:
                    prev=None
                    y[fine]+=(v[1][0]-.4*EPS*v[2][0])/l.vm[fine]
                else:
                    dx=np.copysign(y[j]*1.e-10,eff[j])
                    if prev and prev[0]==j and prev[2]!=eff[j]:
                        dx=-eff[j]*(y[j]-prev[1])/(eff[j]-prev[2])
                    if not np.isfinite(dx) or abs(dx)>1.e-5*y[j]:
                        break
                    prev=(j,y[j],eff[j])
                    y[j]+=dx
        return None

    def simultaneous_price(self,p,value):
        """Recover the common volume multiplier when all positive solids can pivot.

        Pinning several amounts to eliminate the last volume gap can move
        the aqueous dual away from the unconstrained price iteration. Fit the
        scalar multiplier to the original affinities, then solve the entire
        native system again and require the original per-phase certificate.
        """
        l=self.ledger
        x,gap,space,_=value
        ids=np.flatnonzero(x>0)
        # Only a decrease draws on the release ledger. For growth the
        # occupied volume uses vm directly, even on mixed material sites.
        eligible=(x>=l.old)|l.release_pivot
        if p[0]<=0 or p[1]!=0 or not len(ids) or self.dissolve or not eligible[ids].all():
            return None
        column=l.vm[ids]/1.e-4
        order=sorted(ids,key=lambda k:np.spacing(x[k])*l.vm[k])
        # Try the original multiplier refinement first. A change small
        # relative to the inherited solid may require moving the trial
        # bound by a representable amount as well as refitting the price.
        for scale in (None,1.,.7,.1,3.,10.,5.,7.,11.,13.,17.,19.):
            for j in order:
                caps={int(k):float(x[k]) for k in ids}
                caps[j]+=float((gap[0]-.25*EPS*space[0])/l.vm[j])
                price=p
                factor=scale
                for _ in range(3 if scale is None else 6):
                    if caps[j]<=0:
                        break
                    try:
                        trial=self.evaluate(price,caps=caps,normalization=factor,equalities=True)
                    except (ValueError,RuntimeError):
                        break
                    if self.certify(price,trial):
                        return trial
                    report=trial[3]
                    if not (report.get('equal_pivots') and np.array_equal(np.flatnonzero(trial[0]>0),ids)):
                        break
                    factor=report['factor']
                    mismatch=report['sign_error']>=controls.AFFINITY
                    if scale is None or mismatch:
                        affinity=np.asarray(report['affinity'])[ids]
                        fitted=float(column@affinity/(column@column))
                        if not np.isfinite(fitted) or fitted<=0 or (scale is None and fitted==price[0]):
                            break
                        price=np.array([fitted,0.])
                    if scale is not None and (trial[1][0]<0 or not mismatch):
                        side=0. if trial[1][0]<0 else np.inf
                        caps[j]=float(np.nextafter(caps[j],side))
        return None

    def volume_secant(self,p,value):
        """Close the measured volume gap with a bracketed secant/bisection pivot.

        Leave phases with incomplete dissolution credit entirely free. Their
        reaction can change the available space between two native solves.
        Every trial amount stays inside a sign-changing volume bracket; a failed
        secant step falls back to bisection, and no uncertified amount escapes.
        """
        l=self.ledger
        x,gap,space,_=value
        if p[0]<=0 or p[1]!=0 or self.dissolve or not (x>l.old).any():
            return None
        ids=np.flatnonzero((x>0)&((x>=l.old)|l.release_pivot))
        column=l.vm[ids]/1.e-4
        for j in sorted(ids,key=lambda k:np.spacing(x[k])*l.vm[k]):
            price=np.asarray(p,dtype=float).copy()
            caps={int(k):float(x[k]) for k in ids}

            def raw(cap,p_now,normalization=None):
                caps[j]=float(cap)
                try:
                    return self.evaluate(p_now,caps=caps,normalization=normalization,
                                         equalities=True)
                except (ValueError,RuntimeError):
                    return None

            def certify_attempt(val,cap,p_now):
                if val is None:
                    return None
                if self.certify(p_now,val):
                    return val
                report=val[3]
                if report['sign_error']<controls.AFFINITY:
                    return None
                affinity=np.asarray(report['affinity'],dtype=float)[ids]
                denom=float(column@column)
                fitted=float(column@affinity/denom) if denom>0. else 0.
                if not (np.isfinite(fitted) and fitted>0.):
                    return None
                p2=np.array([fitted,0.])
                v2=raw(cap,p2,report['factor'])
                if v2 is not None and self.certify(p2,v2):
                    return v2
                return None

            def slack(v):
                return float(v[1][0]-.25*EPS*v[2][0])

            current=float(x[j])
            val=raw(current,price)
            if val is None:
                continue
            answer=certify_attempt(val,current,price)
            if answer is not None:
                return answer
            fcur=slack(val)
            lo=hi=flo=fhi=None
            vlo=vhi=None
            if fcur>=0.:
                lo=current; flo=fcur; vlo=val
            else:
                hi=current; fhi=fcur; vhi=val
            xcur=current
            for _ in range(12):
                proposal=xcur+fcur/l.vm[j]
                if proposal==xcur or not np.isfinite(proposal):
                    proposal=np.nextafter(xcur,np.inf if fcur>0. else 0.)
                if not np.isfinite(proposal) or proposal<=0.:
                    break
                v=raw(proposal,price)
                if v is None:
                    break
                answer=certify_attempt(v,proposal,price)
                if answer is not None:
                    return answer
                fnew=slack(v)
                if fnew>=0.:
                    lo=proposal; flo=fnew; vlo=v
                else:
                    hi=proposal; fhi=fnew; vhi=v
                if fnew==0.:
                    break
                if (fnew>=0.)!=(fcur>=0.):
                    break
                xcur=proposal
                fcur=fnew
            if lo is None or hi is None or not (flo>=0. and fhi<=0.) or lo==hi:
                continue
            for iteration in range(12):
                width=hi-lo
                if width<=2e-13*max(1.,abs(lo),abs(hi)):
                    break
                if fhi==flo or iteration%3==2:
                    proposal=.5*(lo+hi)
                else:
                    proposal=lo+(hi-lo)*(flo/(flo-fhi))
                    if not np.isfinite(proposal) or not (lo<proposal<hi):
                        proposal=.5*(lo+hi)
                v=raw(proposal,price)
                if v is None:
                    mid=.5*(lo+hi)
                    if mid==proposal:
                        break
                    proposal=mid
                    v=raw(proposal,price)
                    if v is None:
                        break
                answer=certify_attempt(v,proposal,price)
                if answer is not None:
                    return answer
                fnew=slack(v)
                if fnew>=0.:
                    lo=proposal; flo=fnew; vlo=v
                else:
                    hi=proposal; fhi=fnew; vhi=v
                if fnew==0.:
                    break
        return None

    def adjacent_pivot(self,p,value):
        """Solve again at neighbouring DULs. Never round a returned inventory."""
        l=self.ledger
        x,gap,_,_=value
        if not (p[0]>0 and p[1]==0 and (x>l.old).any()):
            return None
        # For a fully credited dissolving phase, replacing one mole releases
        # exactly the same volume as one mole of growth consumes. Include it
        # in the pivot equation. Its unshifted affinity must independently
        # support the same price as every growing phase, including on restore.
        positive=np.flatnonzero((x>0)&l.mask[0]&((x>=l.old)|(l.credit[0]==l.old*l.vm)))
        for j in sorted(positive,key=lambda k:np.spacing(x[k])*l.vm[k]):
            for factor in (1.,.7,.1,3.,10.):
                bounds={int(k):float(x[k]) for k in positive}
                bound=float(x[j]+gap[0]/l.vm[j])
                tried=set()
                for _ in range(6):
                    if bound<=0 or bound in tried:
                        break
                    tried.add(bound)
                    bounds[int(j)]=bound
                    try:
                        trial=self.evaluate(p,caps=bounds,normalization=factor)
                    except (ValueError,RuntimeError):
                        break
                    if self.certify(p,trial):
                        return trial
                    target=0. if trial[1][0]<0 else np.inf
                    proposal=bound+trial[1][0]/l.vm[j]
                    bound=float(proposal if proposal!=bound else np.nextafter(bound,target))
        # Two different spacings can straddle the capacity when each DUL
        # is varied separately (an exchange at a previously filled site).
        # Move the coarser bound to nearby representable amounts, then solve
        # for the finer one. Only the native solution is ever certified.
        for a,b in combinations(positive,2):
            j,k=sorted((a,b),key=lambda i:np.spacing(x[i])*l.vm[i])
            for steps in (-1,1,-2,2,-3,3,-4,4):
                bounds={int(i):float(x[i]) for i in positive}
                bounds[int(k)]=float(x[k]+steps*np.spacing(x[k]))
                if bounds[int(k)]<=0:
                    continue
                target=x.copy()
                target[k]=bounds[int(k)]
                bound=float(x[j]+l.balance(target)[0][0]/l.vm[j])
                if bound<=0:
                    continue
                for factor in (1.,.7,.1,3.,10.):
                    bounds[int(j)]=bound
                    for _ in range(3):
                        try:
                            trial=self.evaluate(p,caps=bounds,normalization=factor)
                        except (ValueError,RuntimeError):
                            break
                        if self.certify(p,trial):
                            return trial
                        side=0. if trial[1][0]<0 else np.inf
                        bounds[int(j)]=float(np.nextafter(bounds[int(j)],side))
        return None

    def restore(self,record):
        payload=record['payload']
        require(payload['key']==self.key and fingerprint(payload)==record['sha256'],'Changed nested contact')
        result=payload['result']
        if 'hydration' in result:
            from .gem_hydration import restore
            return restore(self,payload)
        p=np.array(result['price'])
        caps={self.ledger.phases.index(k):v for k,v in result['pivots'].items()}
        checked=self.evaluate(p,caps=caps,saved=result)
        require(checked[3]==result and self.certify(p,checked),'Invalid constrained equilibrium')
        return checked[0]

    def phase_boundary(self,points):
        """Resolve simultaneous phase appearance and loss with a native equality.

        Use the two sides only for an initial estimate of volume per mole.
        Iterate on both the original affinity and the measured pore residual.
        """
        l=self.ledger
        lower=[a for a,(r,_,_) in points.items() if r<0.]
        upper=[a for a,(r,_,_) in points.items() if r>=0.]
        if not lower or not upper or max(lower)>=min(upper):
            return
        lo,hi=max(lower),min(upper)
        left,right=points[lo][2],points[hi][2]
        dx=right[0]-left[0]
        change=left[1][0]-right[1][0]
        switch=np.flatnonzero((left[0]>0)!=(right[0]>0))
        for j in switch:
            volume=change/dx[j]
            price=np.array([(lo+hi)/2,0.])
            amount=(left[0][j]+right[0][j])/2
            for turn in range(10):
                if not (price[0]>0 and amount>0 and np.isfinite(amount)):
                    break
                try:
                    value=self.evaluate(price,caps={int(j):float(amount)},equalities=True)
                except (ValueError,RuntimeError):
                    break
                if turn==0:
                    # Changes of the other phases across the interval can
                    # dominate the secant. Estimate the partial volume from
                    # the dual response with this amount held constant.
                    h=min(.25*(hi-lo),1.e-4)
                    if h>1.e-9:
                        try:
                            probe=self.evaluate(price+[h,0.],caps={int(j):float(amount)},equalities=True)
                            slope=(value[3]['effective'][j]-probe[3]['effective'][j])*1.e-4/h
                            if np.isfinite(slope) and slope*volume>0:
                                volume=slope
                        except (ValueError,RuntimeError):
                            pass
                ratio=value[1][0]/value[2][0]
                if self.certify(price,value) or (abs(ratio)<1.e-9 and
                                                  value[3]['sign_error']<controls.AFFINITY):
                    yield ratio,price,value
                # At a phase switch the equality solve has both carriers
                # present. Use that assemblage before roundoff in the dual
                # prevents the alternating scalar updates from converging.
                if abs(ratio)<1.e-4 and value[3]['sign_error']<1.e-5:
                    ti=np.array([self.rows[k]['atoms'].get('Ti',0.) for k in l.phases])
                    try:
                        answer=self.volume_prediction(price,value,ti)
                    except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):
                        answer=None
                    if answer is not None:
                        yield answer[1][0]/answer[2][0],np.asarray(answer[3]['price']),answer
                        return
                amount+=(value[1][0]-.4*EPS*value[2][0])/volume
                price=price+np.array([value[3]['effective'][j]*1.e-4/volume,0.])

    def _ti_pivot_seed(self,points,ti):
        """Use W14 only as a cost signal. All margins come from audited returns."""
        if len(points)<3 or not any('W14IPM:' in reason
                                    for trial in self.trace[-3:]
                                    for _,reason in trial.get('failed',())):
            return None
        recent=[points[k] for k in list(reversed(points))[:3]]
        active=recent[0][2][0]>0
        if (np.count_nonzero(active & (ti>0))<2
                or any(abs(y)>1.e-8 or p[0]<=0 or not np.array_equal(v[0]>0,active)
                       for y,p,v in recent)
                or not any(y<0 for y,_,_ in points.values())
                or not any(y>0 for y,_,_ in points.values())):
            return None
        _,p,v=min(recent,key=lambda row:abs(row[0]))
        return p,v

    def _ti_pivot(self,p,v,ti):
        """Leave one Ti carrier free and enforce the original volume certificate."""
        l=self.ledger
        x=v[0]
        host=int(np.argmax(ti*x))
        ids=np.flatnonzero((x>0)&(np.arange(len(x))!=host))
        movable=[j for j in ids if not ti[j] and x[j]!=l.old[j]]
        reserve=[]
        for j in sorted(movable,key=lambda j:-x[j]*l.vm[j]):
            try:
                answer=self.seeded_pivots(p,v,ids,j,j,reserve)
            except (ValueError,RuntimeError):
                continue
            if answer is not None:
                return answer
        if reserve:
            self.trace.append(dict(reserve[0][3],failed=[]))
            return reserve[0]
        return None

    def immobile_price(self):
        """Leave one Ti carrier free so the immobile balance determines its amount.

        Pinning all carriers makes the elemental dual indeterminate. Use the
        native solver for each price and each equality, with ordinary replay.
        """
        from scipy.optimize import brentq
        l=self.ledger
        ti=np.array([self.rows[k]['atoms'].get('Ti',0.) for k in l.phases])
        if (self.dissolve or not np.any(ti*l.old) or l.enabled[1]
                or not l.enabled[0] or self.binding['mode']!='SIA'):
            return None
        from .gem_redox import BASIS
        points={}
        early=False
        class CertifiedPivot(Exception):
            pass
        def margin(a):
            nonlocal early
            p=np.array([a,0.])
            v=self.evaluate(p)
            space=v[2][0]
            require(space>0,'Empty volume bracket')
            y=v[1][0]/space
            points[a]=(y,p,v)
            # At a switch, approaching the degenerate phase set with
            # unconstrained IPM solves is expensive and may never converge.
            # Try the two-sided equality search before narrowing further.
            for b,(z,_,w) in points.items():
                if (y*z<0 and abs(a-b)<.05 and
                        np.any((v[0]>0)&(w[0]==0)) and np.any((v[0]==0)&(w[0]>0))):
                    raise ValueError('Bracketed phase exchange')
            # Three close trials can precede many slow IPM solves at nearly
            # indistinguishable prices. Attempt the existing native pivot
            # once. On failure Brent keeps the same unmodified margins.
            if early and abs(y)<=1.e-8:
                seed=self._ti_pivot_seed(points,ti)
                if seed is not None:
                    early=False
                    price,value=seed
                    answer=value if self.certify(price,value) else self._ti_pivot(price,value,ti)
                    if answer is not None:
                        raise CertifiedPivot(answer)
            return y-.4*EPS
        for high in (.125,.5,2.,4.,9.,16.,32.,64.):
            try:
                if margin(high)>0:
                    break
            except (ValueError,RuntimeError):
                continue
        else:
            return None
        if (not self.bounded and self.stock.get('Ilmenite',0.)>0
                and controls.AFFINITY_SEARCH>controls.AFFINITY_NEGATIVE_PROOF):
            if (self.binding.get('initial_equilibrium') and
                    self.table.get('balance_basis')==BASIS and self.cache):
                answer=self._formation_guess()
                if answer is not None:
                    return answer
            answer=self._exchange_boundary(0)
            if answer is not None:
                return answer
        early=(not self.bounded and self.table.get('balance_basis')==BASIS
               and self.stock.get('Ilmenite',0.)>0)
        try:
            brentq(margin,0.,high,xtol=5.e-15,rtol=1.e-15,maxiter=48)
        except CertifiedPivot as done:
            return done.args[0]
        except (ValueError,RuntimeError):
            # A failed intermediate trace solve gives no sign. Retry only
            # between two measured margins, with a different interior point.
            if not self.stock.get('Ilmenite',0.):
                for _ in range(3):
                    low=max((a for a,(r,_,_) in points.items() if r<0),default=0.)
                    high=min((a for a,(r,_,_) in points.items() if r>=0),default=0.)
                    if low>=high:
                        break
                    try:
                        margin((low+high)/2)
                        brentq(margin,low,high,xtol=5.e-15,rtol=1.e-15,maxiter=48)
                        break
                    except (ValueError,RuntimeError):
                        continue
        from itertools import chain
        closest=sorted(points.values(),key=lambda r:abs(r[0]))[:4]
        for ratio,p,v in chain(closest,self.phase_boundary(points)):
            if abs(ratio)>1.e-8 or p[0]<=0:
                continue
            if self.certify(p,v):
                return v
            answer=self._ti_pivot(p,v,ti)
            if answer is not None:
                return answer
        # Only one non-Ti solid can absorb the last rounding correction
        # when all Ti occupies one carrier. Rebuild the equality at the
        # established extensive scales, keeping both its affinity and the
        # original physical pore ledger binding on cold readback.
        if closest:
            ratio,p,v=closest[0]
            active=v[0]>0
            if (abs(ratio)<1.e-8 and p[0]>0 and active.sum()==2
                    and np.count_nonzero(active & (ti>0))==1):
                j=int(np.flatnonzero(active & (ti==0))[0])
                cap=float(v[0][j]+(v[1][0]-.4*EPS*v[2][0])/l.vm[j])
                if cap>0:
                    for factor in (.7,.1,3.,10.):
                        try:
                            trial=self.evaluate(p,caps={j:cap},equalities=True,normalization=factor)
                        except (ValueError,RuntimeError):
                            continue
                        if self.certify(p,trial):
                            return trial
        for ratio,p,v in closest:
            if abs(ratio)>1.e-6 or p[0]<=0 or v[3]['pivots']:
                continue
            try:
                answer=self.volume_prediction(p,v,ti)
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):
                continue
            if answer is not None:
                return answer
        low=max((a for a,(r,_,_) in points.items() if r<0),default=0.)
        high=min((a for a,(r,_,_) in points.items() if r>=0),default=0.)
        if self.stock.get('Ilmenite',0.)>0:
            return self.exchange_seed(points,ti)
        if low<high and low in points and high in points:
            try:
                return self.trace_volume_seed(low,high,points,ti)
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):
                pass
        return None

    def exchange_seed(self,points,ti):
        """Resolve a narrow two-assemblage bracket before the scalar fallback.

        With a nearly exhausted phase, interpolating its amount and the
        volume multiplier independently can leave the coexisting assemblage.
        Estimate both derivatives at fixed amount. Only the normal native
        equality solve may supply the final state.
        """
        lo=max((a for a,(r,_,_) in points.items() if r<0.),default=0.)
        hi=min((a for a,(r,_,_) in points.items() if r>=0.),default=0.)
        if lo not in points or not 0.<hi-lo<.05:
            return None
        left,right=(points[t][2][0] for t in (lo,hi))
        growing=(left==0)&(right>0)
        if not growing.any():
            return None
        for j in np.flatnonzero((left>0)&(right==0)&(ti==0)):
            def probe(a,x):
                v=self.evaluate(np.array([a,0.]),caps={int(j):float(x)},equalities=True)
                return v,np.array([v[1][0],v[3]['effective'][j]])
            a=(lo+hi)/2
            x=.1*left[j]
            for turn in range(5):
                if not lo<a<hi or not 0.<x<=left[j]:
                    break
                try:
                    v,y=probe(a,x)
                    if not (v[0][growing]>0).any():
                        break
                    if abs(y[0])<1.e-4*v[2][0] and abs(y[1])<1.e-5:
                        answer=self.volume_prediction(np.array([a,0.]),v,ti)
                        if answer is not None:
                            return answer
                    if turn==4:
                        break
                    dp=min(.1*(hi-lo),1.e-4)
                    dm=.2*x
                    if dm==0:
                        break
                    jac=np.column_stack(((probe(a+dp,x)[1]-y)/dp,
                                         (probe(a,x+dm)[1]-y)/dm))
                    da,dx=np.linalg.solve(jac,-y)
                    a+=da
                    x=max(x*.001,x+dx)
                except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):
                    break
        return None

    def trace_volume_seed(self,low,high,points,ti):
        """Use an approximate trace-phase root only to initialize native equalities.

        No provisional DBR is cached or archived. The returned equilibrium must
        satisfy exactly the same original audit and independent cold replay.
        """
        l=self.ledger
        a,b=points[low][2][1][0],points[high][2][1][0]
        for _ in range(8):
            u=low-a*(high-low)/(b-a)
            if not low<u<high:
                break
            price=np.array([u,0.])
            with TemporaryDirectory() as tmp:
                binding,doc=self.shifted(price,[],Path(tmp))
                with GemNode(binding) as node:
                    check=Audit(binding,node.dump(),doc)
                    q=check.trial(node.dump(),self.cell,self.fluid,self.stock,self.dissolve)
                    dbr,_=node.solve(q)
                    try:
                        check.check(q,dbr,1.)
                    except ValueError as exc:
                        if not str(exc).startswith('Affinity '):
                            raise
                    x=np.asarray(dbr['xDC'])[self.ids]*self.scale
                    gap,space,_=l.balance(x)
                    r=dict(factor=1.,pivots={},snapshot=dict(payload=dict(dbr=dbr)))
            if abs(gap[0])<1.e-3*space[0]:
                answer=self.volume_prediction(price,(x,gap,space,r),ti)
                if answer is not None:
                    return answer
            if gap[0]<0:
                low,a=u,gap[0]
            else:
                high,b=u,gap[0]
        return None

    def volume_prediction(self,p,value,ti):
        """Build a pressure and mole guess with the IC and volume rows coupled.

        The prediction has no certificate. Only a fresh native solve of the
        original cell with verified pivots may provide the archived DBR.
        """
        from .gem_trace_retry import predictor
        l=self.ledger
        _,gap,_,r=value
        factor=r['factor']
        result=r['snapshot']['payload']['dbr']
        coeff=np.zeros(len(result['xDC']))
        coeff[self.ids]=l.vm/1.e-4
        with TemporaryDirectory() as tmp:
            binding,doc=self.shifted(p,[],Path(tmp))
            with GemNode(binding) as node:
                check=Audit(binding,node.dump(),doc)
                with np.errstate(over='raise',invalid='raise',divide='raise'):
                    x,dp=predictor(check,result,result,incremental=True,
                                   volume=(coeff,gap[0]*factor/self.scale/1.e-4))
        price=p+np.array([dp/log(10.),0.])
        if not np.isfinite(price).all() or price[0]<=0:
            return None
        y=x[self.ids]*(self.scale/factor)
        g,s,_=l.balance(y)
        guess=(y,g,s,r)
        for host in (np.flatnonzero(ti*y>0) if ti.any() else [-1]):
            ids=np.flatnonzero((y>0)&(np.arange(len(y))!=host))
            for j in ids:
                try:
                    answer=self.seeded_pivots(price,guess,ids,j,j,[])
                except (ValueError,RuntimeError):
                    continue
                if answer is not None:
                    return answer
        return None

    def polish(self,p,value):
        """Eliminate the last volume residual with an independent native pivot per active facet.

        Pivot DULs are simultaneous solutions of the physical ledger, never an
        equal-share rule. Their original affinities must yield the same prices
        as the other phases. A failed pivot changes no accepted amount.
        """
        if self.certify(p,value):
            return value
        # At disappearance of all but one solid, n/scale and its inverse
        # can straddle the exact retained inventory at all ordinary scales.
        # Set one native equality to 1 using a common extensive scaling.
        # Retain all competing phases and recheck on physical quantities.
        l=self.ledger
        ids=np.flatnonzero(l.old>0)
        if len(ids)==1 and p[0]>0 and p[1]==0 and not self.dissolve:
            j=int(ids[0])
            if l.free[0]<np.spacing(l.old[j])*l.vm[j]:
                unit=float(self.scale/l.old[j])
                if np.isfinite(unit) and unit>0 and self.scale/unit==l.old[j]:
                    try:
                        retained=self.evaluate(p,caps={j:float(l.old[j])},
                                               normalization=unit,equalities=True)
                        if self.certify(p,retained):
                            return retained
                    except (ValueError,RuntimeError):
                        pass
        # A zero-space facet may have a nonunique positive multiplier and
        # no growing pivot. Keep its price fixed and recheck the inequality.
        active=np.flatnonzero((p>0)&(value[2]>0))
        l=self.ledger
        if not len(active):
            return None
        grow=np.flatnonzero((value[0]>l.old)&l.mask[active].any(axis=0))
        order=sorted(grow,key=lambda j:-(value[0][j]-l.old[j])*l.vm[j])
        # With competing volume changes each independent cold solve can stall
        # at the same phase boundary. Try the priced, same-cell seed once
        # before enumerating these caps. Keep every cold fallback available.
        if len(grow):
            answer=self.moving_price(p,value,seeded=True)
            if answer is not None:
                return answer
        for piv in combinations(order,len(active)):
            cols=list(piv)
            M=l.mask[active][:,cols].astype(float)
            if np.linalg.matrix_rank(M)<len(active):
                continue
            current=value
            for _ in range(7):
                x,gap,space,_=current
                if (x[cols]<=l.old[cols]).any():
                    break
                # Aim just inside the available space. Both native and class
                # arithmetic are subsequently checked against the original bound.
                delta=np.linalg.solve(M,gap[active]-EPS*.25*space[active])
                limits=x[cols]+delta/l.vm[cols]
                if (limits<l.old[cols]).any():
                    break
                # Other positively priced growing phases retain their current
                # trial DUL while closing the pivot equations. They all solve
                # again with the original G0. Equal price per volume, not a
                # particular partition, is checked on every positive phase.
                caps={j:float(x[j]) for j in grow if x[j]>l.old[j]}
                caps.update(zip(cols,limits.tolist()))
                try:
                    current=self.evaluate(p,caps=caps)
                except ValueError:
                    break
                if self.certify(p,current):
                    return current
                if current[3]['sign_error']>=controls.AFFINITY:
                    break
        # A dissolving phase with full volume credit supplies a pivot too.
        # Count positive amounts inside simultaneous_price, not just growth.
        # A price iterate just below the inherited stock can also
        # bracket a stationary solution when no increment fits.
        retained=(l.old>0)&l.mask[0]
        stationary=retained.any() and (np.spacing(l.old[retained])*l.vm[retained]>l.free[0]).all()
        if len(grow) or stationary:
            answer=self.moving_price(p,value,seeded=False)
            if answer is not None:
                return answer
            answer=self.simultaneous_price(p,value)
            if answer is not None:
                return answer
        answer=self.adjacent_pivot(p,value)
        return self.volume_secant(p,value) if answer is None else answer

    def _formation_guess(self):
        """Seed a single-volume equilibrium from two audited states of this contact.

        Across a phase exchange the appearing mineral can be inherited and
        still below its original amount. Instead track the newly formed phase
        losing the most volume. Interpolation supplies only the initial guess.
        """
        l=self.ledger
        points={p[0]:v for (p,caps,norm,fixed),v in self.cache.items()
                if not p[1] and not caps and norm is None and not fixed
                and v[3]['sign_error']<controls.AFFINITY_SEARCH}
        lo=max((p for p,v in points.items() if v[1][0]<0),default=None)
        hi=min((p for p,v in points.items() if v[1][0]>=0),default=None)
        if lo is None or hi is None or not lo<hi:
            return None
        left,right=points[lo],points[hi]
        # The body ledger can be enabled but slack on both sides. Only
        # propose a single-price equality here. certify still checks both.
        if l.enabled[1] and min(left[1][1],right[1][1])<0:
            return None
        for _ in range(4):
            mid=(lo+hi)/2
            try:
                trial=self.evaluate([mid,0.])
            except (ValueError,RuntimeError):
                break
            if trial[3]['sign_error']>=controls.AFFINITY_SEARCH:
                break
            if trial[1][0]<0:
                lo,left=mid,trial
            else:
                hi,right=mid,trial
        change=(left[0]-right[0])*l.vm
        candidates=np.flatnonzero(l.mask[0] & (l.old==0) & (change>0))
        if not candidates.size:
            return None
        j=int(candidates[np.argmax(change[candidates])])
        w=-left[1][0]/(right[1][0]-left[1][0])
        scale=float((1-w)*left[0][j]+w*right[0][j])
        answer=self._solve_exchange(0,lo,hi,left,j,scale)
        if answer is not None:
            return answer
        # At a phase switch the remaining volume can oscillate across zero.
        # Reuse the closest audited equality for the existing same-cell SIA
        # correction, keeping a Ti carrier free and rechecking every dual.
        near=[v for (p,caps,_,fixed),v in self.cache.items()
              if fixed and not p[1] and lo<=p[0]<=hi and len(caps)==1 and caps[0][0]==j
              and v[3]['sign_error']<controls.AFFINITY_SEARCH and v[2][0]>0
              and abs(v[1][0])<1.e-8*v[2][0]]
        if near:
            best=min(near,key=lambda v:abs(v[1][0])/v[2][0])
            ti=np.array([self.rows[k]['atoms'].get('Ti',0.) for k in l.phases])
            return self._ti_pivot(np.array(best[3]['price']),best,ti)
        return None

    def _exchange_boundary(self,axis):
        """At an exchange, solve one active price and the appearing amount together.

        The native equality keeps the usually absent solid in the assemblage.
        Its original reduced affinity and both volume ledgers still have to pass.
        Only measured, unpinned margins from the current contact define the bracket.
        """
        l=self.ledger
        # The low-price assemblage may overfill *both* ledgers. Dropping
        # it before bracketing can hide an exchange: by the time the other
        # facet fits, the incoming phase may already be present.
        # Only the final equality solve can establish feasibility.
        points={price[axis]:v for (price,caps,norm,fixed),v in self.cache.items()
                if not price[1-axis] and not caps and norm is None and not fixed
                and (v[1][1-axis]>=0 or v[1][axis]<0)
                and v[3]['sign_error']<controls.AFFINITY_SEARCH}
        lo=max((b for b,v in points.items() if v[1][axis]<0),default=None)
        hi=min((b for b,v in points.items() if v[1][axis]>=0),default=None)
        if lo is None or hi is None or not lo<hi:
            return None
        left,right=points[lo],points[hi]
        appear=(left[0]==0)&(right[0]>l.old)&l.mask[axis]
        if appear.sum()!=1 or not ((left[0]>0)&(right[0]==0)).any():
            return None
        if axis==0:
            # With only total volume binding, the two assemblages may
            # exchange well away from the midpoint of the first bracket.
            for _ in range(7):
                mid=(lo+hi)/2
                try:
                    trial=self.evaluate([mid,0.])
                except (ValueError,RuntimeError):
                    return None
                if ((trial[1][0]>=0 and trial[1][1]<0)
                        or trial[3]['sign_error']>=controls.AFFINITY_SEARCH):
                    return None
                if trial[1][0]<0:
                    lo,left=mid,trial
                else:
                    hi,right=mid,trial
            appear=(left[0]==0)&(right[0]>l.old)&l.mask[axis]
            if appear.sum()!=1 or not ((left[0]>0)&(right[0]==0)).any():
                return None
        j=int(np.flatnonzero(appear)[0])
        fraction=-left[1][axis]/(right[1][axis]-left[1][axis])
        # The phase can persist from the preceding accepted interval.
        # Keep this equality on its growth branch, including the initial guess.
        scale=float(max(right[0][j]*fraction,l.old[j]*(1.+1.e-5)))
        return self._solve_exchange(axis,lo,hi,left,j,scale)

    def _solve_exchange(self,axis,lo,hi,left,j,scale):
        """Solve for amount and price and certify against the original ledgers."""
        from scipy.optimize import root
        if not scale>0 or not left[2][axis]>0:
            return None
        answer=None
        close=[]
        class Certified(Exception):
            pass
        def residual(z):
            nonlocal answer
            price,amount=float(z[0]),float(z[1]*scale)
            require(lo<=price<=hi and price>0 and amount>0,'Outside second volume bracket')
            p=np.array([0.,price] if axis else [price,0.])
            v=self.evaluate(p,caps={j:amount},equalities=True)
            if self.certify(p,v):
                answer=v
                raise Certified
            if v[3]['sign_error']<controls.AFFINITY_SEARCH and v[2][axis]>0:
                close.append((abs(v[1][axis]/v[2][axis]),price,amount,v[1][axis],v[2][axis]))
            return [v[3]['effective'][j],v[1][axis]/left[2][axis]]
        try:
            root(residual,[(lo+hi)/2,1.],method='hybr',
                 options=dict(xtol=1.e-14,eps=1.e-8,maxfev=24))
        except Certified:
            return answer
        except (ValueError,RuntimeError,FloatingPointError):
            pass
        # A sub-ulp change in the other solids can change the sign of the
        # remaining pore margin. Retry the closest equality at the existing
        # extensive factors. Each trial has its own full native return.
        if close:
            ratio,price,amount,gap,space=min(close)
            if ratio<1.e-10:
                p=np.array([0.,price] if axis else [price,0.])
                for factor in (.7,.1,3.,10.,5.,7.,11.,13.,17.,19.):
                    try:
                        v=self.evaluate(p,caps={j:amount},equalities=True,normalization=factor)
                    except (ValueError,RuntimeError):
                        continue
                    if self.certify(p,v):
                        return v
                # The disappearing carrier also changes the available volume.
                # Measure the signed response with a native solve at fixed price,
                # then target the midpoint of the original admissible interval.
                try:
                    h=amount*1.e-5
                    probe=self.evaluate(p,caps={j:amount+h},equalities=True)
                    slope=(probe[1][axis]-gap)/h
                    if not np.isfinite(slope) or slope==0.:
                        return None
                    for _ in range(12):
                        step=(.5*EPS*space-gap)/slope
                        if not abs(step)<h:
                            break
                        updated=amount+step
                        if updated==amount:
                            updated=float(np.nextafter(amount,np.inf if step>0 else 0.))
                        amount=float(updated)
                        v=self.evaluate(p,caps={j:amount},equalities=True)
                        if self.certify(p,v):
                            return v
                        gap,space=v[1][axis],v[2][axis]
                except (ValueError,RuntimeError,FloatingPointError):
                    return None
        return None

    def solve(self,unconstrained=None):
        # Retry the original bracket if coarse localization misses a phase
        # switch. Both trials use the same parent and final chemical audits.
        _WARM_STATS['solves']+=1
        self._singular_prices.clear()
        self._coarse_retry=False
        self._phase_switch=False
        self._warm_used=False
        warm=None if self.refine_ipm else self._warm_lookup()
        if warm is not None:
            answer=self._warm_active_search(warm,unconstrained)
            if answer is not None:
                record=self.pack(answer)
                self._remember_warm(record)
                return record
        if self.bounded:
            try:
                record=self._search(unconstrained,True)
                self._remember_warm(record)
                return record
            except (ValueError,RuntimeError):
                self._coarse_retry=True
                self.cache.clear()
                self.trace.clear()
        try:
            record=self._search(unconstrained,False)
        except (ValueError,RuntimeError) as exc:
            if not self.dissolve and self.ledger.enabled[1]:
                answer=self._exchange_boundary(1)
                if answer is not None:
                    record=self.pack(answer)
                    self._remember_warm(record)
                    return record
            if (isinstance(exc,UnresolvedVolume) and not self.refine_ipm
                    and not self.bounded and not self.dissolve and self.stock.get('Ilmenite',0.)>0):
                system=self.binding['system']
                initial=ipm_controls(system,True)
                if initial['DK']>system['DK']:
                    # Retry only this constrained contact. Reopen the same
                    # unpriced state, discarding all priced trials and seeds.
                    job=(self.cell,self.domain,self.scale,self.fluid,self.stock)
                    retry=Contact(self.binding,self.table,self.dissolve,job,
                                  self.ledger.budget)
                    retry.refine_ipm=True
                    retry.trace.append(dict(ipm_refinement=initial,failed_trials=len(self.trace)))
                    return retry.solve(unconstrained)
            if self.bounded or self.stock.get('Ilmenite',0.)>0:
                raise
            # The two stable assemblages can bracket the pore capacity
            # without any successful single-assemblage solve at the root.
            # Keep only unpinned native trials of this very contact.
            if (not self.dissolve and self.binding['mode']=='SIA'
                    and self.ledger.enabled.tolist()==[True,False]):
                points={a:(v[1][0]/v[2][0],np.array([a,b]),v)
                        for ((a,b),caps,norm,fixed),v in self.cache.items()
                        if not (b or caps or norm is not None or fixed) and v[2][0]>0}
                for _,price,value in self.phase_boundary(points):
                    if self.certify(price,value):
                        record=self.pack(value)
                        self._remember_warm(record)
                        return record
            if not self.stock.get('Rutile',0.):
                raise
            answer=self.immobile_price()
            if answer is None:
                raise
            record=self.pack(answer)
        self._remember_warm(record)
        return record

    def _joint_prices(self,seed,value,price_scale,volume_scale):
        """Damped complementarity search from a measured two-facet trial.

        In scaled variables min(price, gap) vanishes on either a slack,
        unpriced facet or a tight, priced one. This is a search merit only.
        The native certificate still decides whether any point can be used.
        """
        def residual(p,v):
            return np.minimum(p/price_scale,v[1]/volume_scale)

        def probe(p):
            if not np.isfinite(p).all() or (p<0).any():
                return None
            try:
                return self.evaluate(p)
            except (ValueError,RuntimeError,FloatingPointError):
                # A failed native solve has neither a residual nor a sign.
                return None

        def candidates(p,f,step,radius):
            for direction in (step,-f):
                size=np.max(np.abs(direction))
                if not 0<size<np.inf:
                    continue
                delta=direction*min(1.,radius/size)*price_scale
                for _ in range(6):
                    q=np.maximum(0.,p+delta)
                    if np.array_equal(q,p):
                        break
                    yield q
                    delta*=.5

        p=seed.copy()
        f=residual(p,value)
        radius=.5
        for _ in range(16):
            if self.certify(p,value):
                return value
            norm=np.linalg.norm(f)
            if not np.isfinite(norm) or norm==0:
                break
            jac=np.zeros((2,2))
            for j in range(2):
                for h in (1.e-6,-1.e-6):
                    q=p.copy()
                    q[j]+=h*price_scale[j]
                    trial=probe(q)
                    if trial is not None:
                        jac[:,j]=(residual(q,trial)-f)/h
                        break
            # Truncate nearly singular directions and limit every trial
            # relative to the last successful point, including after a switch.
            try:
                step=np.linalg.lstsq(jac,-f,rcond=1.e-10)[0]
            except np.linalg.LinAlgError:
                break
            for q in candidates(p,f,step,radius):
                trial=probe(q)
                if trial is None:
                    continue
                if self.certify(q,trial):
                    return trial
                next_f=residual(q,trial)
                if np.linalg.norm(next_f)<norm:
                    p,value,f=q,trial,next_f
                    radius=min(1.,2*radius)
                    break
            else:
                break
        if not np.array_equal(p,seed):
            return self.polish(p,value)
        return None

    def _search(self,unconstrained,coarse):
        from scipy.optimize import brentq
        l=self.ledger
        zero=np.zeros(2)
        if unconstrained is None:
            free=self.evaluate(zero)
        else:
            # The native batch has already solved this exact unpriced contact,
            # possibly after a face-based SIA retry. A fresh AIA call can lose
            # that valid result. Reopen and audit the unbounded DBR, then cache
            # only this point of this contact's multiplier search.
            expected=fingerprint([self.cell,self.domain,self.scale,self.fluid,
                                  self.stock,sorted(self.dissolve)])
            require(unconstrained['key']==expected,'Wrong unpriced contact')
            saved=dict(snapshot=unconstrained['node'],factor=unconstrained['factor'])
            free=self.evaluate(zero,saved=saved)
            self.cache[(tuple(zero),(),None,False)]=free
            self.trace.append(dict(price=zero.tolist(),method=unconstrained['method'],
                                   factor=saved['factor'],node_sha256=fingerprint(saved['snapshot']),
                                   free=free[1].tolist(),sign_error=free[3]['sign_error']))
        if self.certify(zero,free):
            return self.pack(free)
        require((free[1]<0).any(),'Unconstrained trial failed the original affinity check')
        # A single pure solid cannot simultaneously consume and release
        # space. The limiting volume is exactly a native upper bound, even
        # on the next contact after filling. Recover its price from the
        # unshifted native dual and verify it on the same DBR.
        if len(l.phases)==1 and l.mask[0,0]:
            axis=min(np.flatnonzero(l.enabled),key=lambda j:l.free[j])
            cap=float(l.old[0]+l.free[axis]/l.vm[0])
            limits={0:cap}
            trial=self.evaluate(zero,caps=limits)
            p=zero.copy()
            p[axis]=max(0.,trial[3]['affinity'][0])*1.e-4/l.vm[0]
            checked=self.evaluate(p,caps=limits,saved=trial[3])
            require(self.certify(p,checked),'Single phase capacity certificate failed')
            return self.pack(checked)
        if self.stock.get('Ilmenite',0.)>0 and not self.bounded:
            answer=self.immobile_price()
            if answer is not None:
                return self.pack(answer)
        scaled=np.maximum(l.free+l.credit.sum(axis=1),np.abs(free[1]))
        scaled=np.where(scaled>0,scaled,1.)
        def axis_price(axis,base,*,initial=False):
            p=base.copy()
            def margin(a):
                p[axis]=a
                return self.evaluate(p)[1][axis]/scaled[axis]
            if margin(0.)>=0:
                return p,None
            upper=.125
            for _ in range(24):
                if margin(upper)>=0:
                    break
                upper*=2
            else:
                raise ValueError('No admissible volume bracket')
            # A phase exchange can jump across the volume root. Resolve
            # the amount on the first measured bracket before narrowing
            # it into a region where unpinned native trials can fail.
            if initial and l.enabled[1] and not self.dissolve:
                if (axis==0 and not self.bounded and self.stock.get('Ilmenite',0.)>0
                        and self.binding.get('initial_equilibrium') and self.binding['mode']=='SIA'):
                    answer=self._formation_guess()
                    if answer is not None:
                        return np.asarray(answer[3]['price']),answer
                answer=self._exchange_boundary(axis)
                if answer is not None:
                    return np.asarray(answer[3]['price']),answer
            p[axis]=brentq(margin,0.,upper,xtol=controls.ROOT if coarse else 2.e-13,
                           rtol=controls.LINEAR if coarse else 1.e-14,maxiter=65)
            return p,None
        single=[]
        failure=None
        # Relieving a body-only deficit can also make the total feasible.
        # Start on the larger physical deficit before pricing both facets.
        for axis in sorted(np.flatnonzero(l.enabled),key=lambda i:free[1][i]):
            try:
                p,answer=axis_price(axis,zero,initial=True)
            except (ValueError,RuntimeError) as exc:
                # A failed line search does not rule out the other facet.
                # Retain the real error if no independently certified solve succeeds.
                if not l.enabled.all():
                    raise
                failure=exc
                continue
            if answer is not None:
                return self.pack(answer)
            single.append(p)
            if p[axis]==0:
                continue
            value=self.evaluate(p)
            if value[1][1-axis]>=0:
                if (not self.bounded and not self.dissolve and axis==0 and not l.enabled[1]
                        and self.binding['mode']=='SIA' and not self.certify(p,value)
                        and not any(self.rows[k]['atoms'].get('Ti',0.) for k in l.phases)):
                    # With no immobile Ti, all positive solids can be pivots.
                    try:
                        guess=self.volume_prediction(p,value,np.zeros(len(l.phases)))
                    except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError):
                        guess=None
                    if guess is not None:
                        return self.pack(guess)
                answer=self.polish(p,value)
                if answer is not None:
                    return self.pack(answer)
        if single and l.enabled.all():
            # Price coupling is essential when exclusive growth displaces
            # flexible growth. Solve both equations on identical parent data.
            initial=np.sum(single,axis=0)
            seed=initial.copy()
            previous=None
            for _ in range(3):
                try:
                    for j in (1,0):
                        seed,_=axis_price(j,seed)
                    value=self.evaluate(seed)
                except (ValueError,RuntimeError) as exc:
                    # Start from an actual single-axis result if the combined
                    # seed cannot be evaluated. Never assign a sign to failure.
                    failure=exc
                    seed=min(single,key=lambda p:np.linalg.norm(self.evaluate(p)[1]/scaled))
                    value=self.evaluate(seed)
                if np.array_equal(seed,previous):
                    break
                previous=seed.copy()
                answer=self.polish(seed,value)
                if answer is None:
                    scale=np.maximum(initial,seed)
                    answer=self._joint_prices(seed,value,np.where(scale>0,scale,.125),scaled)
                if answer is not None:
                    return self.pack(answer)
        if failure is not None:
            raise failure
        raise UnresolvedVolume('Unresolved shared volume. Reject this trial and retain the parent.')
