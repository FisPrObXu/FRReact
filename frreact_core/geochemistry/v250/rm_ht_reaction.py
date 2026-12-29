"""Finite, wetted CT mass-action reactions. Positive extents mean precipitation."""
import json
from hashlib import sha256

import numpy as np

from .gem_system import require
from . import gem_amr, rm_precipitation
from .rm_ht_cell import Cell
from .rm_ht_database import names, project, render
from .gem_contact_limits import balance, EPS

BURST_RULE='rm-contact-recovery/1'
WATER_RULE='rm-feed-speciation/1'
WARM_RULE='rm-parcel-active-set/1'


def _release_tag(record,jobs,seconds,lo,hi,bits):
    """Scope a proposed first pivot to this dose, ownership and phase support.

    The water receipt already binds the exact point, axes and liquid. Mask
    only the disposition of the previous upper bounds. Amounts never come
    from the receipt, even on an exact repeat.
    """
    owners=tuple((j['index'],j['dose'],j.get('site_rule'),tuple(j['allowed'])) for j in jobs)
    tag=sha256(repr((WARM_RULE,owners,seconds)).encode())
    tag.update(record[0][0])
    tag.update(record[2])
    for j in jobs:
        tag.update(j['mask'].tobytes())
        tag.update(j['grow'].tobytes())
    tag.update((lo>0.).tobytes())
    tag.update((hi>0.).tobytes())
    tag.update(((lo>0.)&(lo<1.e-12)&(hi==0.)).tobytes())
    tag.update(bits)
    return tag.digest()


def _release_hint(record,jobs,seconds,lo,hi,slow):
    if len(record)!=4 or not isinstance(record[3],bytes):
        return None
    note=record[3]
    if len(note)!=len(lo)+32:
        return None
    bits=note[:-32]
    if note[-32:]!=_release_tag(record,jobs,seconds,lo,hi,bits):
        return None
    released=np.frombuffer(bits,dtype=np.bool_)
    if released.any() and not (released & ~((hi>0.)&slow)).any():
        return released
    return None


def _strict_release(lo,hi,slow,active,lower,x,si):
    """Only extrapolate a pure release, away from the SI acceptance band."""
    upper=(hi>0.) & slow
    released=upper & ~active
    pinned=(lo>0.) & (lo<1.e-12) & (hi==0.)
    if (released.any() and not (active & ~upper).any() and np.array_equal(pinned,lower)
            and np.isfinite(si[upper|lower]).all() and (si[active]>.01).all()
            and (si[lower]<-.01).all() and (si[released]<-.02).all()
            and (x[released]==-lo[released]).all()):
        return released.tobytes()
    return None


def capacity_progress(previous,jobs,changes):
    """Extend a contracting site iteration, never the physical capacity.

    The released volume changes when the mineral assemblage is re-solved.
    Compare the worst relative overfill over all owners, including films.
    A non-contracting block returns to the normal outer cutback path.
    """
    worst=0.
    for job,change in zip(jobs,changes,strict=True):
        gap,space=balance(job,change)
        bad=gap < -EPS*space
        if bad.any():
            worst=max(worst,float(np.max(-gap[bad]/(space[bad]-gap[bad]))))
    require(0.<worst<previous,'Shared pore event did not settle')
    return worst


def phase_guess(state):
    hint={k:state.hint[v] for k,v in names.items() if k not in ('H','O','Fe','S')
          and state.hint[v]!=-99.99}
    for k,v in [('Fe(2)','Fe+2'),('Fe(3)','Fe+3'),('S(6)','SO4-2'),('S(-2)','HS-')]:
        if state.hint[v]!=-99.99:
            hint[k]=state.hint[v]
    return state.ph,state.pe,hint


def replacement_sites(job,release,ilmenite):
    """Reproduce the archived rm-parcel-contact/1 diagnostic only."""
    amount=release[ilmenite]
    if job.get('coupled_replacement') and amount>0.:
        stock=job['stock'][ilmenite]
        require(amount<=stock,'Ilmenite release exceeds local stock')
        space=job['available']+job['release'][:,ilmenite]*(amount/stock)
        return dict(job,available=space)
    return job


def owner_extent(job,change):
    """Convert a per-kg change back to the original moles of this wet domain."""
    parent,stock,dose=job['parent_solid'],job['stock'],job['dose']
    require((change>=-stock).all(),'Dissolution exceeds domain inventory')
    extent=change*dose
    exhausted=(change<0.) & (change==-stock)
    extent[exhausted]=-parent[exhausted]
    # A nearly empty stock may also lose the last bit on conversion back
    # from mol/kg. Recover from the *remaining* mass, without a molar floor.
    near=(change<0.) & ~exhausted & (extent<=-parent)
    if near.any():
        require(np.array_equal(stock[near],parent[near]/dose),'Changed parent inventory')
        extent[near]=(stock[near]+change[near])*dose-parent[near]
    require((extent>=-parent).all(),'Dissolution exceeds parent inventory')
    return extent


class Reactor:
    mobile_ti=True
    illite=None

    def __init__(self,config):
        self.config=config
        self.phases=config['phases']
        self.keys=config['keys']
        self.table=config['table']
        self.temperature=self.table['T_K']
        self.data=self.table['rm_ht']
        self.cell=None
        # One Reactor belongs to one calibrated point. The solid assemblage,
        # master basis and equilibrium equations are independent of the
        # transient log K adjustment. Never retain a liquid or solver state.
        self._point=self._point_input()
        self._projection=project(self.table,self.phases)
        self._database=render(self.table,self.data['gamma'],self._projection,self.data['correction'])
        self._water_point=sha256(self._point.encode()).digest()
        self.calls=0
        self.cold_cells=0
        self.corrections=0
        self.trace_trials=0
        self.trace_resolved=0
        self.warm_trials=0
        self.warm_accepted=0
        self.reset()
        self.stoich=self.cell.stoich
        self.r=self.phases.index('Rutile')
        self.i=self.phases.index('Ilmenite')
        self.ti=self.keys.index('Ti')
        self.slow=np.array([k not in (*gem_amr.FAST,'Rutile','Quartz') for k in self.phases])
        if len(self.phases)==24:
            self.illite=self.phases.index(rm_precipitation.ILLITE)
            self.slow[self.illite]=False
        self.local=None
        if 'precipitation' in config:
            self.local=rm_precipitation.indices(self.phases,config['precipitation'])
            self.slow[self.local]=False
            modes=config['precipitation']['modes']
            self.equilibrium=np.array([modes[k] in ('wet-equilibrium','fast-equilibrium')
                                       for k in self.phases])

    def _point_input(self):
        # Preserve dictionary order too: solid formula text follows atom order.
        return json.dumps((self.table,self.phases,self.keys),allow_nan=False)

    def _database_for(self,extra):
        require(self.data is self.table['rm_ht'] and self._point_input()==self._point,
                'Changed HT point requires a new reactor')
        db=self._database
        if extra is not None:
            shifts=self.data['correction']
            shifts={r['key']:shifts[r['key']]+float(x)
                    for r,x in zip(self._projection[2],extra,strict=True)}
            db=render(self.table,self.data['gamma'],self._projection,shifts)
        return db

    def _new_cell(self,db):
        cell=Cell(self.table,self.phases,self.keys,db,compact=True,projection=self._projection)
        self.cold_cells+=1
        return cell

    def reset(self,extra=None):
        self.cell=self._new_cell(self._database_for(extra))
        self._adjusted=None

    def _correction(self,extra):
        """Keep the base database isolated from the transient log K values.

        Refresh *all* reactions on all three native instances. The master
        list, basis, temperature and labels are fixed for this reactor.
        Never retain the previous solution, stocks or a failed workspace.
        """
        db=self._database_for(extra)
        cell,self._adjusted=self._adjusted,None
        if cell is not None:
            text='DELETE\n -all\nEND\n'+db[db.index('SOLUTION_SPECIES\n'):]
            try:
                cell.check(cell.node.RunString(True,True,True,text))
                require(tuple(cell.node.GetSpeciesNames())==self._species,
                        'Changed RM species order after log K update')
                cell.db=db
                return cell
            except (ValueError,RuntimeError):
                pass  # Rebuild from the same complete database below.
        cell=self._new_cell(db)
        self._species=tuple(cell.node.GetSpeciesNames())
        return cell

    def _evaluate(self,z,solid,guess):
        self.calls+=1
        d=self.cell.run(z,solid,guess)
        state=self.cell.audit(d,z,solid)
        self.calls+=int(getattr(state,'polished',False))
        # A tiny mass correction can move a depleted element by orders of
        # magnitude in activity. Re-solve the original finite assemblage.
        if (self.local is not None and solid and getattr(state,'polished',False)
                and np.any((state.delta>0.) & (abs(state.si)>=.01))):
            self.calls+=1
            d=self.cell.run(z,solid,phase_guess(state))
            state=self.cell.audit(d,z,solid)
            self.calls+=int(getattr(state,'polished',False))
        return d,state

    def solve(self,z,solid=None,guess=(5.,-1.),*,receipt=None):
        if receipt is not None:
            require(solid is None and guess==(5.,-1.),'Expected an unreacted water')
        d,state=self._evaluate(z,solid,guess)
        if not state.residual<1.e-4:
            self.corrections+=1
            # The first worker passed its chemical inventory audit. Keep it
            # isolated. Cell.run deletes all stocks before each explicit input.
            base,pooled=self.cell,self._adjusted
            self.cell=self._correction(state.shift)
            try:
                try:
                    d,state=self._evaluate(z,solid,guess)
                    require(state.residual<1.e-4,'Effective log K / mass action mismatch')
                except (ValueError,RuntimeError,ArithmeticError):
                    # A worker can accept the database update but fail on
                    # the next RunCells. Retry once from a pristine instance
                    # of that *same* database before the regular cutback.
                    if self.cell is not pooled:
                        raise
                    self.cell=self._new_cell(self.cell.db)
                    d,state=self._evaluate(z,solid,guess)
                    require(state.residual<1.e-4,'Effective log K / mass action mismatch')
                self._adjusted=self.cell
            finally:
                self.cell=base
        if receipt is not None:
            receipt['raw']=d.tobytes()
        return state

    def feed_water(self,z,slot):
        """Replay only the checked native output for an identical, solid-free input.

        The coordinator owns the slot for one group in a single delivery.
        Workers can change between parcels. Reconstruct fresh arrays and
        recheck the original water, charge, SI and mass action on every hit.
        An optional fourth field only suggests an initial mineral active set.
        """
        require(self.cell.db==self._database,'CT water needs the original database')
        key=(self._water_point,z.dtype.str,z.shape,z.tobytes())
        saved=slot.get('record')
        if saved is not None and saved[0]==key:
            _,raw,digest=saved[:3]
            require(sha256(raw).digest()==digest and len(raw)==8*len(self.cell.cols),
                    'Changed CT water receipt')
            d=np.frombuffer(raw,dtype=np.float64)
            require(np.isfinite(d).all(),'Invalid CT water receipt')
            state=self.cell.audit(d,z)
            require(state.residual<1.e-4,'Invalid CT water equilibrium')
            return state
        receipt={}
        state=self.solve(z,receipt=receipt)
        raw=receipt['raw']
        slot.update(record=(key,raw,sha256(raw).digest()),new=True)
        return state

    def seeded(self,bulk,minerals,guess,window=8.):
        """Condition the free phase inventory in kg-water units.

        EQUI returns a final stock, not the extent. A nearly dry domain
        can have 1e14 mol/kg available while transferring only 1e-3. Leave
        the excess with its owner so subtraction retains the small change.
        If a temporary limit binds, expand only that stock and solve again
        from the original bulk. The outer inequalities always use full lo.
        """
        # At 8 mol/kg even an O-rich mineral contributes much less than
        # the 1e-12 absolute balance threshold per floating-point ulp.
        if not any(value>window for value,_ in minerals.values()):
            return self._seeded(bulk,minerals,guess)
        trial={k:(min(v,window),lock) for k,(v,lock) in minerals.items()}
        pending={i:k for i,k in enumerate(self.cell.labels_phase)
                 if k in minerals and minerals[k][0]>window}
        while True:
            state=self._seeded(bulk,trial,guess)
            expand=[(i,k) for i,k in pending.items() if state.delta[i]<=-0.9*trial[k][0]]
            if not expand:
                return state
            for i,k in expand:
                full,lock=minerals[k]
                value=min(full,trial[k][0]*8.)
                trial[k]=(value,lock)
                if value==full:
                    del pending[i]

    def _exhausted(self,bulk,minerals,guess,exhausted):
        """Eliminate a trial lower bound, counting every atom in that stock."""
        moved=np.array([exhausted.get(k,0.) for k in self.cell.labels_phase])
        free={k:v for k,v in minerals.items() if k not in exhausted}
        result=self.solve(bulk+moved@self.stoich,free,guess[:2])
        result.delta-=moved
        return result

    def _seeded(self,bulk,minerals,guess):
        """Try the trace bound before ill-conditioned free-phase solves.

        Only a dissolution-only bound below native mass precision qualifies.
        Use the same trial as the cold fallback and require unambiguous
        undersaturation of *every* eliminated phase. No stock is discarded.
        If the bound is uncertain, restore the full assemblage and original
        guess. The outer active set still checks all SI signs and budgets.
        """
        if getattr(self,'local',None) is not None and len(guess)>=3:
            trace={k:v for k,(v,locked) in minerals.items() if locked and 0.<v<1.e-12}
            if trace:
                self.trace_trials+=1
                try:
                    result=self._exhausted(bulk,minerals,guess,trace)
                    if all(result.si[self.cell.labels_phase.index(k)]<-.01 for k in trace):
                        self.trace_resolved+=1
                        return result
                except ValueError:
                    self.reset()
        try:
            return self.solve(bulk,minerals,guess)
        except ValueError:
            if not minerals or len(guess)<3:
                raise
        self.reset()
        try:
            return self.solve(bulk,minerals,guess[:2])
        except ValueError:
            exhausted={key:value for key,(value,locked) in minerals.items()
                       if locked and 0.<value<=1.e-10}
            if not exhausted:
                raise
        self.reset()
        return self._exhausted(bulk,minerals,guess,exhausted)

    def endpoint(self,z,lo,hi,initial,mode,window=8.,*,release_hint=None,nominate=False):
        p=self.phases
        guess=phase_guess(initial)
        available=lo+hi>0.
        active=available & (hi>0) & self.slow
        lower=np.zeros_like(active)
        if mode=='buffered':
            lower=(lo>0)&(lo<1.e-12)&(hi==0)
            if release_hint is not None:
                active &= ~release_hint
        elif mode=='retained':
            # A trace dissolution-only carrier can become supersaturated
            # after another mineral releases its constituents. Test x=0,
            # releasing it below saturation just like every upper bound.
            active |= (lo>0)&(lo<=1.e-10)&(hi==0)
        elif mode=='limits':
            lower=(lo>0)&(hi==0)
        elif mode=='trace':
            lower=(lo>0)&(lo<1e-12)&(hi==0)
        elif mode=='pivot':
            active|=available & (hi==0)
            lower=(lo>0)&(lo<1e-12)&(hi==0)
            active&=~lower
        elif mode=='free':
            active[:]=False
        if mode not in ('buffered','pivot') and min(z-(active*hi-lower*lo)@self.stoich)<0:
            active[:]=False
        seen=set()
        alternatives=[]
        for _ in range(1 if release_hint is not None else 40):
            signature=active.tobytes(),lower.tobytes()
            while signature in seen and alternatives:
                active,lower=alternatives.pop()
                signature=active.tobytes(),lower.tobytes()
            require(signature not in seen,'AMR bound cycle')
            seen.add(signature)
            fixed=active*hi-lower*lo
            free=available & ~(active|lower)
            bulk=z-fixed@self.stoich
            # A simultaneous sink may need material from a free dissolving carrier.
            # Transfer a partial credit, subtract it from that same mineral's
            # starting inventory, and undo it when recovering the net extent.
            credit=np.zeros_like(lo)
            for _ in range(len(p)+len(z)):
                if min(bulk)>=0:break
                e=np.argmin(bulk)
                supply=np.where(free,(lo-credit)*self.stoich[:,e],0.)
                k=np.argmax(supply)
                require(supply[k]>0,'No available carrier')
                credit[k]=min(lo[k],credit[k]-1.02*bulk[e]/self.stoich[k,e])
                bulk=z-(fixed-credit)@self.stoich
            require(min(bulk)>=0,'Infeasible deposits')
            minerals={self.cell.labels_phase[j]:(lo[j]-credit[j],hi[j]==0 and credit[j]==0)
                      for j in np.flatnonzero(free)}
            def recover_extent(delta):
                # If the native phase is exhausted, its two contributions are
                # exactly the same original inventory. Reconstruct that endpoint
                # directly. (lo-credit)+credit can exceed lo by one ulp.
                exhausted=free & (credit>0.) & (delta==-(lo-credit))
                return np.where(exhausted,-lo,fixed+delta-credit)
            result=self.seeded(bulk,minerals,guess,window)
            x=recover_extent(result.delta)
            si=result.si
            # An interior dissolution extent must be saturated. The native
            # dissolve_only constraint can stop early for a tiny release from
            # a much larger stock. Solve the interior equation once with the
            # same inventory. The original upper bound (zero) stays in the
            # outer active set and is enforced even if the trial precipitates.
            interior=free & (hi==0.) & (credit==0.) & (x<0.) & (x>-lo) & (abs(si)>=.01)
            if interior.any():
                trial=minerals.copy()
                for j in np.flatnonzero(interior):
                    trial[self.cell.labels_phase[j]]=(lo[j],False)
                result=self.seeded(bulk,trial,guess,window)
                x=recover_extent(result.delta)
                si=result.si
            # When numerical residue is still reported at an exhausted
            # endpoint, solve that bound explicitly and recheck its sign.
            near=free & (x<0.) & (x!=-lo) & (abs(x+lo)<1.e-12) & (si<-.01)
            if near.any():
                lower|=near
                continue
            over=free & (x>hi*(1+1.e-13))
            # The native phase solver may report a tiny positive precipitate
            # or complete loss at its absolute precision. Supersaturation
            # at an exhausted dissolution-only phase requires re-solving
            # the unchanged inventory at the other end of its interval.
            over |= free & (hi==0.) & (x<0.) & (si>=.01)
            release=active & (si<=-.01)
            unbind=lower & (si>=.01)
            if not (over.any() or release.any() or unbind.any()):
                gap=np.where(x>=hi,np.maximum(-si,0),np.where(x==-lo,np.maximum(si,0),abs(si)))
                result.checks[-1]=max(result.checks[-1],gap[available].max(initial=0.))
                if not (result.checks[-1]<.01 and (x>=-lo).all() and (x<=hi*(1+1.e-13)).all()):
                    j=int(np.argmax(np.where(available,gap,0.)))
                    raise ValueError(f'Phase {p[j]} SI {si[j]:.4g}, x {x[j]:.4g}, range [{-lo[j]:.4g},{hi[j]:.4g}]')
                if release_hint is not None:
                    require(_strict_release(lo,hi,self.slow,active,lower,x,si)==release_hint.tobytes(),
                            'Uncertain parcel pivot')
                elif nominate and len(seen)==2:
                    result.warm_release=_strict_release(lo,hi,self.slow,active,lower,x,si)
                return x,result
            if mode=='buffered' and over.any() and np.count_nonzero(release)>1:
                # Keep a paired pivot in reserve. A new cap can compete
                # with several Al-bearing phases. If the block update cycles,
                # release only the most undersaturated bound and re-solve
                # the original inventory. The same SI and mass checks apply.
                alternative=active|over
                alternative[np.argmin(np.where(release,si,np.inf))]=False
                alternatives.append((alternative,lower & ~unbind))
            if mode=='pivot' and release.any():
                worst=np.argmin(np.where(release,si,np.inf))
                release[:]=False
                release[worst]=not over.any()
            active=(active|over)&~release
            lower&=~unbind
        if release_hint is not None:
            raise ValueError('Parcel pivot changed')
        raise ValueError('AMR iteration limit')

    def contact(self,jobs,seconds):
        start=self.calls
        slot=jobs[0].get('_feed_water')
        if slot is not None:
            slot.pop('new',None)
        # EQUI reports a final stock. Roundoff in its difference from the
        # initial stock can move pe during exact aqueous re-speciation and
        # invalidate the SI of an otherwise interior redox phase. Keep the
        # original cold attempts on any failed forecast. Only a failed
        # cold contact gets a finer scale.
        window=8.
        while True:
            before=getattr(self,'warm_trials',0)
            try:
                try:
                    return self._contact(jobs,seconds,start,window)
                except (ValueError,RuntimeError,ArithmeticError):
                    if getattr(self,'warm_trials',0)==before:
                        raise
                    # A changed pivot, any site refit, or any failed native
                    # or owner audit restarts the entire original contact.
                    self.reset()
                    return self._contact(jobs,seconds,start,window,cold=True)
            except ValueError as exc:
                message=str(exc)
                transfer=any(msg in message for msg in
                             ('Invalid phase transfer','Phase ','Unbalanced contact'))
                if not transfer and not any(msg in message for msg in
                        ('Indeterminate SI','No available carrier','PhreeqcRM::RunCells')):
                    raise
                # These are starting windows, never physical limits. seeded()
                # reopens every binding stock. Recompute the complete contact
                # (including both waters) with the original time and budgets.
                stock=max(np.max(j['stock']) for j in jobs)
                scales=(.1,) if transfer else ()
                if self.local is not None:
                    scales+=(1.e-4,1.e-6,1.e-8)
                smaller=next((v for v in scales if v<window and v<stock),None)
                if smaller is None:
                    raise
                window=smaller
                self.reset()

    def _contact(self,jobs,seconds,start,window,*,cold=False):
        dose=sum(j['dose'] for j in jobs)
        weights=[j['dose']/dose for j in jobs]
        def mix(it):
            return sum(a*b for a,b in zip(weights,it,strict=True))
        z=mix(j['liquid'] for j in jobs)
        slot=jobs[0].get('_feed_water')
        initial=self.solve(z) if slot is None else self.feed_water(z,slot)
        # PhreeqcRM returns NumPy scalars. The shared rate laws validate
        # native numeric values, including silica and oxidant activities.
        initial.activity={k:float(a) if isinstance(a,np.floating) else a
                          for k,a in initial.activity.items()}
        limits=[]
        for j in jobs:
            # Keep this phase in the common mass-action problem, but never
            # pass it to the rate library. A dry owner cannot release stock.
            kinetic=j
            if self.illite is not None:
                require(self.local is not None and self.equilibrium[self.illite] and seconds>0.,
                        'A 24-phase contact requires an explicit equilibrium policy')
                kinetic=dict(j,allowed=[k for k in j['allowed'] if k!=rm_precipitation.ILLITE])
            a,b=gem_amr.bounds(self,kinetic,initial,seconds)
            if self.illite is not None:
                i=self.illite
                require(not j['grow'][i] or rm_precipitation.ILLITE in j['allowed'],
                        'Illite site lacks permission')
                if rm_precipitation.ILLITE in j['allowed'] and j['wet'][i]>0. and j['wall']>0.:
                    a[i]=j['stock'][i]
            if 'Rutile' in j['allowed'] and j['wet'][self.r]>0:
                a[self.r]=j['stock'][self.r]
            if 'site_rule' in j:
                require(j['site_rule']==rm_precipitation.SITE_RULE and self.local is not None
                        and seconds>0.,'Unknown site rule')
                b=rm_precipitation.site_limits(j,a,b,self.equilibrium)
            else:
                sites=replacement_sites(j,a,self.i)
                if self.local is not None and seconds>0:
                    rm_precipitation.capacities(sites,self.local,b)
                    if self.illite is not None:
                        rm_precipitation.capacities(sites,np.array([self.illite]),b)
                if 'Rutile' in j['allowed'] and j['grow'][self.r] and j['wall']>0:
                    b[self.r]=min(sites['available'][j['mask'][:,self.r]]/j['vm'][self.r])
            limits.append((a,b))
        lo=mix(a for a,b in limits)
        if self.local is not None:
            # Filter only *absent* elements, after pooling all accessible
            # carriers in the exchanging domains. Never threshold a trace.
            blocked=rm_precipitation.unsupplied(self.stoich,z,lo)
            for _,upper in limits:
                upper[blocked]=0.
        events=0
        warm=False
        eligible=(not cold and slot is not None and window==8. and self.local is not None)
        # The first contact at another order must establish its own pivot.
        # A validated feed may be identical even though dose and dt changed.
        nominate=eligible and (slot.get('new',False) or slot.get('refresh',False))
        previous_overfill=np.inf
        for _ in range(64):
            hi=mix(b for a,b in limits)
            if lo[self.i]+lo[self.r]+z[self.ti]==0:hi[self.r]=0.
            if not (lo+hi).any():
                x,final=np.zeros_like(lo),initial
            else:
                hint=(_release_hint(slot['record'],jobs,seconds,lo,hi,self.slow)
                      if eligible and not events and not nominate else None)
                if hint is not None:
                    # Re-solve from today's water and finite mineral budgets.
                    # The forecast only skips the speculative first pivot.
                    self.warm_trials+=1
                    warm=True
                    x,final=self.endpoint(z,lo,hi,initial,'buffered',window,release_hint=hint)
                else:
                    errors=[]
                    for mode in ('buffered','retained','trace','limits','pivot','free'):
                        try:
                            x,final=self.endpoint(z,lo,hi,initial,mode,window,
                                                  nominate=nominate and not events and mode=='buffered')
                            break
                        except ValueError as e:
                            errors.append(str(e)[:135])
                            self.reset()
                    else:
                        raise ValueError(' / '.join(errors))
            width=np.where(x<0,lo,hi)
            f=np.divide(abs(x),width,out=np.zeros_like(width),where=width>0.)
            require((f<=1.+1.e-13).all(),'Growth beyond site limit')
            changes=[np.where(x<0.,-a,b)*f for a,b in limits]
            require(np.allclose(mix(changes),x,rtol=1.e-13,atol=1.e-15),'Unequal domain stock allocation')
            hits=[gem_amr._limit(j,d,h) for j,d,(l,h) in zip(jobs,changes,limits)]
            if not any(hits):break
            require(not warm,'Parcel pivot needs new site limits')
            events+=1
            # Refit the original owner's limits after each active-set change.
            # Continue beyond the old ten-event budget only on real progress.
            if events==1 or events%10==0:
                previous_overfill=capacity_progress(previous_overfill,jobs,changes)
        else:raise ValueError('Shared pore event did not settle')
        results=[]
        for j,v in zip(jobs,changes):
            g,space=balance(j,v)
            require((g>=-EPS*space).all() and (j['stock']+v>=0).all(),'Pore/stock overdraft')
            extent=owner_extent(j,v)
            aq=np.r_[final.water,final.elements]*j['dose']
            results.append((j['index'],extent,aq,final.volume*j['dose'],final.ph,final.checks))
        diff=sum(r[2][1:]+r[1]@self.stoich for r in results)-z*dose
        require((abs(diff)<dose*(1e-12+1e-11*z)).all(),'Unbalanced contact including solvent and Ti')
        if warm:
            self.warm_accepted+=1
        elif nominate and not events:
            bits=getattr(final,'warm_release',None)
            if bits is not None:
                base=slot['record'][:3]
                slot['record']=(*base,bits+_release_tag(base,jobs,seconds,lo,hi,bits))
        return results,self.calls-start,events
