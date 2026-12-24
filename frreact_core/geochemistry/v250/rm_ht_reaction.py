"""Finite, wetted CT mass-action reactions. Positive extents mean precipitation."""
import numpy as np

from .gem_system import require
from . import gem_amr, rm_precipitation
from .rm_ht_cell import Cell
from .rm_ht_database import database, names
from .gem_contact_limits import balance, EPS


def phase_guess(state):
    hint={k:state.hint[v] for k,v in names.items() if k not in ('H','O','Fe','S')
          and state.hint[v]!=-99.99}
    for k,v in [('Fe(2)','Fe+2'),('Fe(3)','Fe+3'),('S(6)','SO4-2'),('S(-2)','HS-')]:
        if state.hint[v]!=-99.99:
            hint[k]=state.hint[v]
    return state.ph,state.pe,hint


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

    def __init__(self,config):
        self.config=config
        self.phases=config['phases']
        self.keys=config['keys']
        self.table=config['table']
        self.temperature=self.table['T_K']
        self.data=self.table['rm_ht']
        self.cell=None
        self.calls=0
        self.reset()
        self.stoich=self.cell.stoich
        self.r=self.phases.index('Rutile')
        self.i=self.phases.index('Ilmenite')
        self.ti=self.keys.index('Ti')
        self.slow=np.array([k not in (*gem_amr.FAST,'Rutile','Quartz') for k in self.phases])
        self.local=None
        if 'precipitation' in config:
            self.local=rm_precipitation.indices(self.phases,config['precipitation'])
            self.slow[self.local]=False

    def reset(self,extra=None):
        shifts=self.data['correction']
        if extra is not None:
            shifts={r['key']:shifts[r['key']]+float(x) for r,x in zip(self.cell.rx,extra)}
        db=database(self.table,self.phases,self.data['gamma'],shifts)
        self.cell=Cell(self.table,self.phases,self.keys,db,compact=True)

    def solve(self,z,solid=None,guess=(5.,-1.)):
        for attempt in range(2):
            self.calls+=1
            try:
                d=self.cell.run(z,solid,guess)
                state=self.cell.audit(d,z,solid)
                self.calls+=int(getattr(state,'polished',False))
                # A tiny absolute mass correction can move a nearly depleted
                # element by orders of magnitude in activity. Use that water
                # as a guess only. Re-solve the *original* finite assemblage.
                if (self.local is not None and solid and getattr(state,'polished',False)
                        and np.any((state.delta>0.) & (abs(state.si)>=.01))):
                    self.calls+=1
                    d=self.cell.run(z,solid,phase_guess(state))
                    state=self.cell.audit(d,z,solid)
                    self.calls+=int(getattr(state,'polished',False))
                if state.residual<1.e-4:
                    return state
                if not attempt:
                    self.reset(state.shift)
            finally:
                if attempt:
                    self.reset()
        raise ValueError('Effective log K / mass action mismatch')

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

    def _seeded(self,bulk,minerals,guess):
        """Retry a failed speciation with less information, then a trace bound.

        The transported activities can be a bad seed after holding a phase
        at a bound. Re-use only pH and pe on the first cold retry. On the
        second, test exhaustion of trace dissolution-only phases. Their
        entire stock is moved into this trial's aqueous element vector.
        The original inequalities, SI signs and total balance are checked
        by endpoint and contact, including for the omitted phase.
        """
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
        moved=np.array([exhausted.get(k,0.) for k in self.cell.labels_phase])
        free={k:v for k,v in minerals.items() if k not in exhausted}
        result=self.solve(bulk+moved@self.stoich,free,guess[:2])
        result.delta-=moved
        return result

    def endpoint(self,z,lo,hi,initial,mode,window=8.):
        p=self.phases
        guess=phase_guess(initial)
        available=lo+hi>0.
        active=available & (hi>0) & self.slow
        lower=np.zeros_like(active)
        if mode=='buffered':
            lower=(lo>0)&(lo<1.e-12)&(hi==0)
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
        for _ in range(40):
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
        raise ValueError('AMR iteration limit')

    def contact(self,jobs,seconds):
        start=self.calls
        try:
            return self._contact(jobs,seconds,start,8.)
        except ValueError as exc:
            # Near exhaustion a trace species' SI can be sensitive even to
            # sub-picomole subtraction errors. Retry just this contact, from
            # its immutable parent, with a finer free-phase representation.
            if not (any(msg in str(exc) for msg in ('Invalid phase transfer','Phase ','Unbalanced contact'))
                    and any(np.max(j['stock'])>.1 for j in jobs)):
                raise
            self.reset()
            return self._contact(jobs,seconds,start,.1)

    def _contact(self,jobs,seconds,start,window):
        dose=sum(j['dose'] for j in jobs)
        weights=[j['dose']/dose for j in jobs]
        def mix(it):
            return sum(a*b for a,b in zip(weights,it,strict=True))
        z=mix(j['liquid'] for j in jobs)
        initial=self.solve(z)
        # PhreeqcRM returns NumPy scalars. The shared rate laws validate
        # native numeric values, including silica and oxidant activities.
        initial.activity={k:float(a) if isinstance(a,np.floating) else a
                          for k,a in initial.activity.items()}
        limits=[]
        for j in jobs:
            a,b=gem_amr.bounds(self,j,initial,seconds)
            if self.local is not None and seconds>0:
                rm_precipitation.capacities(j,self.local,b)
            # Fast local equilibrium for accessible rutile. Titanium can
            # leave with the fluid even if no sink is accessible here.
            if 'Rutile' in j['allowed']:
                if j['wet'][self.r]>0:
                    a[self.r]=j['stock'][self.r]
                if j['grow'][self.r] and j['wall']>0:
                    b[self.r]=min(j['available'][j['mask'][:,self.r]]/j['vm'][self.r])
            limits.append((a,b))
        lo=mix(a for a,b in limits)
        if self.local is not None:
            # Filter only *absent* elements, after pooling all accessible
            # carriers in the exchanging domains. Never threshold a trace.
            blocked=rm_precipitation.unsupplied(self.stoich,z,lo)
            for _,upper in limits:
                upper[blocked]=0.
        events=0
        for _ in range(10):
            hi=mix(b for a,b in limits)
            if lo[self.i]+lo[self.r]+z[self.ti]==0:hi[self.r]=0.
            if not (lo+hi).any():
                x,final=np.zeros_like(lo),initial
            else:
                errors=[]
                for mode in ('buffered','retained','trace','limits','pivot','free'):
                    try:
                        x,final=self.endpoint(z,lo,hi,initial,mode,window)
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
            events+=1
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
        return results,self.calls-start,events
