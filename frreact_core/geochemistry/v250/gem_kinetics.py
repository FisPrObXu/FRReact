"""Kinetic CT reactions with a solid-free GEMS3K speciation at each stage.

Inventories are per kg of solvent entering the interval. Reactions conserve
the transported element totals including H and O. The water tracer is returned
by GEMS, never added to the elemental vector.
"""
from contextlib import ExitStack
from dataclasses import dataclass
from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import gem_design as gd, gem_rates as rates
from .activity_world import ActivityAudit
from .gem_ct_batch import Audit
from .gem_node import GemNode
from .gem_system import fingerprint, require

# GEMS3K reports dimensionless chemical potentials in units of its own RT.
GEMS_R = 8.31451


def chemistry(plan):
    """Send only signed chemical data and controls to worker ranks."""
    options = gd._activity_options(plan['model'])
    precisions = {v['binding']['system']['DK'] for v in plan['systems'].values()}
    require(len(precisions)==1, 'Different parent DK across CT partitions')
    return dict(table=plan['table'], template=plan['template_totals'], options=options,
                dk=precisions.pop(), phases=plan['model']['phases'],
                keys=plan['model']['components'][1:], spec=rates.policy(plan))


@dataclass
class State:
    ph: float
    water: float
    volume: float
    ionic_strength: float
    saturation: dict
    activity: dict
    checks: list
    record: dict


class Aqueous:
    """One rank-local TNode per positive aqueous basis, with no filler elements."""

    def __init__(self, config):
        self.config = config
        self.table = config['table']
        self.temperature = self.table['T_K']
        self.solids = {r['key']:r for r in self.table['species'] if r['state']=='Solid'}
        self.keys = config['keys']
        self.phases = config['phases']
        self.mass = gd.water_species(self.table)['mass_kg_mol']
        self.stoich = np.array([[self.solids[k]['atoms'].get(i,0.) for i in self.keys]
                                for k in self.phases])
        self.molar_mass = np.array([self.solids[k]['mass_kg_mol'] for k in self.phases])
        self.stack = ExitStack()
        self.nodes = {}
        self.bindings = {}
        self.correctors = {}
        self.local_calls = self.native_calls = 0

    def __enter__(self):
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        return self

    def __exit__(self,*args):
        return self.stack.__exit__(*args)

    def _basis(self, axes, trace=False):
        key=axes,trace
        if key not in self.nodes:
            code,params,bg,mode = self.config['options']
            totals = {k:self.config['template'][k] for k in axes}
            package = gd.assemble(self.root/str(len(self.nodes)), self.table,totals,[],bg,mode,
                                  code=code,params=params,convergence=self.config['dk'])
            b = package['binding']
            if trace:
                from .gem_production import trace_binding
                with GemNode(b) as reference:
                    b=trace_binding(b,self.root/('trace'+str(len(self.nodes))),True,reference.identity)
            node = self.stack.enter_context(GemNode(b))
            template = node.dump()
            audit = Audit(b,template,self.table)
            require(not audit.solids and set(audit.names[:-1])==set(axes),
                    'Wrong kinetic aqueous basis')
            self.nodes[key] = node,template,audit,ActivityAudit(b),fingerprint(node.identity)
            self.bindings[fingerprint(node.identity)]=b
            if not hasattr(self,'floors'):
                from .gem_system import verified
                import json
                controls=json.loads(verified(package['binding'])[1]['ipm'])[0]['ipm']
                self.floors=controls['pa_DB'],controls['pa_DcMin']
        return self.nodes[key]

    def speciate(self, amounts, saved=None, *, interior=False):
        require(amounts.shape==(len(self.keys),) and np.isfinite(amounts).all()
                and (amounts>=0.).all(), 'Invalid mobile elemental inventory')
        liquid = {k:float(v) for k,v in zip(self.keys,amounts,strict=True) if v}
        require('H' in liquid and 'O' in liquid and 'Ti' not in liquid,
                'Kinetics require finite water and immobile Ti')
        trace=False
        if 'wetted' in self.config['spec']:
            if not hasattr(self,'floors'):
                self._basis(tuple(sorted(liquid)))
            limit,minimum=self.floors
            # Keep sub-resolution components as exact aqueous tracers. They
            # remain in the parent, the next transport and the balance audit.
            # Never create atoms at the solver's minimum input.
            liquid={k:v for k,v in liquid.items() if v>=minimum}
            trace=min(liquid.values())<limit
        node,template,audit,activity,identity = self._basis(tuple(sorted(liquid)),trace)
        fast=('wetted' in self.config['spec'] and self.config['options'][0]=='H'
              and self.config['options'][1][2:4]==[1.,1.] and
              not getattr(self,'native_only',False))
        if fast and (interior or (saved and 'interior' in saved)):
            # No mineral columns occur in the native aqueous solve. Its
            # complete IC vector is the positive liquid axes plus zero charge.
            b=np.array([liquid[k] for k in audit.names[:-1]]+[0.])
            candidate=self._correct(identity,audit,b,saved)
            if candidate is not None:
                out,record=candidate
                self.local_calls+=1
                return self._convert(out,audit,liquid,[],record)
        q = audit.trial(template,0,liquid,{},[])
        if saved is None:
            self.native_calls+=1
            out,_ = node.solve(q)
        else:
            require(saved['identity']==identity, 'Changed kinetic engine or chemical basis')
            out = dict(q,**saved['changes'])
            node.load(out)
            require(node.dump()==out, 'Kinetic aqueous state did not round trip')
        def validated(value):
            checks=audit.check(q,value,1.)
            activity.check(dict(method='SIA' if value['NodeStatusCH']==6 else 'AIA',
                                node=dict(payload=dict(identity=node.identity,dbr=value))))
            return checks
        try:
            checks=validated(out)
        except ValueError as exc:
            if (saved is not None or 'wetted' not in self.config['spec'] or
                    not str(exc).startswith(('Activity or ionic strength','Dissolved activity '))):
                raise
            # Retry only this domain with its own full aqueous solution as
            # a seed. No concentration shifts and no cold-replay solves.
            from .gem_nested import _retry_activity
            self.native_calls+=1
            out,_=_retry_activity(self.bindings[identity],node,audit,q,out,1.)
            checks=validated(out)
        if fast and saved is None:
            from .gem_aqueous_newton import Helgeson
            try:
                self.correctors[identity]=Helgeson(self,audit,out)
            except (ValueError,ArithmeticError,IndexError):
                self.correctors.pop(identity,None)
        record = dict(identity=identity,changes={k:v for k,v in out.items() if v!=q[k]})
        if saved is not None:
            require(saved==record, 'Noncanonical kinetic aqueous record')
        return self._convert(out,audit,liquid,checks,record)

    def _correct(self,identity,audit,b,saved):
        from .gem_aqueous_newton import Helgeson
        if saved is not None:
            require(saved['identity']==identity,'Wrong intermediate aqueous system')
            params=saved['interior']
            u,x,params_g,I=map(np.asarray,params[:4])
            gamma=params_g
            Helgeson.verify_saved(self,audit,b,u,x,gamma,I,*params[4:])
            record=saved
        else:
            model=self.correctors.get(identity)
            if model is None:
                return None
            try:
                result=model.correct(b)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError):
                return None
            if result is None:
                return None
            u,x,gamma,I=result
            record=dict(identity=identity,interior=[u.tolist(),x.tolist(),gamma.tolist(),float(I),
                                                     float(model.B),float(model.b)])
        proton=audit.labels.index('H+')
        ph=-np.log10(x[proton]*gamma[proton]/(x[-1]*self.mass))
        out=dict(xDC=x,gam=gamma,uIC=u,pH=ph,IS=float(I),xPA=[x[-1]],
                 vPS=[x@audit.volume])
        return out,record

    def _solid_map(self,audit):
        species=[]
        for k in self.phases:
            if k=='Rutile':
                continue
            row=self.solids[k]
            atoms,energy=row['atoms'],row['G_J_mol']
            if k=='Ilmenite':
                # Net replacement FeTiO3 -> TiO2 + dissolved Fe,O.
                rutile=self.solids['Rutile']
                atoms={i:v-rutile['atoms'].get(i,0.) for i,v in atoms.items()}
                energy-=rutile['G_J_mol']
            valid=all(i in audit.names or not v for i,v in atoms.items())
            species.append((k,[atoms.get(i,0.) for i in audit.names],
                            energy/(GEMS_R*self.temperature) if valid else np.inf))
        if not species:
            return (),np.empty((0,len(audit.names))),np.empty(0)
        keys,rows,g=zip(*species)
        return keys,np.array(rows,dtype=float),np.array(g)

    def _convert(self,out,audit,liquid,checks,record):
        kg = out['xPA'][0]*self.mass
        require(kg>0. and out['vPS'][0]>0., 'No liquid solvent')
        if 'interior' in record:
            activities=dict(zip(audit.labels[:-1],(out['xDC'][:-1]*out['gam']/kg).tolist(),strict=True))
        else:
            activities = {k:float(x*g/kg) for k,x,g in zip(audit.labels[:-1],out['xDC'][:-1],
                                                      out['gam'][:-1],strict=True)}
        if 'Fe' not in liquid:
            activities['Fe+3'] = 0.
        if not hasattr(audit,'solid_map'):
            audit.solid_map=self._solid_map(audit)
        keys,A,g=audit.solid_map
        si=dict(zip(keys,((A@out['uIC']-g)/log(10.)).tolist(),strict=True))
        return State(out['pH'],out['xPA'][0],out['vPS'][0],out['IS'],si,activities,checks,record)


def tendency(c, spec, state, stock, allowed, can_grow, *, tangent=None):
    """Total reactive area = specific area times current mineral mass.

    A seed is a separate substrate for a missing phase only. Never infer an
    area from another mineral or let two liquid domains spend the same stock.
    """
    change = np.zeros_like(stock)
    for j,k in enumerate(c.phases):
        if k not in allowed or k=='Rutile':
            continue
        si = state.saturation[k]
        growth = spec['growth'].get(k) if can_grow[j] else None
        # Continue the active slope through saturation only for internal
        # Newton probes. The actual residual and the endpoint always use
        # the physical one-sided rate.
        extended=0.<si<.01 and not growth and tangent is not None and tangent[j]
        if si==0 or (si>0 and not growth and not extended):
            continue
        if 'local_area' in spec:
            area=spec['local_area'][j]
        elif stock[j]>0:
            area = spec['area_m2_kg'].get(k,0.)*c.molar_mass[j]*stock[j]
            if si>0 and growth=='thermochimie':
                # Persistent heterogeneous substrate. Its area never supplies
                # mineral or contributes to dissolution of the new precipitate.
                area += spec['seed_m2_kg_water'].get(k,0.)*state.water*c.mass
        elif si>0:
            area = spec['seed_m2_kg_water'].get(k,0.)*state.water*c.mass
        else:
            continue
        if not area:
            continue
        rate = rates.flux(k,c.temperature,state.ph,-si if extended else si,state.activity,growth=growth,
                          theta=spec['theta'],eta=spec['eta'],extrapolate=spec['extrapolate'],
                          calibration=spec.get('calibration'))
        if extended:
            rate=-rate
        change[j] -= area*rate
        if k=='Ilmenite' and rate and not getattr(c,'mobile_ti',False):
            require('Rutile' in allowed and can_grow[c.phases.index('Rutile')],
                    'Ilmenite replacement requires a permitted rutile sink')
            change[c.phases.index('Rutile')] += area*rate
    require(np.isfinite(change).all(), 'Non-finite kinetic source')
    return change


def _state(c,job,delta,saved,*,trial=False,interior=False,tangent=None):
    """Rebuild totals from one parent, including oxygen, never from rounded bPS."""
    if hasattr(c,'paired_state'):
        return c.paired_state(delta,saved,trial=trial,interior=interior,tangent=tangent)
    stock = job['stock'] + delta
    liquid = job['liquid'] - delta @ c.stoich
    require((stock>=0.).all() and (liquid>=0.).all(), 'Kinetic inventory exhausted')
    if not trial:
        from .gem_contact_limits import EPS, balance
        gap,space=balance(job,delta)
        require((gap>=-EPS*space).all(), 'Kinetic pore capacity exceeded')
    spec=c.config['spec']
    state = (c.speciate(liquid,saved,interior=True) if (trial or interior) and 'wetted' in spec
             else c.speciate(liquid,saved))
    if 'wetted' in spec:
        from .gem_wetted import reactive_area
        spec=dict(spec,local_area=reactive_area(c,job,state,stock))
    derivative = tendency(c,spec,state,stock,job['allowed'],job['grow'],
                          tangent=tangent if trial else None)
    return state,derivative


def _error(c,job,old,delta,embedded):
    """Dimensionless Euler/Heun difference for both solid and aqueous totals."""
    spec=c.config['spec']
    def norm(a,b,d):
        tol = spec['atol_mol_kg']+spec['rtol']*np.maximum(abs(a),abs(b))
        return np.max(abs(d)/tol)
    e = delta-embedded
    return float(max(norm(job['stock']+old,job['stock']+delta,e),
                     norm(job['liquid']-old@c.stoich,job['liquid']-delta@c.stoich,e@c.stoich)))


def integrate(c, job, seconds, saved=None):
    """Adaptive explicit trapezoid with re-speciation at predictor and endpoint.

    Reject the whole trial on infeasible mass, volume, speciation, or error.
    Cold replay audits every accepted step and rate without calling the minimizer.
    """
    require(np.isfinite(seconds) and seconds>0., 'Kinetics require positive elapsed time')
    original = job['stock']
    require((original>=0).all() and (job['liquid']>=0).all()
            and not any(n and k not in job['allowed'] for k,n in zip(c.phases,original,strict=True)),
            'Incorrect kinetic partition')
    if c.config['spec'].get('integrator')==rates.IMPLICIT:
        from .gem_bdf import advance
        return advance(c,job,seconds,saved)
    delta = np.zeros_like(original)
    cold = saved is not None
    if cold:
        require(isinstance(saved['initial'],dict),'Missing initial aqueous state')
    state,r0 = _state(c,job,delta,saved['initial'] if cold else None)
    steps = []
    record = dict(initial=state.record,steps=steps)
    elapsed = 0.
    # Estimate the first step before asking the activity model to evaluate
    # a potentially enormous one-step dissolution pulse. This limits only
    # the initial trial duration, never the flux or the accepted inventory.
    solutes = [i for i,k in enumerate(c.keys) if k not in ('H','O')]
    loading = abs(r0@c.stoich[:,solutes]).sum()
    h = min(seconds,.01*max(job['liquid'][solutes].sum(),1.e-6)/loading) if loading else seconds
    last = ''
    for trial in range(c.config['spec']['max_trials']):
        if cold:
            require(trial<len(saved['steps']), 'Incomplete kinetic trajectory')
            event = saved['steps'][trial]
            require(isinstance(event['predictor'],dict) and isinstance(event['endpoint'],dict),
                    'Missing kinetic aqueous state')
            h = event['dt_s']
        require(0<h<=seconds-elapsed and elapsed+h>elapsed,
                'Invalid kinetic step or step underflow '+last)
        predictor = delta+h*r0
        try:
            mid,r1 = _state(c,job,predictor,event['predictor'] if cold else None)
            proposed = delta+.5*h*(r0+r1)
            error = _error(c,job,delta,proposed,predictor)
            if error>1.:
                require(not cold,'Replayed kinetic error exceeds tolerance')
                h *= max(.1,.85/sqrt(error))
                last = 'local error '+str(error)
                continue
            end,r2 = _state(c,job,proposed,event['endpoint'] if cold else None)
        except (RuntimeError,ValueError) as exc:
            if cold:
                raise
            last = str(exc)
            h *= .25
            continue
        steps.append(dict(dt_s=h,error=error,predictor=mid.record,endpoint=end.record))
        elapsed = seconds if h==seconds-elapsed else elapsed+h
        state,r0,delta = end,r2,proposed
        if elapsed==seconds:
            break
        h = min(seconds-elapsed,h*min(4.,.9/sqrt(max(error,1.e-12))))
    else:
        raise ValueError(f'Kinetic substep budget exceeded at {elapsed:g}/{seconds:g} s. {last}')
    record['delta'] = delta.tolist()
    if cold:
        require(record==saved, 'Kinetic replay or clock mismatch')
    return _balance(c,job,delta,state,record)


def _balance(c,job,delta,state,record):
    original = job['stock']
    final = original+delta
    aqueous = job['liquid']-delta@c.stoich
    residual = (final-original)@c.stoich + (aqueous-job['liquid'])
    tolerance = 1.e-12+1.e-11*(original@c.stoich+job['liquid'])
    require((abs(residual)<=tolerance).all(), 'Kinetic element balance failed')
    return final,aqueous,state,record


def cell_input(grid, index, allowed):
    """Reuse CT ownership masks, phase permissions and volume credits."""
    sh=grid.shared
    vm=sh.molar_volume
    unit=float(grid.aq[index,0]*grid.mass)
    require(unit>0. and np.isfinite(unit), 'Invalid water dose')
    if index<grid.layout.n_mobile:
        free,release,mask = sh.available_m3[index],sh.dissolution[index],sh.precipitate[index]
    else:
        parent=grid.layout.cells[index-grid.layout.n_mobile]
        free=np.array([grid.old['pore_m3'][parent,grid.site],0.])
        v=sh.stock[index]*vm
        release=np.stack((v,np.zeros_like(v)))
        mask=np.zeros_like(release,dtype=bool)
        mask[0]=[k in allowed for k in grid.phases]
    grow=np.array([k in allowed and k not in grid.dissolve for k in grid.phases]) & mask[0]
    extra={}
    if hasattr(grid,'kinetic_surfaces'):
        area,wall=grid.kinetic_surfaces
        extra=dict(wet=area[index]/unit,wall=float(wall[index]/unit))
    return dict(index=int(index), dose=unit, stock=sh.stock[index]/unit, liquid=grid.aq[index,1:]/unit,
                parent_solid=sh.stock[index], parent_elements=grid.aq[index,1:],
                available=free/unit, release=release/unit, mask=mask, vm=vm,
                allowed=allowed, grow=grow,**extra)
