"""Conservative mobile inventories for liquid advection with local gas storage."""
from dataclasses import dataclass
import re

import numpy as np

from geochemistry.v200.aqueous_preparation import raw_state
from . import directed_faces, history
from .implicit_transport import DEFAULT_ORDERING, ImplicitTransport


WATER_KG_PER_MOL = 0.018015
_PREFIX = ('solvent_kg', 'H_excess', 'O_excess', 'charge_eq')
_NATIVE_SCALARS = {'total_h':1, 'total_o':2, 'cb':3, 'mass_water':0}
_BLOCK = re.compile(r'(?m)^  -totals[ \t]*\r?\n(?:    [^\n]*\n)*')
_SCALAR = re.compile(r'(?m)^  -(total_h|total_o|cb|mass_water)[ \t]+[^\r\n]*')
ADVECTION_MODES = ('reference', 'candidate-rq')


def open_window_clock(bulk, mapped_faces, initial_liquid_m3, dose_pv, feedback, mode):
    """Select imposed advection and derive physical time for the nominal dose.

    The returned faces drive advection and mechanical dispersion. Molecular
    diffusion and pressure-storage exchange keep their own coefficients.
    """
    if mode not in ADVECTION_MODES:
        raise ValueError(f'Unknown G1 imposed advection mode: {mode}')
    if mode == 'candidate-rq' and feedback.get('mode') != 'RQ':
        raise ValueError('G1 candidate advection requires frozen RQ feedback')
    factor = feedback['rq_factor'] if mode == 'candidate-rq' else 1.
    if any(not np.isfinite(value) or value <= 0. for value in (factor, initial_liquid_m3, dose_pv)):
        raise ValueError('G1 dose, initial liquid capacity and RQ factor must be positive and finite')
    _, native_q, _, _ = directed_faces.as_graph(bulk, mapped_faces)
    faces = directed_faces.scale_fields(mapped_faces, factor) if factor != 1. else mapped_faces
    imposed_q=directed_faces.as_graph(bulk, faces)[1] if factor != 1. else native_q
    if not np.isclose(imposed_q, factor*native_q, rtol=2e-13, atol=0.):
        raise ValueError('G1 imposed discharge does not match the scaled transport faces')
    return faces, dict(mode=mode, factor=factor, reference_inlet_m3_s=native_q,
                       imposed_inlet_m3_s=imposed_q,
                       supply_seconds=dose_pv*initial_liquid_m3/imposed_q)


@dataclass(frozen=True)
class MobileBasis:
    """Store solvent kg, excess H/O, signed charge, and all elemental moles."""
    elements: tuple[str, ...]

    @property
    def names(self):
        return _PREFIX + self.elements

    def read(self, raw, scale):
        return self.read_parsed(raw_state(raw),scale)

    def read_parsed(self, s, scale):
        """Convert one previously validated native solution to extensive cell amounts."""
        atoms={}
        for label, amount in s['totals'].items():
            key=label.split('(',1)[0]
            if key not in ('H','O'):
                atoms[key]=atoms.get(key,0.)+amount
        if set(atoms)-set(self.elements):
            raise ValueError(f'Aqueous elements outside the G1 basis: {set(atoms)-set(self.elements)}')
        solvent=s['mass_water']/WATER_KG_PER_MOL
        return np.array([s['mass_water'],s['total_h']-2*solvent,s['total_o']-solvent,s['cb'],
                         *(atoms.get(k,0.) for k in self.elements)]) / scale

    def bind(self, raw, amount, scale):
        """Rebuild finite analytical totals. Species activities remain guesses."""
        m=np.asarray(amount,float)*scale
        if (m.shape!=(len(self.names),) or not np.isfinite(m).all()
                or m[0]<=0. or np.any(m[4:]<0.)):
            raise ValueError('Invalid transported materialized G1 liquid')
        h2o=m[0]/WATER_KG_PER_MOL
        m[1]+=2*h2o
        m[2]+=h2o
        totals='  -totals\n'+''.join(f'    {e} {n:.17g}\n' for e,n in zip(self.elements,m[4:],strict=True) if n>0.)
        result, n=_BLOCK.subn(lambda _: totals,raw)
        if n!=1:
            raise ValueError('Expected a single native totals section')
        result,n=_SCALAR.subn(lambda match: f'  -{match[1]} {m[_NATIVE_SCALARS[match[1]]]:.17g}',result)
        if n!=len(_NATIVE_SCALARS):
            raise ValueError('Missing native water or charge scalars')
        restored=self.read(result,scale)
        np.testing.assert_allclose(restored,amount,rtol=2e-13,atol=1e-19)
        return result

    def elemental(self, mobile):
        amount=np.asarray(mobile,float).copy()
        solvent=amount[...,0]/WATER_KG_PER_MOL
        amount[...,1]+=2*solvent
        amount[...,2]+=solvent
        return amount


def materialize_equilibrium_inventory(mobile, finite_stock, solid_atoms):
    """Represent signed pre-equilibrium transfer as a legal aqueous and solid seed.

    All phases remain in the equilibrium assembly. A negative aqueous trial
    entry can represent export of freshly mobilized material. Transfer a common
    fraction of the finite equilibrating solids to the analytical liquid totals
    for the chemistry call. This retains H, O, charge, solvent and every element
    in the combined analytical starting inventory. No inaccessible stock is used.
    """
    need = np.maximum(-mobile[4:],0.)
    if not np.any(need):
        return mobile,finite_stock
    available = finite_stock @ solid_atoms[:,3:]
    if np.any(need > available):
        raise ValueError('Transport trial overdraws equilibrating elemental inventory')
    ratios = np.divide(need,available,out=np.zeros_like(need),where=available>0.)
    fraction = min(1.,np.nextafter(float(max(ratios)),1.))
    moved = fraction*finite_stock
    remaining = finite_stock-moved
    shift = moved @ solid_atoms
    materialized = mobile.copy()
    materialized[1:] += shift
    # Subtractions may round the exactly exhausted donor element below zero.
    # Bound that correction by the ulps of the inventory that was transferred.
    excess = np.maximum(-materialized[4:],0.)
    error = 16.*np.finfo(float).eps*(np.abs(mobile[4:])+np.abs(shift[3:])+available)
    if np.any(excess>error):
        raise ValueError('Could not materialize a nonnegative finite equilibrium trial')
    materialized[4:] += excess
    return materialized,remaining


class LiquidTransportLedgerError(ValueError):
    """An otherwise valid trial exceeded the liquid transport conservation gate."""

    def __init__(self, column, residual, limit):
        super().__init__('G1 liquid transport failed the absolute ledger')
        self.column = column
        self.residual = residual
        self.limit = limit


def transport(amounts, volume, bulk, fields, inlet, duration_s, *, spacing, diffusion, dispersion, substeps,
              ordering=DEFAULT_ORDERING):
    """Advance finite mobile stocks. Gas and solids are outside this operator."""
    v=np.asarray(volume,float)
    if fields is None:
        graph=directed_faces.no_advection(v)
    else:
        graph,*_=directed_faces.as_graph(v,fields)
    graph=directed_faces.add_symmetric_exchange(graph,v,bulk,spacing,diffusion,dispersion,fields)
    schedule=history.inlet_boundary_schedule(graph,'feed',duration_s) if fields is not None else {}
    # Vary only the strictly positive solvent column in the near-null
    # diffusion mode. Leave signed excess and dilute solutes uncorrected;
    # distributing a constant to their zero-inventory cells can be negative.
    operator=ImplicitTransport(graph,{'feed':inlet},schedule,duration_s,
                               substeps=substeps,roundoff_columns=(0,),ordering=ordering)
    liters=1000*v.ravel()
    concentration=amounts/liters[:,None]
    result, inc, out, n=operator.advance(concentration,0.,duration_s)
    extensive=result*liters[:,None]
    residual=extensive.sum(axis=0)+out-amounts.sum(axis=0)-inc
    scale=np.abs(amounts).sum(axis=0)+np.abs(inc)
    limit = 2e-10*np.maximum(scale,1e-30)+1e-19
    if np.any(np.abs(residual)>limit):
        column = int(np.argmax(np.abs(residual)/limit))
        raise LiquidTransportLedgerError(column, float(residual[column]), float(limit[column]))
    return extensive, inc, out, dict(steps=n, inward_volume_m3_s=float(operator.qin.sum()),
        outward_volume_m3_s=float(operator.qout.sum()), maximum_component_residual=float(np.max(abs(residual))),
        solvent_conservation_residual_kg=float(residual[0]),roundoff_columns=['solvent_kg'],
        **operator.report())
