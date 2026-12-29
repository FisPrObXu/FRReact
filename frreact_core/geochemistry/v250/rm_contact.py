"""Invariants shared by all quadrature orders of a single CT throughflow step."""
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import gem_amr, step_clock
from .gem_film_exchange import rates
from .gem_system import fingerprint


class ContactInvariant(ValueError):
    """A different physical input cannot be repaired by shrinking the clock."""


def check(condition, message):
    if not condition:
        raise ContactInvariant(message)


def geometry(layout):
    from .gem_production import _array_digest
    return fingerprint([_array_digest(a) for a in
                        (layout.cells,layout.volume_m3,layout.area_m2,layout.exchange_m3_s)])


def pairs(layout,seconds):
    """Apply the exchange criterion on the physical graph, before partitioning."""
    result={}
    for offset,cell in enumerate(layout.cells):
        if layout.exchange_m3_s[offset]>0:
            r=rates(layout,offset)
            if sum(r)*seconds>=gem_amr.EXCHANGE_TIMES:
                result[int(cell)]=layout.n_mobile+offset,r
    return result


def audit_films(grid,delta):
    """Mobile rows are verified by apply_domains. Its film rows are padded
    with zeros, so check actual net occupation on the film's own host here.
    """
    from .gem_contact_limits import EPS
    film=delta[grid.layout.n_mobile:]
    vm=grid.shared.molar_volume
    space=grid.old['pore_m3'][grid.layout.cells,grid.site]+np.maximum(-film,0.)@vm
    gap=space-np.maximum(film,0.)@vm
    check((gap>=-EPS*space).all(),'CT film exceeds its own realized pore budget')


@dataclass(frozen=True)
class ContactPlan:
    parent: str
    bath: str
    start: float
    seconds: float
    support: str
    pairs: MappingProxyType
    dose: np.ndarray
    weight: np.ndarray
    digest: str
    end: float | None

    @classmethod
    def create(cls,layout,interval,dose,weight):
        from .gem_production import _array_digest
        dt=interval['duration_s']
        cells=layout.cells
        volume=layout.volume_m3
        q=layout.exchange_m3_s
        check(np.isfinite(dt) and dt>0 and (volume>0).all() and np.isfinite(volume).all()
              and len(cells)==len(q) and (q>=0.).all() and np.isfinite(q).all()
              and (cells>=0).all() and (cells<layout.n_mobile).all() and (np.diff(cells)>0).all()
              and np.isfinite(dose).all() and (dose>=0.).all() and (dose[:,0]>0.).all()
              and len(dose)==len(volume) and weight.shape==volume.shape
              and np.isfinite(weight).all() and (weight>=1.).all(),'Invalid fixed contact graph or dose')
        links=pairs(layout,dt)
        support=geometry(layout)
        # Include identities, not just the number of pairs. Two films may
        # trade places with no change in counts or aggregate discharge.
        inputs=[interval['parent'],interval['bath'],interval['start_s'],dt,support,
                [(i,j) for i,(j,_) in links.items()],_array_digest(dose),_array_digest(weight)]
        end=None
        if 'clock_rule' in interval:
            end=interval['end_s']
            check(interval['clock_rule']==step_clock.VERSION and end-interval['start_s']==dt,
                  'Changed CT contact time basis')
            inputs.extend((step_clock.VERSION,end,interval.get('time_plan')))
        identity=fingerprint(inputs)
        dose.setflags(write=False)
        weight.setflags(write=False)
        return cls(interval['parent'],interval['bath'],interval['start_s'],dt,support,
                   MappingProxyType(links),dose,weight,identity,end)

    def verify(self,layout,interval,delivered):
        window=interval['window']
        n=window['nodes']
        k=interval['node']
        check(type(n) is int and n in (1,2,4,8,16) and type(k) is int and 0<=k<n,
              'Invalid CT node index or count')
        h=self.seconds/n
        if self.end is None:
            start,end=self.start+k*h,self.start+(k+1)*h
        else:
            start,end=step_clock.partition(self.start,self.end,n)[k:k+2]
        check(self.parent==interval['parent'] and self.bath==interval['bath']
              and interval['contact_plan']==self.digest and self.support==geometry(layout)
              and interval['duration_s']==window['interval']==h
              and interval['start_s']==start and interval['end_s']==end
              and np.array_equal(delivered,self.dose/n),'Changed CT contact graph, clock or parcel')


class Feed:
    """One delivery solve per external trial. No mutable grid survives a retry."""
    def __init__(self):
        self.plan=None

    def prepare(self,layout,graph,feed,interval,initial):
        from .rm_throughflow import Transport
        if self.plan is None:
            self.network=Transport(layout.graph(graph),feed,interval['duration_s'])
            dose,weight=self.network.deliver(initial)
            self.plan=ContactPlan.create(layout,interval,dose,weight)
            self.delivery_error=self.network.error
        # drain() accumulates a residual for the candidate it is given.
        # A discarded solution may not influence a finer candidate.
        self.network.error=self.delivery_error
        return self.plan,self.network
