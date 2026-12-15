"""Conservative time integration of the same frozen finite-volume graph."""
from bisect import bisect_right
from copy import copy
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from geochemistry.rc3.transport import GraphTransport

EXPLICIT = 'explicit_euler'
EXPONENTIAL = 'frozen_graph_exponential'
METHODS = {EXPLICIT,EXPONENTIAL}


class ExponentialTransport(GraphTransport):
    """Evolve C, constant inlet forcing, and integral outlet simultaneously."""

    def __init__(self, grid, recipes, schedule, duration_s, *, cuda_uniformization=False, cuda_workspace_reuse=False, integrate_outlet_faces=False, cpu_scipy_scan=False, bounded_long_window=False):
        if cuda_uniformization and cpu_scipy_scan:
            raise ValueError('CPU 扫描试验与 CUDA 输运应分别运行')
        if bounded_long_window and (cuda_uniformization or cpu_scipy_scan):
            raise ValueError('Long frozen intervals require the registered CPU graph')
        self.long_window_enabled=bounded_long_window
        self.long_window_evidence={'windows':0,'maximum_terminal_bound':0.}
        self.long_interval=None
        self.cpu_scan=None
        if cpu_scipy_scan:
            from geochemistry.v200.fused_cpu_exponential import FusedCPUExponential

            self.cpu_scan=FusedCPUExponential()
            self.backend_identity=self.cpu_scan.identity
        super().__init__(grid,recipes,schedule,duration_s)
        water=np.asarray(grid.water_m3,float)*1000.
        if not np.isfinite(water).all() or np.any(water<=0):
            raise ValueError('冻结图要求有限的正水量')
        n=len(water)
        self.water_L=water
        self.total_water_L=float(water.sum())
        self.stable_dt=math.inf  # no explicit Euler stability step
        i,j=np.asarray(grid.diffusion_endpoints).T
        sources=np.r_[grid.internal_from,i,j]
        sinks=np.r_[grid.internal_to,j,i]
        rates=1000.*np.r_[grid.internal_q_m3_s,grid.diffusion_m3_s,grid.diffusion_m3_s]
        outlet_rate=np.bincount(self.bouts,weights=self.qout*1000.,minlength=n)
        loss=np.bincount(sources,weights=rates,minlength=n)+outlet_rate
        # From the nonnegative extensive transfer q*C, divide each receiving
        # row by its own water volume. Negative diagonal represents departure.
        diagonal=-loss/water
        diagonal_rows=np.arange(n)
        generator=sparse.coo_matrix((np.r_[rates/water[sinks],diagonal],
                             (np.r_[sinks,diagonal_rows],np.r_[sources,diagonal_rows])),
                             shape=(n,n)).tocsr()
        self.trace=float(generator.diagonal().sum())
        if bounded_long_window:
            self.long_generator=generator
            self.long_outlet_rate=outlet_rate
        self.device=None
        self.integrate_outlet_faces=integrate_outlet_faces
        self.outlet_face_names=()
        self.face_rates=None
        if integrate_outlet_faces:
            names,face_index=np.unique(grid.boundary_face[self.outflow],return_inverse=True)
            self.outlet_face_names=tuple(map(str,names))
            if len(names)>1:
                self.face_rates=sparse.coo_matrix(
                    (self.qout*1000.,(face_index,self.bouts)),shape=(len(names),n)).tocsr()
                self.max_concentration_growth=max(0.,float(generator.sum(axis=1).max()))
        if cuda_uniformization:
            from geochemistry.v200.cuda_frozen_uniformization import FrozenCUDA

            self.device=FrozenCUDA(generator,outlet_rate,retain_workspace=cuda_workspace_reuse,
                                   face_rates=self.face_rates)
            self.backend_identity=self.device.identity
        else:
            zero_n=sparse.csr_matrix((n,n))
            outlet_rows=sparse.csr_matrix(outlet_rate[None,:]/self.total_water_L)
            if self.face_rates is not None:
                outlet_rows=sparse.vstack((outlet_rows,self.face_rates/self.total_water_L),format='csr')
            self.integral_rows=outlet_rows.shape[0]
            sinks=self.integral_rows
            self.operator=sparse.bmat([[generator,sparse.eye(n),sparse.csr_matrix((n,sinks))],
                                      [zero_n,zero_n,sparse.csr_matrix((n,sinks))],
                                      [outlet_rows,sparse.csr_matrix((sinks,n)),sparse.csr_matrix((sinks,sinks))]],
                                      format='csr')

        if integrate_outlet_faces:
            identity=getattr(self,'backend_identity',{'backend':'cpu_expm_multiply'})
            self.backend_identity=identity | {'face_integrals':'frozen_component_exposure/1',
                                               'outgoing_face_order':self.outlet_face_names}

    def step(self, c, t, dt):
        concentration,inlet,outlet,_=self._integrate(c,t,dt)
        return concentration,inlet,outlet

    def advance_with_outlet_faces(self, c, at, until, *, observe_outlet_faces):
        """Report integrated component amounts on each named outgoing boundary."""
        if not self.integrate_outlet_faces:
            raise ValueError('face-integrated outlet flux must be enabled on this graph')
        return self._advance(c,at,until,math.inf,None,
                             lambda x,t,dt:self._step_observed(x,t,dt,observe_outlet_faces))

    def _step_observed(self,c,t,dt,observe):
        concentration,inlet,outlet,faces=self._integrate(c,t,dt)
        observe(dict(zip(self.outlet_face_names,faces,strict=True)))
        return concentration,inlet,outlet

    def _integrate(self, c, t, dt):
        x=np.asarray(c,float)
        n=len(self.water_L)
        if x.shape!=(n,self.size) or not np.isfinite(x).all():
            raise ValueError('invalid active concentrations')
        if not (np.isfinite(t) and np.isfinite(dt) and 0<=t<self.duration and dt>0):
            raise ValueError('invalid frozen graph integration time')
        event=min((r for r in self.events if r>t),default=self.duration)
        if dt>(event-t)*(1+1e-12):
            raise ValueError('step crosses a recipe event')
        inlet_M_s=np.zeros_like(x)
        for label in self.inlet_faces:
            select=self.fins==label
            recipe=next(row['recipe_id'] for row in self.schedule[label] if row['start_s']<=t<row['end_s'])
            np.add.at(inlet_M_s,self.bins[select],self.qin[select,None]*1000.*self.recipes[recipe])
        forcing=inlet_M_s/self.water_L[:,None]
        faces=()
        long_answer=None
        if self.long_window_enabled and dt*float(self.qout.sum())*1000./self.total_water_L>100.:
            from .frozen_long_interval import FrozenLongInterval

            if self.long_interval is None:
                self.long_interval=FrozenLongInterval(self.long_generator)
            long_answer=self.long_interval.integrate(x,forcing,dt,self.long_outlet_rate,self.face_rates)
        if long_answer is not None:
            concentration,outlet,faces,bound=long_answer
            self.long_window_evidence['windows']+=1
            self.long_window_evidence['maximum_terminal_bound']=max(
                self.long_window_evidence['maximum_terminal_bound'],bound)
        elif self.device is None:
            state=np.vstack([x,forcing,np.zeros((self.integral_rows,self.size))])
            action=expm_multiply if self.cpu_scan is None else self.cpu_scan
            after=action(self.operator*dt,state,traceA=self.trace*dt)
            concentration,outlet=after[:n],after[2*n]*self.total_water_L
            if self.face_rates is not None:
                faces=after[2*n+1:]*self.total_water_L
        else:
            device_result=self.device.integrate(x,forcing,dt)
            concentration,outlet=device_result[:2]
            if self.face_rates is not None:
                faces=device_result[2]
        if len(self.outlet_face_names)==1:
            faces=outlet[None,:].copy()
        elif self.face_rates is not None and long_answer is None:
            # Signed analytical components can cancel inside a face. Use
            # an absolute concentration bound for this roundoff check.
            upper=(abs(x).max(axis=0)+dt*abs(forcing).max(axis=0))*math.exp(self.max_concentration_growth*dt)
            absolute=upper*(float(self.qout.sum())*1000.*dt)+abs(faces).sum(axis=0)+abs(outlet)
            if (not np.isfinite(faces).all() or not np.isfinite(absolute).all()
                    or np.any(abs(faces.sum(axis=0)-outlet)>512*np.finfo(float).eps*absolute)):
                raise ArithmeticError('face-integrated outlet does not close against the aggregate')
        if not np.isfinite(concentration).all() or not np.isfinite(outlet).all():
            raise ValueError('冻结输运积分产生非有限状态')
        return concentration,dt*inlet_M_s.sum(axis=0),outlet,faces

class ScheduledAdvectionTransport(GraphTransport):
    """Prescribed discharge magnitude, fixed flow partition and fixed diffusion."""

    def __init__(self, grid, recipes, schedule, duration_s, *, advection_factors):
        super().__init__(grid, recipes, schedule, duration_s)
        self.water_L = np.asarray(grid.water_m3, float) * 1000.
        self.stable_dt = math.inf
        self.factors = tuple(float(value) for value in advection_factors)
        if (len(self.factors) != len(self.events) - 1
                or any(not math.isfinite(value) or value < 0. for value in self.factors)):
            raise ValueError('advection factors must cover each scheduled interval')
        limit = np.finfo(float).max / max(1., max(self.factors))
        if any(np.any(~np.isfinite(rates) | (abs(rates) > limit))
               for rates in (grid.internal_q_m3_s, grid.boundary_outward_q_m3_s)):
            raise ValueError('scheduled advection rates must remain finite')
        self.backend_identity = {'scheme': 'prescribed_uniform_advection/1', 'factors': self.factors}
        self._active_factor = None
        self._active_graph = None

    def step(self, c, t, dt):
        if not (math.isfinite(t) and 0. <= t < self.duration and math.isfinite(dt) and dt > 0.):
            raise ValueError('invalid scheduled advection time')
        interval = bisect_right(self.events, t) - 1
        if dt > (self.events[interval + 1] - t) * (1. + 1e-12):
            raise ValueError('step crosses an advection event')
        factor = self.factors[interval]
        if factor != self._active_factor:
            grid = copy(self.grid)
            grid.internal_q_m3_s = self.grid.internal_q_m3_s * factor
            grid.boundary_outward_q_m3_s = self.grid.boundary_outward_q_m3_s * factor
            self._active_graph = ExponentialTransport(grid, self.recipes, self.schedule, self.duration)
            self._active_factor = factor
        return self._active_graph.step(c, t, dt)
