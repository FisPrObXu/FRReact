"""Finite-volume implicit reaction and transport over a CT contact patch.

This local research solver uses one native equilibrium from the fixed
beginning-of-stage stock at each trial. Its unknowns are the analytical
liquid inventory supplied to the deck and the physical pressure. A time
stage is accepted using the unscaled pore and face balances.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import least_squares

from .connected_seal import ConnectedImplicit
from .sealed_inventory import diffusion_graph
from .sealed_response import SealedResponse


@dataclass
class Endpoint:
    mobile: np.ndarray
    liquid: float
    pore: float
    gas: float


@dataclass(frozen=True)
class PressurePorts:
    """Pressure-controlled contacts with an external water reservoir."""

    nodes: np.ndarray
    geometric_m: np.ndarray
    pressure_Pa: float
    incoming_per_kg: np.ndarray

    def rates(self, mobile, liquid, pore, gas, pressure_drop, permeability, viscosity):
        nodes = self.nodes
        rho = mobile[nodes, 0] / liquid[nodes]
        saturation = 1. - gas[nodes] / pore[nodes]
        mass_rate = (self.geometric_m * permeability[nodes] * saturation**3
                     / viscosity * rho * pressure_drop)
        upstream = np.where(mass_rate[:, None] >= 0.,
                            mobile[nodes] / mobile[nodes, 0, None], self.incoming_per_kg)
        return mass_rate[:, None] * upstream


def divergence(node_count, left, right, flux):
    result = np.zeros((node_count, flux.shape[1]))
    np.add.at(result,left,flux)
    np.add.at(result,right,-flux)
    return result


def face_rates(graph, mobile, liquid, pore, gas, delta_pressure, permeability, viscosity, diffusion, *,
               compensated_face_pressure=None, molecular_conductance=None):
    """Positive flux moves from the left endpoint to the right endpoint."""
    left,right = graph.left,graph.right
    concentration = mobile/liquid[:,None]
    molecular = diffusion*graph.geometric_m if molecular_conductance is None else molecular_conductance
    diffusive = molecular[:,None]*(concentration[left]-concentration[right])
    diffusive[:,0] = 0.
    rho = concentration[:,0]
    perm = permeability*(1.-gas/pore)**3
    conductance = (2.*graph.geometric_m*np.sqrt(rho[left]*rho[right])
                   /(viscosity*(1./perm[left]+1./perm[right])))
    drop=delta_pressure[left]-delta_pressure[right] if compensated_face_pressure is None else compensated_face_pressure
    water = conductance*drop
    donor = np.where(water>=0.,left,right)
    advective = water[:,None]*mobile[donor]/mobile[donor,0,None]
    return diffusive,advective


def _modal_weights(graph, capacity, conductance, interval, port_diagonal):
    """Apply (I + dt L) scaling in storage-weighted coordinates."""
    sqrt = np.sqrt(capacity)
    lap = diffusion_graph(len(capacity),graph.left,graph.right,conductance).toarray()
    if port_diagonal is not None:
        lap[np.diag_indices_from(lap)] += port_diagonal
    rates,modes = np.linalg.eigh(lap/sqrt[:,None]/sqrt[None,:])
    rates = np.maximum(rates,0.)
    # Closed patches have one exact constant mode. A connected port fixes that mode.
    positive = np.count_nonzero(rates > max(rates) * 1e-13)
    expected = len(capacity) - int(port_diagonal is None)
    if positive != expected:
        raise ValueError('Implicit local calculation requires one connected contact patch')
    if port_diagonal is None:
        rates[0] = 0.
    return sqrt,modes,1./(1.+interval*rates)


class StoragePressureCoordinates:
    """Invert pressure storage and carry local pressure differences in face coordinates."""

    def __init__(self, graph, capacity, conductance, interval, scale, port_conductance):
        self.capacity=np.asarray(capacity)
        self.scale=scale
        self.weights=interval*np.asarray(conductance)
        self.operator=ConnectedImplicit(graph,self.capacity,conductance,interval,
                                       port_conductance=port_conductance)

    def coordinate_for_pressure(self, departure):
        graph = self.operator.graph
        left,right = graph.left,graph.right
        flux = self.weights*(departure[left]-departure[right])
        result = self.operator.diagonal*departure
        np.add.at(result,left,flux)
        np.add.at(result,right,-flux)
        return self.encode(result)

    def encode(self, right_hand_side):
        return right_hand_side/(self.capacity*self.scale)

    def adjoint(self, node_weight):
        inverse,_ = self.operator.linearized(node_weight[:, None])
        return self.capacity*self.scale*inverse[:, 0]

    def direction(self,x):
        departure,drop = self.operator.linearized((self.capacity*self.scale*x)[:,None])
        return departure[:,0],drop[:,0]

    def decode(self, x):
        departure,flux=self.operator.solve((self.capacity*self.scale*x)[:,None])
        pressure_drop=np.divide(flux[:,0],self.weights,out=np.zeros_like(self.weights),where=self.weights>0.)
        return departure[:,0],pressure_drop


def endpoint_vector(endpoint):
    return np.r_[endpoint.mobile,endpoint.liquid,endpoint.pore,endpoint.gas]


def native_response_block(project, i, inventory, pressure, scale, x, low, origin,
                          step, pressure_scale, pressure_limits):
    """Probe one cell from its fixed stage inventory on either admissible side."""
    channels = len(inventory)
    columns = []
    rejected = 0
    for j in range(channels+1):
        h = step if j==channels else step*max(1.,abs(x[j]))
        for sign in (1.,-1.):
            trial = inventory.copy()
            trial_pressure = pressure
            if j==channels:
                trial_pressure += sign*h*pressure_scale
                if not pressure_limits[0]<=trial_pressure<=pressure_limits[1]:
                    continue
            else:
                if x[j]+sign*h<low[j]:
                    continue
                trial[j] += sign*h*scale[j]
            try:
                _,candidate = project(i,trial,trial_pressure)
            except (ArithmeticError,AssertionError,ValueError):
                rejected += 1
                continue
            columns.append((endpoint_vector(candidate)-origin)/(sign*h))
            break
        else:
            raise ValueError(f'No admissible native response at node {i}, channel {j}')
    return np.column_stack(columns),rejected


class ImplicitPatch:
    def __init__(self, graph, start, pressure, project: Callable, *, interval, permeability,
                 viscosity, diffusion, pressure_limits, older_transfer=None, pressure_coordinates="modes",
                 jacobian="finite", response_map=None, pressure_ports=None, reference_mobile_per_kg=None,
                 project_map=None, equilibration_element_capacity=None, imposed_throughflow=None,
                 molecular_conductance=None, inventory_weights=None):
        self.graph = graph
        self.start = np.stack([s.mobile for s in start])
        self.count,self.channels = self.start.shape
        self.inventory_weights = None if inventory_weights is None else np.asarray(inventory_weights,float)
        if (self.inventory_weights is not None
            and (self.inventory_weights.shape!=(self.channels,self.channels)
                 or np.any(~np.isfinite(self.inventory_weights)))):
            raise ValueError('Invalid domain inventory residual weights')
        self.equilibration_element_capacity = (
            np.zeros_like(self.start[:,4:]) if equilibration_element_capacity is None
            else np.asarray(equilibration_element_capacity,float))
        if (self.equilibration_element_capacity.shape!=self.start[:,4:].shape
            or np.any(~np.isfinite(self.equilibration_element_capacity)
                      | (self.equilibration_element_capacity<0.))):
            raise ValueError('Invalid equilibrating elemental capacity')
        if jacobian not in ('finite','response','krylov'):
            raise ValueError('Unknown Jacobian method')
        if self.count<2 or (jacobian!='krylov' and self.count>32) or not np.isfinite(interval) or interval<=0.:
            raise ValueError('Use a supported patch size and a positive finite physical step')
        if jacobian=='krylov' and pressure_coordinates!='storage':
            raise ValueError('Matrix-free chemistry requires sparse pressure coordinates')
        if pressure_ports is not None:
            nodes = pressure_ports.nodes
            geom = pressure_ports.geometric_m
            reservoir = pressure_ports.incoming_per_kg
            if (nodes.ndim != 1 or nodes.size == 0 or geom.shape != nodes.shape
                or not np.issubdtype(nodes.dtype,np.integer) or np.any(nodes < 0)
                or np.any(nodes >= self.count) or np.any(~np.isfinite(geom) | (geom <= 0.))
                or reservoir.shape != (self.channels,) or not np.all(np.isfinite(reservoir))
                or reservoir[0] != 1. or np.any(reservoir[4:] < 0.)
                or not np.isfinite(pressure_ports.pressure_Pa)):
                raise ValueError('Invalid CT pressure port or reservoir inventory')
        self.pressure_ports = pressure_ports
        self.jacobian = jacobian
        self.project = project
        self.project_map = project_map
        self.response_map = response_map
        self.interval = interval
        self.permeability = np.asarray(permeability)
        self.viscosity = viscosity
        self.diffusion = diffusion
        self.molecular_conductance = (diffusion*graph.geometric_m if molecular_conductance is None
                                      else np.asarray(molecular_conductance,float))
        if (self.molecular_conductance.shape!=graph.geometric_m.shape
            or np.any(~np.isfinite(self.molecular_conductance)|(self.molecular_conductance<0.))):
            raise ValueError('Invalid frozen molecular conductance')
        self.imposed_throughflow = imposed_throughflow
        if imposed_throughflow is not None and imposed_throughflow.source_per_s.shape!=self.start.shape:
            raise ValueError('Imposed CT throughflow must use the stage dimensions')
        self.older_transfer = np.zeros_like(self.start) if older_transfer is None else older_transfer
        self.p0 = float(np.mean(pressure))
        self.p_scale = 1.e5
        self.pressure_limits = np.asarray(pressure_limits)
        water = self.start[:,0]
        liquid = np.array([s.liquid for s in start])
        rho = water/liquid
        pore = np.array([s.pore for s in start])
        gas = np.array([s.gas for s in start])
        # The scale is a preconditioner. Native inventories and geometry are not altered.
        element_scale = np.maximum(np.max(abs(self.start)/water[:,None],axis=0),1.e-7)
        if reference_mobile_per_kg is not None:
            reference = np.asarray(reference_mobile_per_kg, dtype=float)
            if reference.shape != element_scale.shape or np.any(~np.isfinite(reference) | (reference < 0.)):
                raise ValueError('Invalid implicit component normalization reference')
            element_scale = np.maximum(element_scale, reference)
        element_scale[3] = max(element_scale[3],1.e-6)
        self.pore_scale = 1.e-4
        element_scale[0] = self.pore_scale
        self.scale = water[:,None]*element_scale
        left,right = graph.left,graph.right
        k = self.permeability*(1.-gas/pore)**3
        k_mass = 2.*graph.geometric_m*np.sqrt(rho[left]*rho[right])/(viscosity*(1/k[left]+1/k[right]))
        capacity=water*1.e-9
        pressure_rhs=capacity*(np.asarray(pressure)-self.p0)-self.older_transfer[:,0]
        port_diagonal = None
        if pressure_ports is not None:
            nodes = pressure_ports.nodes
            port_diagonal = np.bincount(nodes, weights=pressure_ports.geometric_m
                                        * k[nodes] * rho[nodes] / viscosity, minlength=self.count)
            pressure_rhs += interval * port_diagonal * (pressure_ports.pressure_Pa - self.p0)
        self.sparse_pressure=None
        if pressure_coordinates=='storage':
            self.sparse_pressure=StoragePressureCoordinates(graph,capacity,k_mass,interval,self.p_scale,
                                                           port_diagonal)
            first_pressure=self.sparse_pressure.encode(pressure_rhs)
            _,drop=self.sparse_pressure.decode(first_pressure)
            water_flux=(drop*k_mass*interval)[:,None]
        elif pressure_coordinates=='modes':
            root,modes,attenuation=_modal_weights(graph,capacity,k_mass,interval,port_diagonal)
            self.pressure_map=(modes/root[:,None])*(np.sqrt(capacity.sum())*self.p_scale*attenuation[None,:])
            if port_diagonal is None:
                linear=ConnectedImplicit(graph,capacity,k_mass,interval)
                departure,water_flux=linear.solve(pressure_rhs[:,None])
                first_pressure=np.linalg.solve(self.pressure_map,departure[:,0])
            else:
                first_pressure = (modes.T @ (pressure_rhs / root)) / (np.sqrt(capacity.sum()) * self.p_scale)
                _,drop = self.pressure_coordinates(first_pressure)
                water_flux=(drop*k_mass*interval)[:,None]
        else:
            raise ValueError('Unrecognized pressure coordinates')
        f=water_flux[:,0]
        donor=np.where(f>=0.,left,right)
        adv=f[:,None]*self.start[donor]/water[donor,None]
        provisional=self.start-self.older_transfer-divergence(self.count,left,right,adv)
        if pressure_ports is not None:
            departure,_ = self.pressure_coordinates(first_pressure)
            port_rates = pressure_ports.rates(self.start,liquid,pore,gas,
                departure[nodes]+(self.p0-pressure_ports.pressure_Pa),self.permeability,viscosity)
            np.add.at(provisional,nodes,-interval*port_rates)
        predictor=ConnectedImplicit(graph,liquid,self.molecular_conductance,interval)
        concentration,_=predictor.solve(provisional[:,1:])
        trial=np.column_stack((provisional[:,0],liquid[:,None]*concentration))
        self.initial = np.column_stack(((trial-self.start)/self.scale,first_pressure))
        self.initial[:,4:-1]=np.where(trial[:,4:]>=-self.equilibration_element_capacity,
                                       self.initial[:,4:-1],0.)
        self.projections = 0
        self.rejected_projections = 0
        self._cache = [None]*self.count
        self.best = None

    def coordinate_for_pressure(self, pressure):
        departure = np.asarray(pressure)-self.p0
        if self.sparse_pressure is not None:
            return self.sparse_pressure.coordinate_for_pressure(departure)
        return np.linalg.solve(self.pressure_map,departure)

    def pressure_coordinates(self, coordinate):
        if self.sparse_pressure is not None:
            return self.sparse_pressure.decode(coordinate)
        departure = self.pressure_map@coordinate
        return departure,departure[self.graph.left]-departure[self.graph.right]

    def linear_pressure_coordinates(self, coordinate):
        if self.sparse_pressure is not None:
            return self.sparse_pressure.direction(coordinate)
        return self.pressure_coordinates(coordinate)

    def pressure_adjoint(self, node, face):
        target = node+divergence(self.count,self.graph.left,self.graph.right,face[:, None])[:, 0]
        if self.sparse_pressure is not None:
            return self.sparse_pressure.adjoint(target)
        return self.pressure_map.T@target

    def _local_response(self, x, low, step):
        _, fields, metrics = self._fields(x)
        end = [endpoint for _,endpoint in fields]
        pressure = metrics['pressure_departure_Pa']+self.p0
        requests = ((i,inventory,pressure[i],self.scale[i],x[i],low[i],endpoint_vector(end[i]),
                     step,self.p_scale,self.pressure_limits)
                    for i,inventory in enumerate(metrics['trial']))
        if self.response_map is None:
            results = (native_response_block(self.project,*request) for request in requests)
        else:
            results = self.response_map(requests)
        derivatives=[]
        for block,rejected in results:
            derivatives.append(block)
            self.projections += self.channels+1
            self.rejected_projections += rejected
        return SealedResponse(self,end,metrics['face_pressure_drop_Pa'],np.stack(derivatives),
                              metrics.get('boundary_transport_out'))

    def _fields(self,x):
        trial = self.start+x[:,:-1]*self.scale
        departure,drop = self.pressure_coordinates(x[:,-1])
        if np.any((departure+self.p0<self.pressure_limits[0])|(departure+self.p0>self.pressure_limits[1])):
            raise ValueError('Trial pressure escaped the native EOS interval')
        fields = [None]*self.count
        missing = []
        for i,(liquid,p) in enumerate(zip(trial,departure+self.p0,strict=True)):
            key = liquid.tobytes(),float(p)
            hit = self._cache[i]
            if hit is not None and key==hit[0]:
                fields[i] = hit[1:]
            else:
                missing.append((i,liquid,p,key))
        if missing:
            requests = [(i,liquid,p) for i,liquid,p,_ in missing]
            evaluated = (self.project(*item) for item in requests) if self.project_map is None else self.project_map(requests)
            for (i,_,_,key),(native,endpoint) in zip(missing,evaluated,strict=True):
                self._cache[i] = key,native,endpoint
                fields[i] = native,endpoint
                self.projections += 1
        end = [pack[1] for pack in fields]
        mobile = np.stack([s.mobile for s in end])
        liquid = np.array([s.liquid for s in end])
        pore = np.array([s.pore for s in end])
        gas = np.array([s.gas for s in end])
        diff,adv = face_rates(self.graph,mobile,liquid,pore,gas,departure,self.permeability,
                             self.viscosity,self.diffusion,compensated_face_pressure=drop,
                             molecular_conductance=self.molecular_conductance)
        flux = divergence(self.count,self.graph.left,self.graph.right,self.interval*(diff+adv))
        port_transfer = None
        if self.pressure_ports is not None:
            ports = self.pressure_ports
            port_transfer = self.interval * ports.rates(
                mobile, liquid, pore, gas, departure[ports.nodes] + (self.p0 - ports.pressure_Pa),
                self.permeability, self.viscosity)
            np.add.at(flux, ports.nodes, port_transfer)
        if self.imposed_throughflow is not None:
            flux += self.interval*self.imposed_throughflow.rates(mobile/liquid[:,None])
        raw = (trial-self.start)+self.older_transfer+flux
        pore_defect = (liquid+gas-pore)/pore
        residual = np.column_stack((raw/self.scale,pore_defect/self.pore_scale))
        metrics = dict(raw=raw,pore_defect=pore_defect,flux=flux,
                       diffusive=diff,advective=adv,trial=trial,pressure_departure_Pa=departure,face_pressure_drop_Pa=drop)
        if port_transfer is not None:
            metrics['boundary_transport_out'] = port_transfer
        if self.imposed_throughflow is not None:
            metrics['imposed_in'],metrics['imposed_out'] = self.imposed_throughflow.boundary(
                mobile/liquid[:,None],self.interval)
        return residual,fields,metrics

    def objective_vector(self, rows):
        values = rows.ravel()
        if self.inventory_weights is None:
            return values
        inventory = (rows[:,:-1]*self.scale).sum(axis=0)
        return np.r_[values,self.inventory_weights@inventory]

    def solve(self, *, max_evaluations=60, jacobian_step=3.e-5, previous_stage=None,
              accept=None,response_age=1,progress=None):
        n,columns=self.count,self.channels+1
        initial = self.initial.copy()
        low = np.full_like(initial,-np.inf)
        high = np.full_like(initial,np.inf)
        low[:,0] = -.95*self.start[:,0]/self.scale[:,0]
        low[:,4:-1] = -(self.start[:,4:]+self.equilibration_element_capacity)/self.scale[:,4:]
        # Retain the baseline in the active-set domain, including absent solutes.
        low = low.ravel()
        high = high.ravel()

        def fun(z):
            try:
                r,f,m = self._fields(z.reshape(n,columns))
            except (ArithmeticError,AssertionError,ValueError):
                self.rejected_projections+=1
                # A miss in the native solver is not a candidate for acceptance.
                if self.best is None:
                    raise
                return np.full(self.count*(self.channels+1)+(self.channels if self.inventory_weights is not None else 0),
                               max(1.,10.*self.best[0]))
            normalized = self.objective_vector(r)
            norm=float(np.linalg.norm(normalized))
            if self.best is None or norm<self.best[0]:
                self.best = norm,z.copy(),f,m
            return normalized

        def jac(z):
            reference=self.objective_vector(self._fields(z.reshape(n,columns))[0])
            cached=self._cache.copy()
            columns_out=[]
            for i in range(z.size):
                scale=jacobian_step*max(1.,abs(z[i]))
                direction = -1. if z[i]+scale>=high[i] else 1.
                trial=z.copy()
                trial[i]+=direction*scale
                if trial[i]<low[i] or trial[i]>high[i]:
                    raise ValueError('Finite difference is outside the physical trial bounds')
                try:
                    test=self.objective_vector(self._fields(trial.reshape(n,columns))[0])
                except (ArithmeticError,AssertionError,ValueError):
                    self.rejected_projections+=1
                    trial[i]=z[i]-direction*scale
                    if not low[i]<=trial[i]<=high[i]:
                        raise
                    test=self.objective_vector(self._fields(trial.reshape(n,columns))[0])
                    direction=-direction
                columns_out.append((test-reference)/(direction*scale))
                # The next column in this cell must also start from the baseline.
                self._cache[:]=cached
            return np.column_stack(columns_out)

        if previous_stage is not None:
            for candidate in (initial,previous_stage):
                if np.all(candidate.ravel()>=low):
                    fun(candidate.ravel())
            initial = self.best[1].reshape(n,columns)

        x0 = initial.ravel()
        first_linearization = None
        nonlinear_options = dict(method='dogbox',x_scale='jac')
        if self.jacobian=='krylov':
            first_linearization = self._local_response(initial,low.reshape(n,columns),jacobian_step)
            # Estimate the column norms by a small deterministic sample in
            # residual space. This supplies dogbox's variable scale without
            # forming a dense matrix or solving extra native chemistries.
            probes=np.random.default_rng(403).choice((-1.,1.),size=(12,first_linearization.shape[0]))
            squared=np.mean([first_linearization.rmatvec(v)**2 for v in probes],axis=0)
            scale=1./np.clip(np.sqrt(squared),1.e-3,1.e3)
            nonlinear_options=dict(method='dogbox',tr_solver='lsmr',x_scale=scale,
                                   tr_options={'atol':1.e-9,'btol':1.e-9,'maxiter':300})

        cached_linearization = first_linearization
        previous_norm = np.inf
        updates_since_refresh = 0

        def response(z):
            nonlocal cached_linearization,previous_norm,updates_since_refresh
            if first_linearization is not None and np.array_equal(z,x0):
                return first_linearization
            norm = float(np.linalg.norm(self.objective_vector(self._fields(z.reshape(n,columns))[0])))
            # Reuse the expensive native slopes only while the exact residual
            # decreases substantially. Accepted equations always use new native states.
            if (cached_linearization is None or updates_since_refresh>=response_age-1
                or norm>.75*previous_norm):
                cached_linearization = self._local_response(z.reshape(n,columns),
                                                            low.reshape(n,columns),jacobian_step)
                updates_since_refresh = 0
            else:
                updates_since_refresh += 1
            previous_norm = norm
            if self.jacobian=='krylov':
                return cached_linearization
            return cached_linearization@np.eye(z.size)

        iterations = 0

        def checkpoint(_):
            nonlocal iterations
            iterations += 1
            if progress is not None and (iterations==1 or iterations%5==0) and self.best is not None:
                progress(iterations,self.projections,self.best[0])
            if accept is not None and self.best is not None and accept(self.best[2],self.best[3]):
                raise StopIteration

        if accept is not None or progress is not None:
            nonlinear_options['callback'] = checkpoint
        result = least_squares(fun,x0,jac=jac if self.jacobian=='finite' else response,
                               bounds=(low,high),ftol=None,xtol=1.e-11,gtol=1.e-11,
                               max_nfev=max_evaluations,**nonlinear_options)
        _,state,fields,metrics=self.best
        metrics.update(x=state.reshape(n,columns),norm=self.best[0],scipy_status=int(result.status),
                       nfev=result.nfev,njev=result.njev,projections=self.projections,
                       rejected_projections=self.rejected_projections)
        return fields,metrics
