"""Sparse pressure corrections for the native finite-volume reaction residual."""

from collections import deque

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .connected_seal import ConnectedImplicit
from .implicit_reaction_seal import divergence


class HydraulicTangent:
    """Invert an approximate solvent and pressure Jacobian at one native state."""

    def __init__(self, patch, records, metrics, compressibility, *, diffuse=False):
        self.patch = patch
        self.metrics = metrics
        end = [state for _,state in records]
        self.mobile = np.stack([state.mobile for state in end])
        self.liquid = np.array([state.liquid for state in end])
        self.pore = np.array([state.pore for state in end])
        self.gas = np.array([state.gas for state in end])
        self.water = self.mobile[:,0]
        self.density = self.water/self.liquid
        absolute_pressure = patch.p0+metrics['pressure_departure_Pa']
        storage = self.density*(compressibility*self.liquid+self.gas/absolute_pressure)
        self.permeability = patch.permeability*(1.-self.gas/self.pore)**3
        graph = patch.graph
        self.left,self.right = graph.left,graph.right
        l,r = self.left,self.right
        rate = (2.*graph.geometric_m*np.sqrt(self.density[l]*self.density[r])
                /(patch.viscosity*(1./self.permeability[l]+1./self.permeability[r])))
        self.ports = patch.pressure_ports
        exterior = None
        if self.ports is not None:
            nodes = self.ports.nodes
            port_rate = self.ports.geometric_m*self.permeability[nodes]*self.density[nodes]/patch.viscosity
            exterior = np.bincount(nodes,weights=port_rate,minlength=patch.count)
            self.port_weight = patch.interval*port_rate
            self.port_water = metrics['boundary_transport_out'][:,0]
            self.port_fraction = np.where(self.port_water[:,None]>=0.,
                self.mobile[nodes]/self.water[nodes,None],self.ports.incoming_per_kg)
        self.operator = ConnectedImplicit(graph,storage,rate,patch.interval,port_conductance=exterior)
        self.aqueous = None
        if diffuse:
            if self.ports is not None or patch.imposed_throughflow is not None:
                raise ValueError('The diffusion correction requires sealed transport')
            self.aqueous = ConnectedImplicit(graph,self.liquid,patch.molecular_conductance,patch.interval)
        self.current_advective = patch.interval*metrics['advective']
        self.donor = np.where(self.current_advective[:,0]>=0.,l,r)

    def direction(self, residual, *, finite_donor=False):
        """Compute -P^-1 residual, using a fixed upwind branch for Krylov products."""
        patch = self.patch
        raw = residual[:,:-1]*patch.scale
        void = residual[:,-1]*patch.pore_scale*self.pore
        pressure,water_flux = self.operator.solve((self.density*void-raw[:,0])[:,None])
        pressure = pressure[:,0]
        l,r = self.left,self.right
        if finite_donor:
            water = self.current_advective[:,0]+water_flux[:,0]
            donor = np.where(water>=0.,l,r)
            faces = water[:,None]*self.mobile[donor]/self.water[donor,None]-self.current_advective
        else:
            donor = self.donor
            faces = water_flux*self.mobile[donor]/self.water[donor,None]
        transfer = divergence(patch.count,l,r,faces)
        if self.ports is not None:
            nodes = self.ports.nodes
            port_water = self.port_weight*pressure[nodes]
            if finite_donor:
                incoming = self.port_water+port_water
                fraction = np.where(incoming[:,None]>=0.,self.mobile[nodes]/self.water[nodes,None],
                                    self.ports.incoming_per_kg)
                boundary = incoming[:,None]*fraction-self.metrics['boundary_transport_out']
            else:
                boundary = port_water[:,None]*self.port_fraction
            np.add.at(transfer,nodes,boundary)
        pc = (patch.sparse_pressure.coordinate_for_pressure(pressure) if patch.sparse_pressure is not None
              else np.linalg.solve(patch.pressure_map,pressure))
        amount = -raw-transfer
        if self.aqueous is not None:
            # The pore correction changes the liquid volume by -void in
            # the frozen-volume tangent. Include its dilution term when
            # solving the aqueous concentration correction.
            dilution = -(void/self.liquid)[:,None]*self.mobile[:,1:]
            concentration,_ = self.aqueous.linearized(amount[:,1:]-dilution)
            amount[:,1:] = self.liquid[:,None]*concentration+dilution
        return np.column_stack((amount/patch.scale,pc))


def _secant_direction(correction, pairs):
    """Fit a short inverse secant model in the scaled native stage coordinates."""
    changes = np.column_stack([change.ravel() for _,change in pairs])
    correction_norm = np.linalg.norm(correction)
    scale = np.linalg.norm(changes,axis=0)
    if np.any(scale<=np.finfo(float).eps*correction_norm):
        return None
    columns = changes/scale
    gram = columns.T@columns
    gram.flat[::len(pairs)+1] += 1.e-8
    weights = np.linalg.solve(gram,columns.T@correction.ravel())/scale
    extrapolation = sum(weight*(step+change) for weight,(step,change) in zip(weights,pairs,strict=True))
    direction = correction-extrapolation
    if not np.all(np.isfinite(direction)) or np.linalg.norm(direction)>8.*correction_norm:
        return None
    return direction


def solve_projected(patch, initial, compressibility, accept, *, steps=20, progress=None,
                    krylov=False, diffuse=False, secant=False):
    """Run damped pressure/transport corrections, accepting only the native ledger."""
    compressibility = np.asarray(compressibility,float)
    if (compressibility.shape!=(patch.count,) or np.any(~np.isfinite(compressibility)
          | (compressibility<=0.)) or steps<1):
        raise ValueError('Projected balance requires a positive cell compressibility and iteration budget')
    if secant and krylov:
        raise ValueError('Choose either a short secant history or explicit local response derivatives')
    x = np.array(initial,copy=True)
    residual,records,metrics = patch._fields(x)
    value = float(np.linalg.norm(patch.objective_vector(residual)))
    history = [value]
    linear_reports = []
    pairs = deque(maxlen=3)
    previous = None
    secant_attempts = secant_accepted = 0
    tries = 1
    status = 'PROJECTED_LIMIT'
    low = np.full_like(x,-np.inf)
    low[:,0] = -.95*patch.start[:,0]/patch.scale[:,0]
    low[:,4:-1] = -(patch.start[:,4:]+patch.equilibration_element_capacity)/patch.scale[:,4:]
    for iteration in range(steps):
        if accept(records,metrics):
            status = 'ACCEPTED_NATIVE_LEDGER'
            break
        tangent = HydraulicTangent(patch,records,metrics,compressibility,diffuse=diffuse)
        if krylov:
            derivative = patch._local_response(x,low,3.e-5)
            if derivative.shape!=(x.size,x.size):
                raise ValueError('The hydraulic Newton step expects the original square stage residual')
            def right(vector):
                return -tangent.direction(vector.reshape(x.shape)).ravel()
            composed = LinearOperator(derivative.shape,matvec=lambda vector: derivative@right(vector),dtype=float)
            inner = []
            solution,code = gmres(composed,-residual.ravel(),rtol=.03,atol=0.,restart=24,maxiter=4,
                                  callback=inner.append,callback_type='pr_norm')
            linear_reports.append(dict(info=int(code),iterations=len(inner),residuals=[float(v) for v in inner]))
            correction = right(solution).reshape(x.shape)
        else:
            correction = tangent.direction(residual,finite_donor=True)
        accelerated = None
        if secant:
            if previous is not None:
                pairs.append((x-previous[0],correction-previous[1]))
                accelerated = _secant_direction(correction,pairs)
            previous = x,correction
        candidates = [(correction,depth) for depth in range(9)]
        if accelerated is not None:
            candidates.insert(0,(accelerated,0))
        for direction,depth in candidates:
            candidate = x+2.**(-depth)*direction
            if krylov:
                # Keep the numerical trial inside the finite-stock bounds.
                # The native conservation equations still decide acceptance.
                candidate = np.maximum(candidate,low)
            mobile = patch.start+candidate[:,:-1]*patch.scale
            if (np.any(mobile[:,0]<.05*patch.start[:,0])
                or np.any(mobile[:,4:] < -patch.equilibration_element_capacity)):
                continue
            tries += 1
            secant_attempts += int(direction is accelerated)
            try:
                r,f,m = patch._fields(candidate)
            except (ArithmeticError,AssertionError,ValueError):
                patch.rejected_projections += 1
                continue
            trial = float(np.linalg.norm(patch.objective_vector(r)))
            if trial<value or accept(f,m):
                secant_accepted += int(direction is accelerated)
                x,records,metrics,value,residual = candidate,f,m,trial,r
                history.append(value)
                if progress is not None:
                    progress(iteration+1,patch.projections,value)
                break
        else:
            status = 'PROJECTED_NO_DECREASE'
            break
    if accept(records,metrics):
        status = 'ACCEPTED_NATIVE_LEDGER'
    metrics.update(x=x,norm=value,nfev=tries,njev=len(linear_reports),
                   projections=patch.projections,rejected_projections=patch.rejected_projections,
                   projected_status=status,projected_residuals=history,projected_linear_solves=linear_reports)
    if secant:
        metrics.update(projected_secant_attempts=secant_attempts,projected_secant_accepted=secant_accepted)
    return records,metrics
