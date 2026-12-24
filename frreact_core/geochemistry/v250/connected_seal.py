"""Physical volumes and conservative operators for sealed CT water regions."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .sealed_inventory import diffusion_graph, group_totals
from .storage_redistribution import advect_mass
from .water_regions import WaterRegions, adjacent


@dataclass(frozen=True)
class ContactGraph:
    owner: np.ndarray
    fraction: np.ndarray
    kind: np.ndarray
    left: np.ndarray
    right: np.ndarray
    geometric_m: np.ndarray

    @classmethod
    def from_labels(cls, labels, coarse, pitch, *, include_c3, micro_porosity, micro_exchange):
        """Split each imported cell without allowing fictitious cross-fragment links."""
        if not 0. < micro_porosity < 1. or not np.isfinite(pitch) or pitch <= 0:
            raise ValueError('Supply a finite pitch and a declared unresolved pore fraction')
        factor = labels.shape[0]//coarse[0]
        if tuple(n*factor for n in coarse) != labels.shape:
            raise ValueError('The chemical grid must exactly partition the CT labels')
        wet = np.isin(labels, (1,3)) if include_c3 else labels == 1
        regions = WaterRegions.from_mask(wet, factor)
        ids = regions.native_region
        micro = labels == 2
        micro_cell = micro.reshape(tuple(v for dim in coarse for v in (dim,factor))).sum(axis=(1,3,5)).ravel()
        reservoir = np.flatnonzero(micro_cell)
        owner = np.r_[regions.region_cell, reservoir]
        resolved_count = np.bincount(ids[wet],minlength=regions.count)
        weight = np.r_[resolved_count,micro_cell[reservoir]*micro_porosity]
        kind = np.r_[np.ones(regions.count,int),np.full(reservoir.size,2)]
        size = int(np.prod(coarse))
        total = np.bincount(owner,weights=weight,minlength=size)
        absent = np.flatnonzero(total==0)
        owner = np.r_[owner,absent]
        weight = np.r_[weight,np.ones(absent.size)]
        kind = np.r_[kind,np.zeros(absent.size,int)]
        total[absent] = 1.
        fraction = weight/total[owner]
        if micro_exchange:
            res_map = np.full(size,-1,np.int32)
            res_map[reservoir] = regions.count+np.arange(reservoir.size)
            for z in range(labels.shape[0]):
                ids[z][micro[z]] = np.repeat(np.repeat(
                    res_map.reshape(coarse)[z//factor],factor,axis=0),factor,axis=1)[micro[z]]
        left,right,length = [],[],[]
        for axis in range(3):
            a,b = adjacent(axis)
            x,y = ids[a],ids[b]
            keep = (x>=0)&(y>=0)&(x!=y)
            x,y = x[keep],y[keep]
            # Wet faces are measured on CT. Intercell distance is one coarse
            # spacing. Local wall connections span a native voxel.
            distance_in_voxels = np.where(owner[x]==owner[y],1.,factor)
            area_fraction = np.where((kind[x]==2)|(kind[y]==2),micro_porosity,1.)
            left.append(x)
            right.append(y)
            length.append(pitch*area_fraction/distance_in_voxels)
        n = len(owner)
        a,b = map(np.concatenate,(left,right))
        compact = coo_matrix((np.concatenate(length),(np.minimum(a,b),np.maximum(a,b))),
                             shape=(n,n)).tocsr().tocoo()
        return cls(owner,fraction,kind,compact.row,compact.col,compact.data)

    def laplacian(self, conductance):
        return diffusion_graph(len(self.owner),self.left,self.right,conductance)


class ConnectedImplicit:
    """Solve the weighted constant mode from storage before factoring the sparse system."""

    def __init__(self, graph, weight, conductance, seconds, *, port_conductance=None):
        self.graph = graph
        self.weight = np.asarray(weight,float)
        self.transfer = seconds*np.asarray(conductance,float)
        if np.any(~np.isfinite(self.weight)|(self.weight<=0.)):
            raise ValueError('Storage capacities must be positive and finite')
        self.port = (np.zeros_like(self.weight) if port_conductance is None
                     else seconds*np.asarray(port_conductance,float))
        if self.port.shape!=self.weight.shape or np.any(~np.isfinite(self.port)|(self.port<0.)):
            raise ValueError('Invalid pressure port conductance')
        self.diagonal = self.weight+self.port
        lap = graph.laplacian(self.transfer)
        self.count,self.group = connected_components(lap,directed=False)
        self.capacity = np.bincount(self.group,weights=self.diagonal)
        self.closed_group = np.bincount(self.group,weights=self.port)==0.
        self.factor = splu((diags(self.diagonal)+lap).tocsc())

    def _centered(self, rhs):
        center = group_totals(rhs,self.group,self.count)/self.capacity[:,None]
        delta = self.factor.solve(rhs-self.diagonal[:,None]*center[self.group])
        # Open rows include the boundary diagonal. Only sealed components
        # use the exact mass-weighted constant-mode correction.
        mean_error = group_totals(self.diagonal[:,None]*delta,self.group,self.count)/self.capacity[:,None]
        correction = mean_error*self.closed_group[:,None]
        return delta+(center-correction)[self.group],delta

    def linearized(self, rhs):
        """Apply the inverse to a signed direction; provide uncancelled differences."""
        result,delta = self._centered(rhs)
        a,b = self.graph.left,self.graph.right
        return result,delta[a]-delta[b]

    def solve(self, rhs):
        result,drop = self.linearized(rhs)
        a,b = self.graph.left,self.graph.right
        flux = self.transfer[:,None]*drop
        defect = self.diagonal[:,None]*result-rhs
        np.add.at(defect,a,flux)
        np.add.at(defect,b,-flux)
        scale = np.abs(rhs)+self.diagonal[:,None]*np.abs(result)
        np.add.at(scale,a,np.abs(flux))
        np.add.at(scale,b,np.abs(flux))
        if np.max(np.abs(defect)/np.maximum(scale,1e-300))>5e-8:
            raise ValueError('Centered closed transport failed the finite-volume balance')
        return result,flux


def diffuse(graph, liquid, mobile, diffusivity, seconds, substeps, positive_columns):
    """Only solutes diffuse; solvent redistribution uses the Darcy pressure step."""
    active = mobile[:,1:].copy()
    operation = ConnectedImplicit(graph,liquid,diffusivity*graph.geometric_m,seconds/substeps)
    limits = group_totals(np.abs(active),operation.group,operation.count)
    for _ in range(substeps):
        concentration,_ = operation.solve(active)
        updated = liquid[:,None]*concentration
        positive = updated[:,positive_columns]
        totals = group_totals(active[:,positive_columns],operation.group,operation.count)
        if np.any(positive < -2e-13*totals[operation.group]):
            raise ValueError('Centered closed diffusion produced a negative solute')
        positive = np.maximum(positive,0.)
        after = group_totals(positive,operation.group,operation.count)
        updated[:,positive_columns] = positive*np.divide(
            totals,after,out=np.ones_like(after),where=after>0.)[operation.group]
        active = updated
    residual = group_totals(active-mobile[:,1:],operation.group,operation.count)
    if np.any(np.abs(residual)>2e-11*limits+1e-23):
        raise ValueError('Closed diffusion failed its independent component inventory')
    return np.column_stack((mobile[:,0],active)),operation


def pressure_relax(graph, liquid, pore, gas, pressure, amounts, beta, permeability, viscosity, seconds,
                   reference, bounds):
    """Solve sealed local pressure storage on the same explicit native contacts."""
    water = amounts[:,0]
    rho = water/liquid
    stored = rho*(pore-gas)
    capacity = beta*stored+rho*gas/pressure
    a,b = graph.left,graph.right
    k = permeability*(1.-gas/pore)**3
    conductance = 2*graph.geometric_m*np.sqrt(rho[a]*rho[b])/(viscosity*(1/k[a]+1/k[b]))
    solve = ConnectedImplicit(graph,capacity,conductance,seconds)
    departure,flux = solve.solve((water-stored+capacity*(pressure-reference))[:,None])
    pressure_next = departure[:,0]+reference
    if np.any(~np.isfinite(pressure_next)|(pressure_next<bounds[0])|(pressure_next>bounds[1])):
        raise ValueError('CT pressure storage left the tested liquid EOS range')
    flow = flux[:,0]
    delta = np.bincount(b,weights=flow,minlength=len(water))-np.bincount(a,weights=flow,minlength=len(water))
    final = water+delta
    if np.any(final<=0.):
        raise ValueError('CT pressure storage exhausted a regional liquid inventory')
    err = stored+capacity*(pressure_next-pressure)-final
    if np.max(np.abs(err)/water)>2e-9:
        raise ValueError('CT pressure storage failed its water equation')
    boundary = np.empty(0,int)
    solute,_ = advect_mass(amounts,water,final,a,b,flow,boundary,np.empty(0),
                          np.empty((0,amounts.shape[1])))
    return pressure_next,solute,flow
