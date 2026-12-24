"""Local native response and conservative face Jacobian for a CT stage."""
import numpy as np
from scipy.sparse.linalg import LinearOperator


class SealedResponse(LinearOperator):
    """Apply the chain rule without evaluating chemistry at remote cells."""

    def __init__(self, patch, end, drop, derivatives, boundary_transport=None):
        self.patch = patch
        self.n, self.channels = patch.start.shape
        self.a, self.b = patch.graph.left, patch.graph.right
        self.derivatives = derivatives
        self.mobile = np.stack([cell.mobile for cell in end])
        self.liquid = np.array([cell.liquid for cell in end])
        self.pore = np.array([cell.pore for cell in end])
        self.gas = np.array([cell.gas for cell in end])
        self.water = self.mobile[:, 0]
        self.concentration = self.mobile/self.liquid[:, None]
        self.mass_fraction = self.mobile/self.water[:, None]
        self.saturation = self.gas/self.pore
        self.pore_ratio = (self.liquid+self.gas)/self.pore
        permeability = patch.permeability*(1.-self.saturation)**3
        a, b = self.a, self.b
        resistance_a, resistance_b = 1./permeability[a], 1./permeability[b]
        resistance = resistance_a+resistance_b
        self.resistance_share = resistance_a/resistance
        rho = self.concentration[:, 0]
        self.darcy = (patch.interval*2.*patch.graph.geometric_m*np.sqrt(rho[a]*rho[b])
                      /(patch.viscosity*resistance))
        self.flow = self.darcy*drop
        self.donor = np.where(self.flow >= 0., a, b)
        self.diffusion = patch.interval*patch.molecular_conductance
        throughflow = patch.imposed_throughflow
        self.imposed = None if throughflow is None else patch.interval*throughflow.operator_m3_s
        self.ports = patch.pressure_ports
        if self.ports is not None:
            nodes = self.ports.nodes
            self.port_darcy = patch.interval*self.ports.geometric_m*permeability[nodes]*rho[nodes]/patch.viscosity
            self.port_flow = boundary_transport[:, 0]
            self.port_exports = self.port_flow >= 0.
            self.port_fraction = np.where(self.port_exports[:, None], self.mass_fraction[nodes],
                                          self.ports.incoming_per_kg)
        dimension = self.n*(self.channels+1)
        augmented = self.channels if patch.inventory_weights is not None else 0
        super().__init__(dtype=np.dtype(float),shape=(dimension+augmented,dimension))

    def _matvec(self, vector):
        x = vector.reshape(self.n,self.channels+1)
        pressure, drop = self.patch.linear_pressure_coordinates(x[:, -1])
        local = np.column_stack((x[:, :-1],pressure/self.patch.p_scale))
        change = np.einsum('nij,nj->ni',self.derivatives,local)
        dm = change[:, :-3]
        dl, dp, dg = change[:, -3:].T
        dc = (dm-self.concentration*dl[:, None])/self.liquid[:, None]
        du = (dm-self.mass_fraction*dm[:, :1])/self.water[:, None]
        dlogrho = dc[:, 0]/self.concentration[:, 0]
        dlogperm = -3.*(dg-self.saturation*dp)/(self.pore*(1.-self.saturation))
        a,b,donor = self.a,self.b,self.donor
        dlogdarcy = (.5*(dlogrho[a]+dlogrho[b])+self.resistance_share*dlogperm[a]
                     +(1.-self.resistance_share)*dlogperm[b])
        dflow = self.darcy*drop+self.flow*dlogdarcy
        face = self.diffusion[:, None]*(dc[a]-dc[b])
        face[:, 0] = 0.
        face += dflow[:, None]*self.mass_fraction[donor]+self.flow[:, None]*du[donor]
        inventory = np.zeros_like(dm)
        np.add.at(inventory,a,face)
        np.add.at(inventory,b,-face)
        if self.ports is not None:
            nodes = self.ports.nodes
            dport = self.port_darcy*pressure[nodes]+self.port_flow*(dlogrho[nodes]+dlogperm[nodes])
            boundary = dport[:, None]*self.port_fraction
            boundary += (self.port_flow*self.port_exports)[:, None]*du[nodes]
            np.add.at(inventory,nodes,boundary)
        if self.imposed is not None:
            inventory += self.imposed@dc
        pore = (dl+dg-self.pore_ratio*dp)/(self.pore*self.patch.pore_scale)
        return self.patch.objective_vector(np.column_stack((x[:,:-1]+inventory/self.patch.scale,pore)))

    def _rmatvec(self, vector):
        weight = vector[:self.shape[1]].reshape(self.n,self.channels+1)
        if self.patch.inventory_weights is not None:
            weight = weight.copy()
            domain = self.patch.inventory_weights.T@vector[self.shape[1]:]
            weight[:,:-1] += self.patch.scale*domain
        a,b,donor = self.a,self.b,self.donor
        inventory = weight[:, :-1]/self.patch.scale
        face = inventory[a]-inventory[b]
        dflow = (face*self.mass_fraction[donor]).sum(axis=1)
        darcy = dflow*self.flow
        du = np.zeros_like(inventory)
        np.add.at(du,donor,face*self.flow[:, None])
        dc = np.zeros_like(inventory)
        solute = self.diffusion[:, None]*face[:, 1:]
        np.add.at(dc[:, 1:],a,solute)
        np.add.at(dc[:, 1:],b,-solute)
        rho = self.concentration[:, 0]
        np.add.at(dc[:, 0],a,.5*darcy/rho[a])
        np.add.at(dc[:, 0],b,.5*darcy/rho[b])
        dlogperm = np.zeros(self.n)
        np.add.at(dlogperm,a,self.resistance_share*darcy)
        np.add.at(dlogperm,b,(1.-self.resistance_share)*darcy)
        port_pressure = np.zeros(self.n)
        if self.ports is not None:
            nodes = self.ports.nodes
            port = inventory[nodes]
            flow_weight = (port*self.port_fraction).sum(axis=1)
            weighted_flow = flow_weight*self.port_flow
            np.add.at(dc[:, 0],nodes,weighted_flow/rho[nodes])
            np.add.at(dlogperm,nodes,weighted_flow)
            np.add.at(du,nodes,port*(self.port_flow*self.port_exports)[:, None])
            np.add.at(port_pressure,nodes,flow_weight*self.port_darcy)
        if self.imposed is not None:
            dc += self.imposed.T@inventory
        dgas = -3.*dlogperm/(self.pore*(1.-self.saturation))
        pore = weight[:, -1]/(self.pore*self.patch.pore_scale)
        dliq = pore-(dc*self.concentration).sum(axis=1)/self.liquid
        dpore = -pore*self.pore_ratio-dgas*self.saturation
        dm = dc/self.liquid[:, None]+du/self.water[:, None]
        dm[:, 0] -= (du*self.mass_fraction).sum(axis=1)/self.water
        local = np.einsum('nij,ni->nj',self.derivatives,
                          np.column_stack((dm,dliq,dpore,dgas+pore)))
        pressure = self.patch.pressure_adjoint(local[:, -1]/self.patch.p_scale+port_pressure,self.darcy*dflow)
        return np.column_stack((weight[:, :-1]+local[:, :-1],pressure)).ravel()
