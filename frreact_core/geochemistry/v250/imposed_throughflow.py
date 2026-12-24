"""Frozen CT Darcy advection and mechanical dispersion for implicit stages."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class ImposedThroughflow:
    operator_m3_s: csr_matrix
    source_per_s: np.ndarray
    inlet_nodes: np.ndarray
    inlet_q_m3_s: np.ndarray
    outlet_nodes: np.ndarray
    outlet_q_m3_s: np.ndarray
    composition_per_m3: np.ndarray

    @classmethod
    def from_graph(cls, graph, composition_per_m3):
        """Build the signed finite-volume divergence from both archived streams."""
        inlet = np.asarray(composition_per_m3,float)
        signed_boundary = graph.boundary_outward_q_m3_s
        incoming = signed_boundary<0.
        outgoing = signed_boundary>0.
        inlet_nodes = graph.boundary_cell[incoming]
        outlet_nodes = graph.boundary_cell[outgoing]
        q_in = -signed_boundary[incoming]
        q_out = signed_boundary[outgoing]
        size = len(graph.water_m3)
        source = np.zeros((size,inlet.size))
        np.add.at(source,inlet_nodes,-q_in[:,None]*inlet)
        left,right = graph.internal_from,graph.internal_to
        q = graph.internal_q_m3_s
        a,b = graph.diffusion_endpoints.T
        dispersion = graph.diffusion_m3_s
        rows = np.r_[left,right,outlet_nodes,a,b,a,b]
        columns = np.r_[left,left,outlet_nodes,a,b,b,a]
        values = np.r_[q,-q,q_out,dispersion,dispersion,-dispersion,-dispersion]
        operator = csr_matrix((values,(rows,columns)),shape=(size,size))
        return cls(operator,source,inlet_nodes,q_in,outlet_nodes,q_out,inlet)

    def rates(self, concentration):
        return self.operator_m3_s@concentration+self.source_per_s

    def boundary(self, concentration, seconds):
        incoming = (seconds*self.inlet_q_m3_s)[:,None]*self.composition_per_m3
        outgoing = (seconds*self.outlet_q_m3_s)[:,None]*concentration[self.outlet_nodes]
        return incoming,outgoing
