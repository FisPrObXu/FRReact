"""Matched coarse Darcy experiments for fixed and reaction-updated conductance."""
import numpy as np

from .history import PHASE2, PHI, VM, FIXED_DP, FIXED_MU, _flux_graph

MODES=('coarse_R0','coarse_RQ','coarse_R1')
CLASS_K_M2={1:1.2e-11,2:1e-15*(.10/.153)**3,3:1.2e-11,4:1e-18}


def _solver():
    from importlib.util import spec_from_file_location, module_from_spec

    spec=spec_from_file_location('frlbm_darcy_25',PHASE2/'full_domain/darcy_25.py')
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.DP!=FIXED_DP or module.MU!=FIXED_MU:
        raise ValueError('Coarse and registered benchmark pressure or viscosity differs')
    return module.solve


class StageFlow:
    """Use the same closure and initial pressure field in R0, RQ and R1."""

    def __init__(self,source,cfg,mode):
        if mode not in MODES:
            raise ValueError('Unknown coarse feedback mode')
        self.mode=mode
        self.solve=_solver()
        self.water=source['water_m3']
        self.bulk=source['bulk_m3']
        shape=self.bulk.shape
        if shape!=(25,25,25):
            raise ValueError('The coarse Darcy implementation requires the supported 25³ grid')
        self.dx=cfg['native_coordinates']['spacing'][0]*cfg['factor']
        self.orig_phi=self.water/self.bulk
        # Positive coarse conductivity closure without creating CT-scale geometry.
        classes=source['by_class_m3']/self.bulk
        self.K0=np.exp(np.einsum('i,izyx->zyx',np.log(list(CLASS_K_M2.values())),classes))
        trial=self.solve(self.K0,self.dx)
        target=cfg['hydraulic']['Q_in_m3_s']
        self.reference_multiplier=target/trial['Q']
        self.K0*=self.reference_multiplier
        self.reference=self.solve(self.K0,self.dx)
        self.flow0,self.q0,self.qout0,_=_flux_graph(self.water,self.faces(self.reference))

    @staticmethod
    def faces(output):
        return [output['qz'],output['qy'],output['qx']]

    def update(self,stock):
        phi=1-(stock@(np.array(list(VM.values()))*1e-6)).reshape(self.bulk.shape)/self.bulk
        if not np.all(np.isfinite(phi)) or phi.min()<-1e-10 or phi.max()>1+1e-10:
            raise ValueError('Mineral stock gives nonphysical bulk pore capacity')
        ratio=np.maximum(phi,1e-6)/self.orig_phi
        if self.mode=='coarse_R0':
            k=self.K0
            solved=self.reference
        else:
            k=self.K0*ratio**3
            solved=self.solve(k,self.dx)
        face=self.faces(solved)
        _, true_q, _, _=_flux_graph(self.water,face)
        if self.mode=='coarse_RQ':
            face=[q*true_q/self.q0 for q in self.faces(self.reference)]
        graph,qin,qout,div=_flux_graph(self.water,face)
        face_shape_change=sum(float(np.abs(a/qin-b/self.q0).sum()) for a,b in
                              zip(face,self.faces(self.reference),strict=True))
        record=dict(mode=self.mode,geometric_mean_calibration=self.reference_multiplier,
                    inflow_m3_s=qin,outflow_m3_s=qout,internal_abs_divergence_m3_s=div,
                    normalized_face_l1_change=face_shape_change,
                    reference_inflow_m3_s=self.q0,
                    cell_length_m=self.dx,
                    relative_permeability_min=float((k/self.K0).min()),
                    relative_permeability_max=float((k/self.K0).max()),
                    pressure_scope='Updated coarse Darcy pressure; RQ uses only its total Q for transport.')
        arrays=dict(qz=face[0],qy=face[1],qx=face[2],coarse_pressure_Pa=solved['p'],proposed_K_m2=k)
        return graph,qin,qout,record,arrays
