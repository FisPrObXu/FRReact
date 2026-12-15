"""Calibrate coarse discharge while keeping the two transport operators distinct."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from geochemistry.v200.hydraulic_class_solver import solve_fields
from tools.v200.variable_property_network import solve_network
from . import directed_faces, mineral_basis
from .history import _flux_graph

MODES = {'RQ-cal':'project_RQ_cal', 'R1-coarse':'project_R1_coarse'}
FACES = ('qz','qy','qx')
FIXED_DISCHARGE = 'coarse-fixed-discharge'
_DIRECT_CODE = {
    'coarse_feedback.py': 'faa1a135e923f47f59f67dbdf9987bd5d2372d8be58af21026982eba042ecc96',
    'hydraulic_class_solver.py': '516cc3a71651749a583ff778162bc0d18905e0d74aecd905007bb3db4e372014',
    'variable_property_network.py': 'ec6439c1ab47c476baaca2146fceefbcf8c61aa200c62b1658fb632be13b6973',
}


def fixed_discharge_faces(reference_k, reference_liquid, liquid, bulk, spacing,
                          settings, discharge, exponent, *, pressure_ordering=None):
    """Rebuild open-face fractions at the supplied liquid capacity and rescale to Q."""
    if np.any(~np.isfinite(liquid) | (liquid <= 0.) | (liquid > bulk)):
        raise ValueError('Updated liquid capacity is outside the coarse-cell volume')
    permeability = reference_k * (liquid / reference_liquid) ** exponent
    mask = np.ones(bulk.shape, dtype=bool)
    fields = dict(labels=np.zeros(bulk.shape, np.uint8), sample_mask=mask,
                  role_code=mask, assigned_mask=mask, permeability_m2=permeability,
                  porosity_initial=liquid/bulk)
    fallback = None
    if pressure_ordering is None:
        result, proof = solve_fields(fields, spacing, settings)
    else:
        try:
            result, proof = solve_fields(fields, spacing, settings, pressure_ordering=pressure_ordering)
        except (ArithmeticError, RuntimeError, ValueError) as error:
            result, proof = solve_fields(fields, spacing, settings)
            fallback = str(error)
    q = proof['Qin_m3_s']
    if not proof['numerical_checks_passed'] or not np.isfinite(q) or q <= 0.:
        raise ValueError('Updated coarse hydraulic field failed its discharge budget')
    signed = CoarseStageFlow._interior_faces(result)
    axis = settings['axis']
    _, projected_in, _, _ = _flux_graph(liquid, signed, axis=axis)
    scale = discharge/projected_in
    signed = [face*scale for face in signed]
    directed = (signed, [np.maximum(q,0.) for q in signed], [np.maximum(-q,0.) for q in signed])
    digest = sha256()
    for face in signed:
        digest.update(np.asarray(face, dtype='<f8').tobytes())
    return directed, dict(mode=FIXED_DISCHARGE, equivalent_pressure_drop_Pa=settings['delta_p_Pa']*scale,
                          target_discharge_m3_s=discharge, hydraulic_residual=proof['relative_mass_residual'],
                          pressure_ordering=pressure_ordering if fallback is None else None,
                          pressure_ordering_fallback=fallback,
                          signed_face_sha256=digest.hexdigest())



def code_paths():
    return (Path(__file__),Path(solve_fields.__code__.co_filename),Path(solve_network.__code__.co_filename))


def can_read_feedback_code(recorded):
    """Recognize the unchanged direct algorithm used by earlier checkpoints."""
    return recorded == _DIRECT_CODE or recorded == {
        path.name: sha256(path.read_bytes()).hexdigest() for path in code_paths()}


def applied_faces(mode, native, coarse, native_q, reference_coarse_q, updated_coarse_q):
    """Return the faces actually supplied to transport, and both scalar factors."""
    if mode not in MODES:
        raise ValueError('Unknown calibrated coarse feedback mode')
    if not all(np.isfinite(q) and q>0. for q in (native_q,reference_coarse_q,updated_coarse_q)):
        raise ValueError('Native and coarse discharge must be positive to calibrate coarse feedback')
    calibration=native_q/reference_coarse_q
    ratio=updated_coarse_q/reference_coarse_q
    fields=[q*ratio for q in native] if mode=='RQ-cal' else [q*calibration for q in coarse]
    return fields,calibration,ratio


class CoarseStageFlow:
    """Re-solve the common chemical grid at each open event boundary."""

    def __init__(self, source, grid, spec):
        self.spec=spec
        self.phase_volumes=mineral_basis.volumes(mineral_basis.from_source(source))
        self.water=source['water_m3']
        self.bulk=source['bulk_m3']
        self.native=[source[name] for name in FACES]
        self.directed=directed_faces.read_grid(source,grid)
        self.axis=grid['hydraulic'].get('axis','x')
        if spec['hydraulics']['axis']!=self.axis:
            raise ValueError('Coarse feedback must use the native pressure axis')
        _,self.native_q,_,_=_flux_graph(self.water,self.native,axis=self.axis)
        if not np.isclose(self.native_q,grid['hydraulic']['Q_in_m3_s'],rtol=1e-5,atol=0.):
            raise ValueError('Coarse feedback requires its registered native discharge')
        self.spacing=np.asarray(grid['native_coordinates']['spacing'])*grid['factor']
        self.phi0=self.water/self.bulk
        classes=[str(int(key)) for key in source['class_ids']]
        fractions=source['by_class_m3']/self.bulk
        if (set(classes)!=set(spec['class_K_m2']) or fractions.shape!=(len(classes),*self.bulk.shape)
                or np.any(~np.isfinite(fractions) | (fractions<0.))
                or not np.allclose(fractions.sum(axis=0),1.,rtol=1e-12,atol=0.)):
            raise ValueError('Coarse feedback class volumes disagree with the registered grid')
        self.K0=np.exp(np.einsum('i,izyx->zyx',
                        np.log([spec['class_K_m2'][key] for key in classes]),fractions))
        self.mask=np.ones(self.bulk.shape,bool)
        self.labels=np.zeros(self.bulk.shape,dtype=np.uint8)
        self.reference_fields,self.reference_summary=self._solve(self.K0,self.phi0)
        self.reference_faces=self._interior_faces(self.reference_fields)
        self.reference_coarse_q=self.reference_summary['Qin_m3_s']

    def _solve(self, permeability, phi):
        fields=dict(labels=self.labels,sample_mask=self.mask,assigned_mask=self.mask,
                    role_code=self.mask,permeability_m2=permeability,porosity_initial=phi)
        result,summary=solve_fields(fields,self.spacing,self.spec['hydraulics'])
        if not summary['numerical_checks_passed'] or summary['Qin_m3_s']<=0:
            raise ValueError('Coarse hydraulic feedback did not pass the discharge budget')
        return result,summary

    @staticmethod
    def _interior_faces(result):
        return [result['Qz_m3_s'][1:-1,:,:],result['Qy_m3_s'][:,1:-1,:],result['Qx_m3_s'][:,:,1:-1]]

    def update(self, stock):
        raw_phi=1.-(stock@self.phase_volumes).reshape(self.bulk.shape)/self.bulk
        if np.any(~np.isfinite(raw_phi) | (raw_phi<=0.) | (raw_phi>1.+1e-12)):
            raise ValueError('Evolved mineral inventory is outside the positive coarse liquid support')
        phi=np.minimum(raw_phi,1.)
        factor=(phi/self.phi0)**self.spec['permeability_exponent']
        K=self.K0*factor
        solved,report=self._solve(K,phi)
        coarse=self._interior_faces(solved)
        fields,calibration,ratio=applied_faces(self.spec['mode'],self.native,coarse,self.native_q,
            self.reference_coarse_q,report['Qin_m3_s'])
        selected=None
        if self.directed is None:
            graph,qin,qout,residual=_flux_graph(self.water,fields,axis=self.axis)
        else:
            selected=(directed_faces.scale_fields(self.directed,ratio) if self.spec['mode']=='RQ-cal'
                      else (fields,[np.maximum(q,0.) for q in fields],[np.maximum(-q,0.) for q in fields]))
            graph,qin,qout,residual=directed_faces.as_graph(self.water,selected,axis=self.axis)
        expected=self.native_q*ratio
        if not np.isclose(qin,expected,rtol=1e-7,atol=0.):
            raise ValueError('Faces handed to transport do not match the calibrated discharge')
        scaled_reference=self.reference_faces if self.spec['mode']=='R1-coarse' else self.native
        reference_q=self.reference_coarse_q if self.spec['mode']=='R1-coarse' else self.native_q
        change=sum(float(np.abs(a/qin-b/reference_q).sum()) for a,b in zip(fields,scaled_reference,strict=True))
        record=dict(mode=self.spec['mode'],reference_inflow_m3_s=self.native_q,
            uncalibrated_reference_coarse_Q_m3_s=self.reference_coarse_q,
            uncalibrated_updated_coarse_Q_m3_s=report['Qin_m3_s'],
            geometric_mean_calibration=calibration,flux_ratio=ratio,
            inflow_m3_s=qin,outflow_m3_s=qout,internal_abs_divergence_m3_s=residual,
            effective_K_m2=report['effective_K_m2']*calibration,
            normalized_face_l1_change=change,
            relative_permeability_min=float(factor.min()),relative_permeability_max=float(factor.max()),
            pressure_scope='Auxiliary coarse pressure; RQ-cal uses the native face pattern.'
            if self.spec['mode']=='RQ-cal' else 'Computed coarse local pressure and face flux.')
        arrays=dict(zip(FACES,fields,strict=True)) | dict(
            coarse_pressure_Pa=solved['pressure_Pa'],proposed_K_m2=K*calibration)
        if selected is not None:
            arrays.update(directed_faces.separate_fields(selected))
            record['face_transport']='native counterflow scaled with Q' if self.spec['mode']=='RQ-cal' else 'resolved coarse face direction'
        return graph,qin,qout,record,arrays
