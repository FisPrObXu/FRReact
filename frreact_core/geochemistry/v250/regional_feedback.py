"""Periodic native masked Darcy feedback for independent water regions."""
import numpy as np

from geochemistry.v200.simulation import registered_input
from . import cadence, history, mineral_basis, regional_pipeline
from .feedback_cycle import NativeFeedback, REPORT, SCENARIO
from .regional_history import RegionalHistory
from .water_regions import WaterRegions, adjacent, split_staggered_faces

ALLOCATION = 'wet-voxel-and-owned-wall-sector-1'
FIELD = 'native/masked_feedback.npz'
GRAPH_ARRAYS = ('internal_from','internal_to','internal_q_m3_s','boundary_cell','boundary_face',
                'boundary_outward_q_m3_s','diffusion_endpoints','diffusion_m3_s')


class RegionalProjection:
    """Keep mineral and mobile volume on the registered native wet/face owners."""

    def __init__(self, source, region, materials, phase_volumes):
        self.atlas = WaterRegions.from_mask(source['native_region'] >= 0, region.factor)
        self.pitch, self.voxel = region.spacing, float(np.prod(region.spacing))
        self.region = region
        self.phase_volumes = phase_volumes
        self.phases = tuple(mineral_basis.from_source(source))
        native = self.atlas.native_region
        self.wet = native >= 0
        self.classes = source['native_classes']
        self.base = regional_pipeline.hydraulic_input({'classes': materials}, self.classes)
        self.dry = source['native_unresolved_porosity']
        storage = np.zeros(self.classes.shape)
        fractions = np.zeros((256, len(phase_volumes)))
        for key, values in materials.items():
            i = int(key)
            storage[(self.classes == i) & self.wet] = values.get('storage_phi', values['phi'])
            fractions[i] = [values['solid_volume_fractions'].get(p, 0.) for p in self.phases]
        self.storage_phi = storage
        voxels = np.flatnonzero(self.wet)
        donors, contact_owners, _, wall = self.atlas.wall_volumes(
            self.pitch, region.wall_fraction, self.dry, region.wall_geometry)
        # These are the same ordered geometric faces used by wall_volumes.
        index = np.arange(native.size).reshape(native.shape)
        hosts = []
        for axis in range(3):
            lower, upper = adjacent(axis)
            for dry, wet in ((lower, upper), (upper, lower)):
                face = (native[dry] < 0) & (native[wet] >= 0)
                hosts.append(index[wet][face])
        attached = np.concatenate(hosts)
        if not np.array_equal(native.ravel()[attached], contact_owners):
            raise ValueError('Cannot trace the wall sectors to their native wet contact')
        active = wall > 0
        self.physical = np.r_[voxels, donors[active]]
        self.attached = np.r_[voxels, attached[active]]
        self.owners = native.ravel()[self.attached]
        self.pore0 = np.r_[storage.ravel()[voxels], np.zeros(active.sum())]
        self.solid0 = np.r_[1. - storage.ravel()[voxels], wall[active] / self.voxel]
        self.fractions = fractions
        self.materials = self.classes.ravel()[self.physical]
        self.initial = region.stock * phase_volumes / self.voxel
        for j in range(len(phase_volumes)):
            np.testing.assert_allclose(self.by_region(self.phase(j)), self.initial[:, j], rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(self.by_region(self.pore0)*self.voxel, region.water, rtol=2e-12, atol=0.)

    def by_region(self, values):
        return np.bincount(self.owners, weights=values, minlength=self.region.n)

    def by_native(self, indices, values):
        shape = self.classes.shape
        return np.bincount(indices, weights=values, minlength=self.classes.size).reshape(shape)

    def phase(self, j):
        return self.solid0 * self.fractions[self.materials, j]

    def project(self, stock, exponent):
        if stock.shape != self.initial.shape or np.any(~np.isfinite(stock) | (stock < 0.)):
            raise ValueError('Invalid projected finite phase inventories')
        ending = stock * self.phase_volumes / self.voxel
        decrease = np.maximum(self.initial - ending, 0.)
        increase = np.maximum(ending - self.initial, 0.)
        dissolved = np.zeros_like(self.pore0)
        removed = np.zeros_like(decrease)
        for j, required in enumerate(decrease.T):
            if np.any(required):
                available = self.phase(j)
                regional = self.by_region(available)
                if np.any(required > regional + 2e-12):
                    raise ValueError(f'{self.phases[j]} dissolution exceeds its original native inventory')
                ratio = np.divide(required, regional, out=np.zeros_like(required), where=regional > 0.)
                allocated = available * ratio[self.owners]
                dissolved += allocated
                removed[:, j] = self.by_region(allocated)
        filled = increase.sum(axis=1)
        open_pore = self.pore0 + dissolved
        available = self.by_region(open_pore)
        if np.any(filled >= available):
            raise ValueError('Regional precipitation exhausted the modeled saturated pore volume')
        deposit_fraction = filled/available
        deposited = open_pore * deposit_fraction[self.owners]
        final_pore = open_pore - deposited
        placed = np.divide(increase * self.by_region(deposited)[:, None], filled[:, None],
                           out=np.zeros_like(increase), where=filled[:, None] > 0.)
        expected = (self.region.bulk - stock@self.phase_volumes)
        projected = self.by_region(final_pore)*self.voxel
        np.testing.assert_allclose(removed, decrease, rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(placed, increase, rtol=2e-12, atol=2e-13)
        np.testing.assert_allclose(projected, expected, rtol=2e-12, atol=2e-26)

        pore = self.dry + self.by_native(self.physical, final_pore)
        attached = self.by_native(self.attached, final_pore)
        if np.any(~np.isfinite(pore) | (pore < -2e-12) | (pore > 1.+2e-12)):
            raise ValueError('Projected geometric porosity is outside a native voxel')
        pore = np.clip(pore, 0., 1.)
        old, new = self.storage_phi[self.wet], pore[self.wet]
        phi = self.base['porosity_initial'].copy()
        ref = phi[self.wet]
        # Preserve both baselines when chemical and hydraulic porosity differ.
        shrink = new < old
        grow = np.divide(new-old,1.-old,out=np.zeros_like(old),where=old<1.)
        phi[self.wet] = np.where(shrink,ref*new/old,ref+(1.-ref)*grow)
        if np.any(phi[self.wet] <= 0.) or np.any(~np.isfinite(phi[self.wet])):
            raise ValueError('An existing wet support closed: changing topology requires a conservative remap')
        k = self.base['permeability_m2'].copy()
        k[self.wet] *= (attached[self.wet]/old)**exponent
        if np.any(~np.isfinite(k[self.wet]) | (k[self.wet] <= 0.)):
            raise ValueError('Invalid updated native permeability')
        fields = dict(geometric_pore_phi=pore, hydraulic_phi=phi, K_m2=k,
                      wet_attached_mobile_voxel=attached, regional_mobile_water_m3=projected,
                      regional_dissolved_voxel=removed, regional_precipitated_voxel=placed)
        return fields, dict(max_region_water_error_m3=float(np.max(np.abs(projected-expected))),
                            dissolved_volume_m3=float(dissolved.sum()*self.voxel),
                            precipitated_volume_m3=float(deposited.sum()*self.voxel))


def _project_graph(projection, native, options):
    axis=projection.region.axis
    if str(np.asarray(native.get('pressure_axis','x')).item())!=axis:
        raise ValueError('Regional feedback field carries a different pressure axis')
    inner,outward=split_staggered_faces(native,projection.wet.shape,axis)
    return projection.atlas.graph(native['hydraulic_phi'], projection.pitch,
        native_faces=inner,native_outward=outward,axis=axis,
        diffusion_m2_s=options['diffusion_m2_s'], dispersivity_m=options['dispersivity_m'])


class MaskedNativeFeedback(NativeFeedback):
    """Re-solve the active native Darcy network and swap the regional flux graph."""

    def __init__(self, reg, run, grid, cfg, source, region):
        from . import project_pipeline as pipeline

        self.reg, self.db, self.project = reg, reg.store, reg.project_id
        self.run, self.grid, self.cfg, self.source = run, grid, cfg, source
        self.period = cadence.validate_period(cfg['feedback']['feedback_interval_s'])
        self.projection = RegionalProjection(source, region, cfg['classes'], mineral_basis.volumes(mineral_basis.from_source(source)))
        description = history._read(reg, grid, 'diagnostics/initial_grid.json')
        self.coordinate = description['native_coordinates']
        self.baseline = description['hydraulic']
        if region.axis!=self.baseline.get('axis','x') or region.axis!=cfg['hydraulics']['axis']:
            raise ValueError('Regional feedback must retain the native inlet and outlet axis')
        self.flow_ref,_ = registered_input(reg,self.baseline['flow_run'],pipeline.REVIEW)
        self.grid_ref,_ = registered_input(reg,grid,'fields/initial_grid.npz')
        self.info = dict(mode='R1-fine',source_kind='regional_archived_darcy',
                         flow_run=self.baseline['flow_run'], effective_K_m2=self.baseline['K_eff_m2'])
        self.fields = (region,None,None)
        self.last_tick = 0
        self.child = None

    def use(self):
        return self.fields[0]

    def apply_storage_conductivity(self, relaxation):
        if relaxation is not None and self.child is not None:
            _,k,reference_water = self.fields
            relaxation.set_native_conductivity(k,reference_water)

    def _read_result(self, child, expected=None):
        row = self.db.read_manifest(self.project,child)
        if (row['scenario_id']!=SCENARIO or row['status']!='COMPLETED'
                or row['parameters'].get('source_run_id')!=self.run
                or (expected and row['parameters'].get('projection_identity')!=expected)):
            raise ValueError('Invalid regional feedback dependency')
        doc = history._read(self.reg,child,REPORT)
        ref,path = registered_input(self.reg,child,FIELD)
        if ref['sha256']!=doc['face_array_sha256']:
            raise ValueError('Regional feedback archived face identity does not match the registered dependency')
        with np.load(path,allow_pickle=False) as native:
            fields,_ = self._projected_state(native,doc['inflow_m3_s'],doc['outflow_m3_s'])
            for item in GRAPH_ARRAYS:
                key='regional_transport_'+item
                if key in native and not np.array_equal(native[key],getattr(fields[0].open,item)):
                    raise ValueError('Archived transport graph differs from the signed native faces')
        return fields,doc

    def _projected_state(self,native,qin,qout):
        g,budget = _project_graph(self.projection,native,self.cfg['chemistry']['regional_transport'])
        if not np.allclose([budget['water_in_m3_s'],budget['water_out_m3_s']],[qin,qout],rtol=1e-10,atol=0.):
            raise ValueError('Projected feedback faces did not conserve native boundary flow')
        source = self.source | dict(internal_from=g.internal_from,internal_to=g.internal_to,
            internal_q_m3_s=g.internal_q_m3_s,boundary_cell=g.boundary_cell,boundary_face=g.boundary_face,
            boundary_outward_q_m3_s=g.boundary_outward_q_m3_s,active_diffusion_endpoints=g.diffusion_endpoints,
            active_diffusion_m3_s=g.diffusion_m3_s)
        updated = RegionalHistory(source,self.projection.region.factor,self.projection.phase_volumes)
        return (updated,native['K_m2'],native['regional_mobile_water_m3']),budget

    def _solve(self,tick,time_s,stock_time_s,digest,stock):
        from . import project_pipeline as pipeline

        hy = self.cfg['hydraulics']
        exponent = self.cfg['feedback']['permeability_exponent']
        code = history.coupling_fingerprints(self.cfg)
        key = pipeline.identity(dict(algorithm=ALLOCATION,stock=digest, grid=self.grid_ref['sha256'],
            baseline=self.flow_ref['sha256'],source=self.run, tick=tick,time_s=time_s,stock_time_s=stock_time_s,
            exponent=exponent,hydraulics=hy,coordinates=self.coordinate,code=code))
        for row in self.db.list_runs(self.project,verify_dependencies=False):
            if (row['scenario_id']==SCENARIO and row['status']=='COMPLETED'
                    and row['parameters'].get('projection_identity')==key):
                child=row['run_id']
                fields,doc=self._read_result(child,key)
                return child,fields,doc
        child=self.db.create_run(self.project,scenario_id=SCENARIO,
            title=f'R1-fine masked Darcy · {time_s:g} s',run_type='flow',status='RUNNING',
            parameters=dict(source_run_id=self.run,source_grid_run_id=self.grid,tick=tick,
                            time_s=time_s,coarse_stock_time_s=stock_time_s,projection_identity=key),
            input_hashes={f'results/{self.grid}/fields/initial_grid.npz':self.grid_ref['sha256'],
                          f'results/{self.baseline["flow_run"]}/{pipeline.REVIEW}':self.flow_ref['sha256']})['run_id']
        try:
            updated,budget=self.projection.project(stock,exponent)
            data=self.projection.base | dict(porosity_initial=updated['hydraulic_phi'],permeability_m2=updated['K_m2'])
            owner=self.db.run_dir(self.project,child)
            solved,meta=regional_pipeline.solve_native(owner/'native'/'petsc',self.cfg,data,self.coordinate)
            if not(meta['numerical_checks_passed'] and meta['Qin_m3_s']>0.
                    and meta['component_count']==self.projection.region.component_count):
                raise ValueError('Updated native masked Darcy failed the registered acceptance gates')
            arrays=updated | {'pressure_gauge_Pa':solved['pressure_Pa']}
            if hy['axis']!='x':
                arrays['pressure_axis']=np.array(hy['axis'])
            arrays.update({f'Q{axis}_m3_s':solved[f'Q{axis}_m3_s'] for axis in 'zyx'})
            fields,flow_budget=self._projected_state(arrays,meta['Qin_m3_s'],meta['Qout_m3_s'])
            arrays.update({'regional_transport_'+name:getattr(fields[0].open,name) for name in GRAPH_ARRAYS})
            path=self.db.run_dir(self.project,child)/FIELD
            path.parent.mkdir(exist_ok=True)
            with path.open('xb') as f:
                np.savez_compressed(f,**arrays)
            artifact=self.db._describe_artifact(self.project,child,path,'native_feedback')
            self.db._commit_artifacts(self.project,child,[artifact])
            self.db.save_field(self.project,child,'input_regional_stock.npy',stock)
            self.db.save_diagnostic(self.project,child,'masked_darcy_solver.json',meta)
            self.db.save_diagnostic(self.project,child,'projection_budget.json',budget | dict(
                algorithm=ALLOCATION,voxel_m3=self.projection.voxel,phase_order=list(self.projection.phases),
                coarse_stock_sha256=digest,permeability_exponent=exponent,
                conductivity='Power of attached mobile pore volume per native wet support, relative to its declared baseline.',
                hydraulic_porosity='Geometric wet-voxel porosity anchored to the declared hydraulic baseline.',
                wet_support='Frozen native wet topology. Subvoxel wall-void changes do not open new Darcy voxel connections.'))
            doc=dict(mode='R1-fine',source_kind='periodic_native_solve',flow_run=child,tick=tick,time_s=time_s,
                     coarse_stock_time_s=stock_time_s,coarse_stock_sha256=digest,
                     effective_K_m2=meta['effective_K_m2'],inflow_m3_s=meta['Qin_m3_s'],
                     outflow_m3_s=meta['Qout_m3_s'],interior_abs_divergence_m3_s=meta['maximum_abs_cell_net_m3_s'],
                     face_array_sha256=artifact['sha256'],face_projection=flow_budget, backend=meta['backend'],
                     native_shape_zyx=meta['shape_zyx'])
            if hy['axis']!='x':
                doc['axis']=hy['axis']
            self.db.save_diagnostic(self.project,child,'native_feedback.json',doc)
            self.db.update_run(self.project,child,status='COMPLETED',scientific_validity={'state':'NUMERICALLY_VERIFIED'})
            return child,fields,doc
        except Exception as error:
            self.db.update_run(self.project,child,status='FAILED',error=str(error))
            raise
