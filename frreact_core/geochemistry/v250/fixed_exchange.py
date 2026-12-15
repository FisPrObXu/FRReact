"""Symmetric exchange on a shared chemical grid under R0 or RQ flow."""
import numpy as np

from project_results.store import sha256_file
from . import directed_faces


class FixedExchange:
    def __init__(self, reg, grid, source, feedback):
        self.diffusion = feedback.get('diffusion_m2_s', 0.)
        self.dispersivity = feedback.get('dispersivity_m', 0.)
        self.bulk = source['bulk_m3']
        factor = grid['factor']
        self.spacing = [spacing*factor for spacing in grid['native_coordinates']['spacing'][::-1]]
        self.fields = None
        self.native_sha256 = None
        self.flow = grid['hydraulic']['flow_run']
        self.scale = feedback['rq_factor'] if feedback['mode']=='RQ' else 1.
        self.method = grid.get(directed_faces.OPTION,directed_faces.NET)
        if self.dispersivity:
            saved=directed_faces.read_grid(source,grid)
            if saved is None:
                fields,self.native_sha256=self._read_faces(reg,grid,source)
            else:
                fields=saved
                self.native_sha256=grid['hydraulic']['sha256']
            self.fields=directed_faces.scale_fields(fields,self.scale)

    def _read_faces(self, reg, grid, source):
        # Follow the registered upstream artifact, checking both the raw and
        # coarse representations before using the unresolved counterflow.
        from . import history, project_pipeline

        reference = history._read(reg,self.flow,project_pipeline.REVIEW)
        if reference['sha256'] != grid['hydraulic']['sha256']:
            raise ValueError('Fixed dispersion needs the same native field as the registered grid')
        owner = reg.store.run_dir(reg.project_id,self.flow)
        path = project_pipeline.archive_path(reference,'path',owner)
        if sha256_file(path) != reference['sha256']:
            raise ValueError('The native face array pinned for the fixed dispersion changed')
        with np.load(path,allow_pickle=False) as native:
            fields = directed_faces.project(native,self.bulk.shape,grid['factor'])
        net,forward,backward = fields
        for q,positive,negative,key in zip(net,forward,backward,directed_faces.FACE_FIELDS,strict=True):
            archived = source[key]
            if (q.shape != archived.shape or not np.isfinite(archived).all()
                    or np.any(abs(q-archived)>2e-13*(positive+negative)+1e-27)):
                raise ValueError(f'The archived coarse and native {key} faces disagree')
        return fields,reference['sha256']

    def apply(self, graph, water, *, active):
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                return directed_faces.add_symmetric_exchange(
                    graph,water,self.bulk,self.spacing,self.diffusion,self.dispersivity,
                    self.fields if active else None)
        except FloatingPointError as exc:
            raise ValueError('Fixed exchange produced invalid face transfer rates') from exc

    def report(self):
        return dict(diffusion_m2_s=self.diffusion,dispersivity_m=self.dispersivity,
                    molecular_contact='Harmonic coarse water-filled area',
                    advection=('Both native coarse-face directions' if self.method==directed_faces.DIRECTED
                               else 'Existing signed conservative coarse net flux'),
                    mechanical_flow_basis='Gross native flow through each coarse internal face',
                    imposed_flow_factor=self.scale,flow_run=self.flow,native_face_sha256=self.native_sha256,
                    closed_stage='Internal molecular diffusion only among imposed-flow transport terms')
