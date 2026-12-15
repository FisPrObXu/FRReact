"""Validated regional state for the existing v2.5 history executor."""
from copy import copy
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from . import native_flow_axes
from .water_regions import WaterRegions, adjacent


SCHEMA = 'frlbm.regional-chemistry-grid/1'


class RegionalHistory:
    """Read one aqueous reactor per native wet region and preserve dry inventory."""
    def __init__(self, arrays, factor, molar_volumes_m3):
        ids = np.asarray(arrays['native_region'])
        if ids.ndim!=3 or ids.dtype.kind not in 'iu' or (ids < -1).any():
            raise ValueError('Invalid native regional geometry')
        atlas = WaterRegions.from_mask(ids>=0,factor)
        if not (np.array_equal(atlas.native_region,ids)
                and np.array_equal(atlas.region_cell,arrays['regional_cell'])):
            raise ValueError('Region ordering does not match the native six-connected geometry')
        self.shape,self.factor = atlas.coarse_shape,atlas.factor
        self.axis = str(np.asarray(arrays.get('pressure_axis','x')).item())
        drive = native_flow_axes.index(self.axis)
        self.n = atlas.count
        self.water = np.asarray(arrays['regional_water_m3'],float)
        self.bulk = np.asarray(arrays['regional_bulk_m3'],float)
        self.stock = np.asarray(arrays['regional_stock_mol'],float)
        self.inaccessible = np.asarray(arrays['inaccessible_stock_mol'],float)
        self.spacing = np.asarray(arrays['spacing_zyx_m'],float)
        vm = np.asarray(molar_volumes_m3,float)
        if vm.ndim!=1 or np.any(~np.isfinite(vm)|(vm<=0)):
            raise ValueError('Regional minerals require positive finite molar volumes')
        if (self.spacing.shape!=(3,) or np.any(~np.isfinite(self.spacing)|(self.spacing<=0))
                or self.water.shape!=(self.n,) or self.bulk.shape!=(self.n,)
                or self.stock.shape!=(self.n,len(vm))
                or self.inaccessible.shape!=(int(np.prod(self.shape)),len(vm))
                or any(np.any(~np.isfinite(a)|(a<0)) for a in (self.water,self.bulk,self.stock,self.inaccessible))
                or np.any(self.water<=0)):
            raise ValueError('Regional volume and inventory arrays are invalid')
        voxel = float(np.prod(self.spacing))
        self.regional_cell = atlas.region_cell
        wet_bulk = np.bincount(ids[ids>=0],minlength=self.n)*voxel
        dry_bulk = self.factor**3*voxel - atlas.sum_to_cells(wet_bulk).ravel()
        fraction = np.asarray(arrays.get('wall_fraction',0.),float)
        if fraction.shape!=() or not np.isfinite(fraction) or not 0<=float(fraction)<=1:
            raise ValueError('Invalid regional wall accessibility fraction')
        self.wall_fraction = float(fraction)
        geometry = np.asarray(arrays.get('wall_geometry','voxel_at_face_contact'))
        if geometry.shape!=() or str(geometry) not in ('voxel_at_face_contact','centroid_pyramids'):
            raise ValueError('Invalid regional wall accessibility geometry')
        self.wall_geometry = str(geometry)
        dry_porosity = atlas.check_dry_porosity(arrays.get('native_unresolved_porosity',0.))
        blocks = tuple(size for n in self.shape for size in (n,self.factor))
        self.unresolved_pore_capacity = dry_porosity.reshape(blocks).sum(axis=(1,3,5)).ravel()*voxel
        dry_bulk -= self.unresolved_pore_capacity
        if self.wall_fraction:
            _,target,parent,transfer = atlas.wall_volumes(self.spacing,self.wall_fraction,dry_porosity,self.wall_geometry)
            wet_bulk += np.bincount(target,weights=transfer,minlength=self.n)
            dry_bulk -= np.bincount(parent,weights=transfer,minlength=dry_bulk.size)
        if (not np.allclose(self.bulk,wet_bulk,rtol=2e-12,atol=0.)
                or not np.allclose(self.water+self.stock@vm,self.bulk,rtol=2e-12,atol=0.)
                or not np.allclose(self.inaccessible@vm,dry_bulk,rtol=2e-12,atol=voxel*1e-9)):
            raise ValueError('Accessible wet mineral and isolated dry rock do not close the native volume')
        self.total_bulk_m3 = ids.size*voxel
        self.dry_phase_mol = self.inaccessible.sum(axis=0)
        native_components, self.component_count = label(ids>=0,structure=generate_binary_structure(3,1))
        self.component = np.zeros(self.n,dtype=np.int32)
        self.component[ids[ids>=0]] = native_components[ids>=0]
        if not np.array_equal(self.component,arrays['regional_components']):
            raise ValueError('Registered water component IDs do not reproduce the native mask')

        contacts = []
        for axis in range(3):
            low,high = adjacent(axis)
            a,b = ids[low],ids[high]
            shared = (a>=0)&(b>=0)&(a!=b)
            contacts.append(self._key(a[shared],b[shared]))
        contacts = np.unique(np.concatenate(contacts))

        def rate(name, values):
            result = np.asarray(values,float)
            if result.ndim!=1 or np.any(~np.isfinite(result)):
                raise ValueError(f'Invalid {name} rates')
            return result

        def node(values):
            values = np.asarray(values)
            if values.dtype.kind not in 'iu' or np.any((values<0)|(values>=self.n)):
                raise ValueError('Invalid regional transport node')
            return values

        def require_contact(a,b):
            if not np.isin(self._key(a,b),contacts).all():
                raise ValueError('Regional transport contains an edge without a native wet-face contact')

        tail,head = (node(arrays[k]) for k in ('internal_from','internal_to'))
        q = rate('internal',arrays['internal_q_m3_s'])
        if tail.shape!=q.shape or head.shape!=q.shape or np.any(q<=0):
            raise ValueError('Invalid directed regional internal flows')
        require_contact(tail,head)
        ports = node(arrays['boundary_cell'])
        faces = np.asarray(arrays['boundary_face'])
        outward = rate('boundary',arrays['boundary_outward_q_m3_s'])
        if ports.shape!=outward.shape or faces.shape!=outward.shape or not np.isin(faces,[self.axis+'-',self.axis+'+']).all():
            raise ValueError('Invalid regional boundary ports')
        for i,suffix in ((0,'-'),(-1,'+')):
            if not np.isin(ports[faces==self.axis+suffix],np.take(ids,i,axis=drive)).all():
                raise ValueError('Regional port is detached from the registered native boundary')
        self.qin = float(-np.minimum(outward,0.).sum())
        self.qout = float(np.maximum(outward,0.).sum())
        balance = (np.bincount(tail,weights=q,minlength=self.n)
                   - np.bincount(head,weights=q,minlength=self.n)
                   + np.bincount(ports,weights=outward,minlength=self.n))
        self.relative_divergence = float(np.abs(balance).sum())/self.qin if self.qin>0 else float('inf')
        if self.relative_divergence>1e-5:
            raise ValueError('Regional graph failed native volume balance')

        def diffusion(name):
            pairs = node(arrays[name+'_diffusion_endpoints'])
            rates = rate(name,arrays[name+'_diffusion_m3_s'])
            if pairs.shape!=(rates.size,2) or np.any(rates<=0):
                raise ValueError('Invalid regional diffusion and dispersion rates')
            require_contact(pairs[:,0],pairs[:,1])
            return dict(diffusion_endpoints=pairs,diffusion_m3_s=rates)

        self.open = SimpleNamespace(water_m3=self.water,internal_from=tail,internal_to=head,
            internal_q_m3_s=q,boundary_cell=ports,boundary_face=faces,boundary_outward_q_m3_s=outward,
            **diffusion('active'))
        empty = np.empty(0,dtype=np.int64)
        self.closed = SimpleNamespace(water_m3=self.water,internal_from=empty,internal_to=empty,
            internal_q_m3_s=np.empty(0),boundary_cell=empty,boundary_face=np.empty(0,dtype='U2'),
            boundary_outward_q_m3_s=np.empty(0),**diffusion('sealed'))
        self._members = [np.flatnonzero(self.component==i) for i in range(1,self.component_count+1)]
        self._subgraphs = {True:self._partition(self.open),False:self._partition(self.closed)}

    def _partition(self, graph):
        local = np.empty(self.n,dtype=np.int64)
        for members in self._members:
            local[members] = np.arange(len(members))
        owners = self.component[graph.internal_from]
        ports = self.component[graph.boundary_cell]
        wet = self.component[graph.diffusion_endpoints[:,0]]
        result = []
        for i in range(1,self.component_count+1):
            a,b,d = owners==i,ports==i,wet==i
            result.append(SimpleNamespace(internal_from=local[graph.internal_from[a]],
                internal_to=local[graph.internal_to[a]],internal_q_m3_s=graph.internal_q_m3_s[a],
                boundary_cell=local[graph.boundary_cell[b]],boundary_face=graph.boundary_face[b],
                boundary_outward_q_m3_s=graph.boundary_outward_q_m3_s[b],
                diffusion_endpoints=local[graph.diffusion_endpoints[d]],diffusion_m3_s=graph.diffusion_m3_s[d]))
        return result

    def advance(self, concentration, water, recipe, vectors, start, end, duration):
        from geochemistry.v200.frozen_exponential import ExponentialTransport

        if concentration.ndim!=2 or concentration.shape[0]!=self.n or water.shape!=self.water.shape:
            raise ValueError('Expected native chemistry in one row per water region')
        if np.any(~np.isfinite(water)|(water<=0)):
            raise ValueError('Regional transport requires positive per-region liquid capacities')
        dissolved = concentration.copy()
        incoming = np.zeros((self.component_count,concentration.shape[1]))
        outgoing = np.zeros_like(incoming)
        for i,(nodes,frozen) in enumerate(zip(self._members,self._subgraphs[recipe is not None],strict=True)):
            if not (frozen.internal_from.size or frozen.boundary_cell.size or frozen.diffusion_m3_s.size):
                continue
            graph = copy(frozen)
            graph.water_m3 = water[nodes]
            schedule = {face:[dict(start_s=0.,end_s=duration,recipe_id=recipe)]
                      for face in set(graph.boundary_face[graph.boundary_outward_q_m3_s<0])}
            transport = ExponentialTransport(graph,vectors,schedule,duration)
            dissolved[nodes],incoming[i],outgoing[i],_ = transport.advance(concentration[nodes],start,end)
        return dissolved,incoming,outgoing

    def element_inventory(self,c,water,stock,aqueous_map,solid_map):
        aqueous = (c*(1000.*water[:,None]))@aqueous_map
        return self.totals_by_component(aqueous+stock@solid_map)

    def _key(self,a,b):
        return np.minimum(a,b).astype(np.int64)*self.n+np.maximum(a,b)

    def graph(self,water,*,opened):
        actual = np.asarray(water,float)
        if actual.shape!=self.water.shape or np.any(~np.isfinite(actual)|(actual<=0)):
            raise ValueError('Regional transport requires positive per-region liquid capacities')
        graph = copy(self.open if opened else self.closed)
        graph.water_m3 = actual
        return graph

    def totals_by_component(self,amounts):
        amounts = np.asarray(amounts)
        if amounts.ndim!=2 or amounts.shape[0]!=self.n:
            raise ValueError('Expected independent absolute inventory for every regional node')
        totals = np.zeros((self.component_count,amounts.shape[1]))
        np.add.at(totals,self.component-1,amounts)
        return totals


def native_equilibrium(regional, phases, recipes, initial_recipe, equilibrium, *, database_id, threads=1, additional_diagnostics=()):
    """Construct the same finite-inventory PhreeqcRM state on regional nodes."""
    from geochemistry.rc3.reaction import ReactionModule, Scaling

    active = set(equilibrium)
    if not active or not active<=set(phases):
        raise ValueError('Choose an explicit, registered regional equilibrium assemblage')
    initial = [initial_recipe]*regional.n if isinstance(initial_recipe,str) else list(initial_recipe)
    definitions = [{phase:{'reaction_mode':'equilibrium' if phase in active else 'inert'}
                    for j,phase in enumerate(phases) if regional.stock[i,j]>0 or phase in active}
                   for i in range(regional.n)]
    water,bulk = regional.water,regional.bulk
    engine = ReactionModule(database_id,recipes,initial,Scaling.create(bulk,water,bulk/water),phases,
        regional.stock,np.zeros_like(regional.stock),definitions,stock_units=0,component_h2o=True,
        native_solution_scalars=True,diagnostic_native_extra=('-LA("e-")','TC',*additional_diagnostics),
        native_threads=threads,component_basis_phases=phases)
    engine.check(engine.rm.RunString(True,False,False,
        'KNOBS\n -iterations 500\n -diagonal_scale true\n -convergence_tolerance 1e-10\nEND\n'),
        'regional equilibrium numerics')
    return engine