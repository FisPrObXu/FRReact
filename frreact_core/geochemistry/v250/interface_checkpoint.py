"""Pair a transactional dual-water state with its live PHREEQCRM checkpoint."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geochemistry.rc3.fluids import ATM_PA

from . import finite_phase_model, reaction_partitions
from .class_native_readback import _reactors
from .ct_throats import capacity_digest, check_inventory
from .interface_domains import Layout, SharedMobileLayout
from .interface_routing import MobileRouting
from .runtime_checkpoint import json_bytes


SCHEMA = 'frreact.interface-runtime/1'
SHARED_SCHEMA = 'frreact.interface-runtime/2'


@dataclass(frozen=True)
class State:
    layout: Layout
    concentration_mol_L: np.ndarray
    solvent_kg: np.ndarray
    pressure_Pa: np.ndarray
    class_stock_mol: np.ndarray
    class_pore_m3: np.ndarray
    class_permeability_m2: np.ndarray
    inlet_mol: np.ndarray
    outlet_mol: np.ndarray
    throat_stock_mol: np.ndarray | None = None
    throat_capacity_m3: np.ndarray | None = None
    reaction_exchange_mol: np.ndarray | None = None
    mobile_routing: MobileRouting | None = None

    def fine_layout(self):
        if self.mobile_routing is None:
            return self.layout
        layout = self.layout
        mobile = self.class_pore_m3.sum(axis=1)
        film = layout.volume_m3[layout.n_mobile:]
        mobile[layout.film_ids] -= film
        return Layout(layout.film_ids, layout.area_m2, np.r_[mobile,film], layout.exchange_m3_s)

    def check(self, cells, model):
        layout = self.layout
        shape = (cells, len(model['classes']))
        routed = self.mobile_routing is not None
        if routed != isinstance(layout,SharedMobileLayout) or routed != ('mobile_routing' in model):
            raise ValueError('Accepted water routing and model identity disagree')
        if routed and (self.mobile_routing.identity() != model['mobile_routing']
                       or len(self.mobile_routing.owners) != cells
                       or np.any(layout.film_ids >= cells)
                       or not np.array_equal(layout.cells,self.mobile_routing.owners[layout.film_ids])):
            raise ValueError('Accepted films and mobile reservoirs do not match the model')
        wet = layout.film_ids
        nr = (self.mobile_routing.count if routed else cells) + len(wet)
        components = len(model['components'])
        if (layout.volume_m3.shape != (nr,) or layout.area_m2.shape != wet.shape
                or layout.exchange_m3_s.shape != wet.shape or wet.ndim != 1 or wet.dtype.kind not in 'iu'
                or np.any((wet < 0) | (wet >= cells)) or np.any(np.diff(wet) <= 0)
                or self.concentration_mol_L.shape != (nr, components) or self.solvent_kg.shape != (nr,)
                or self.pressure_Pa.shape != (cells,) or self.class_pore_m3.shape != shape
                or self.class_permeability_m2.shape != shape
                or self.class_stock_mol.shape != (*shape, len(model['phases']))
                or self.inlet_mol.shape != (components,) or self.outlet_mol.shape != (components,)):
            raise ValueError('Dual-water checkpoint does not cover its model axes')
        positive = (layout.volume_m3, layout.area_m2, self.solvent_kg, self.pressure_Pa)
        nonnegative = (layout.exchange_m3_s, self.class_stock_mol, self.class_permeability_m2)
        if (any(not np.all(np.isfinite(a) & (a > 0.)) for a in positive)
                or any(not np.all(np.isfinite(a) & (a >= 0.)) for a in nonnegative)
                or any(not np.isfinite(a).all() for a in (self.concentration_mol_L, self.class_pore_m3,
                                                        self.inlet_mol, self.outlet_mol))):
            raise ValueError('Invalid dual-water checkpoint inventory')
        if routed:
            fine = self.fine_layout()
            if not np.all(fine.volume_m3 > 0.):
                raise ValueError('Routed fine pore volume cannot accommodate its film')
            np.testing.assert_allclose(layout.volume_m3,self.mobile_routing.layout(fine).volume_m3,
                                       rtol=2e-13,atol=1e-28)
        else:
            np.testing.assert_allclose(layout.aggregate(layout.volume_m3), self.class_pore_m3.sum(axis=1),
                                       rtol=2e-13, atol=1e-28)
        h2o = model['components'].index('H2O')
        solvent = self.concentration_mol_L[:, h2o]*1e3*layout.volume_m3*model['water_molar_mass_kg']
        np.testing.assert_allclose(solvent, self.solvent_kg, rtol=2e-10, atol=1e-20)
        throat = model.get('ct_throat')
        if throat is not None:
            target = model['classes'].index(throat['class_id'])
            phases = tuple(model['phases'].index(name) for name in throat['phases'])
            if (not phases or len(set(phases)) != len(phases) or self.throat_stock_mol is None
                    or self.throat_capacity_m3 is None
                    or capacity_digest(self.throat_capacity_m3) != throat['capacity_sha256']):
                raise ValueError('Missing or different CT throat capacity in dual-water checkpoint')
            check_inventory(self.throat_stock_mol, self.throat_capacity_m3, np.asarray(throat['molar_volume_m3']),
                            self.class_stock_mol[:,target,phases], self.class_pore_m3[:,target])
        elif self.throat_stock_mol is not None or self.throat_capacity_m3 is not None:
            raise ValueError('CT throat state has no placement policy in its model')
        if 'fast_exchange' in model:
            if (self.reaction_exchange_mol is None or self.reaction_exchange_mol.shape != (len(wet),components)
                    or not np.isfinite(self.reaction_exchange_mol).all()):
                raise ValueError('Fast exchange predictor must cover the accepted interface cells and components')
        elif self.reaction_exchange_mol is not None:
            raise ValueError('Fast exchange predictor has no policy in its model')

    def rows(self):
        layout = self.layout
        film_positions = {int(cell): i for i, cell in enumerate(layout.film_ids)}
        routing = self.mobile_routing
        if routing is not None:
            _, first = np.unique(routing.owners,return_index=True)
        def liquid(i):
            return [float(layout.volume_m3[i]), float(self.solvent_kg[i]), self.concentration_mol_L[i].tolist()]

        for cell in range(len(self.pressure_Pa)):
            row = dict(cell=cell, pressure_Pa=float(self.pressure_Pa[cell]),
                class_stock_mol=self.class_stock_mol[cell].tolist(), class_pore_m3=self.class_pore_m3[cell].tolist(),
                class_K_m2=self.class_permeability_m2[cell].tolist())
            if routing is None:
                row['mobile'] = liquid(cell)
            else:
                owner = int(routing.owners[cell])
                row['mobile_owner'] = owner
                if first[owner] == cell:
                    row['mobile'] = liquid(owner)
            film = film_positions.get(cell)
            if film is not None:
                row['film'] = liquid(layout.n_mobile+film)
                row['wall'] = [float(layout.area_m2[film]), float(layout.exchange_m3_s[film])]
                if self.reaction_exchange_mol is not None:
                    row['reaction_exchange_mol'] = self.reaction_exchange_mol[film].tolist()
            if self.throat_stock_mol is not None:
                row['throat_stock_mol'] = self.throat_stock_mol[cell].tolist()
                row['throat_capacity_m3'] = float(self.throat_capacity_m3[cell])
            yield row


def apply_capacity(engine, state, temperature_C):
    phi = 1e3 * state.layout.volume_m3 / engine.scaling.bulk_L
    if not np.all(np.isfinite(phi) & (phi > 0.) & (phi <= 1.+1e-12)):
        raise ValueError('Dual-water capacity exceeds the fixed native reactor support')
    pressure = state.pressure_Pa
    layout = state.layout
    if state.mobile_routing is None:
        mobile, film = pressure, pressure[layout.cells]
    else:
        fine_volume = state.fine_layout().volume_m3[:len(pressure)]
        mobile = state.mobile_routing.sum_nodes(pressure*fine_volume)/layout.volume_m3[:layout.n_mobile]
        film = pressure[layout.film_ids]
    engine.SetPorosity(np.minimum(phi, 1.))
    engine.SetPressure(np.r_[mobile,film]/ATM_PA)
    engine.SetTemperature(np.full(engine.n, temperature_C, dtype=float))


def _npz(**arrays):
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def _member_name(member):
    return 'native--'+member.replace('/', '--')+'.gz'


def _check_faces(shape, arrays, accepted_sha256):
    digest = sha256()
    for axis, name in enumerate(('qz','qy','qx')):
        values = arrays[name]
        expected = tuple(n-(d == axis) for d,n in enumerate(shape))
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError('Applied interface face does not match the checkpoint grid')
        digest.update(np.ascontiguousarray(values, dtype='<f8').tobytes())
    if digest.hexdigest() != accepted_sha256:
        raise ValueError('Applied interface face identity differs from the acceptance receipt')


def applied_faces(checkpoint):
    with np.load(BytesIO(checkpoint.read_artifact('applied-faces.npz')), allow_pickle=False) as z:
        arrays = {name:z[name] for name in z.files}
    _check_faces(checkpoint.manifest['shape_zyx'],arrays,
                 checkpoint.manifest['metadata']['checks']['applied_face_sha256'])
    return arrays


def reaction_diagnostics(checkpoint):
    """Read optional accepted native diagnostics from before pressure/storage closure."""
    name = 'pre-storage-reaction.npz'
    if name not in checkpoint.manifest['artifacts']:
        return None
    with np.load(BytesIO(checkpoint.read_artifact(name)),allow_pickle=False) as archived:
        return {key:archived[key] for key in archived.files}


def _compress_native_artifacts(directory):
    members = reaction_partitions.members(directory)

    def compress(member):
        return gzip.compress((directory/member).read_bytes(), compresslevel=3, mtime=0)

    with ThreadPoolExecutor(max_workers=6) as workers:
        return dict(zip(map(_member_name, members), workers.map(compress, members), strict=True))


def save(store, engine, state, *, shape, model, fluid, temperature_C, faces, checks, parent=None,
         pre_storage_reaction=None):
    """Commit only the matching, already closed native and coarse states."""
    state.check(int(np.prod(shape)), model)
    _check_faces(shape,faces,checks['applied_face_sha256'])
    if engine.components != tuple(model['components']) or engine.precision is None:
        raise ValueError('Missing explicit-water native precision for this checkpoint')
    np.testing.assert_allclose(engine.concentration(), state.concentration_mol_L, rtol=1e-11, atol=1e-12)
    precision = np.asarray(engine.precision)
    np.testing.assert_allclose(precision[:, 2]/engine.scaling.factor, state.solvent_kg, rtol=2e-10, atol=1e-20)
    with TemporaryDirectory(prefix='frreact-interface-raw-', dir=store.root.parent) as workspace:
        path = Path(workspace)/'native'
        engine.checkpoint(path)
        artifacts = _compress_native_artifacts(path)
    artifacts.update({'applied-faces.npz':_npz(**faces), 'native-precision.npz':_npz(values=precision)})
    if pre_storage_reaction is not None:
        keys = ('pH','pe','saturation_index','saturation_index_valid')
        selected = {key:np.asarray(pre_storage_reaction[key]) for key in keys}
        rows = len(state.layout.volume_m3)
        names = tuple(pre_storage_reaction.get('saturation_names', ('Anhydrite','Halite')))
        if len(names) != len(set(names)) or not set(names) <= set(model['phases']):
            raise ValueError('Native saturation output contains unidentified mineral names')
        if (any(selected[key].shape!=(rows,) for key in ('pH','pe'))
                or any(selected[key].shape!=(rows,len(names)) for key in ('saturation_index','saturation_index_valid'))
                or selected['saturation_index_valid'].dtype.kind != 'b'):
            raise ValueError('Native reaction diagnostics have different water-domain axes')
        selected['saturation_names'] = np.asarray(names)
        if 'reaction_exchange_mol' in pre_storage_reaction:
            exchange = np.asarray(pre_storage_reaction['reaction_exchange_mol'])
            if (exchange.shape!=(len(state.layout.cells),len(model['components']))
                    or not np.isfinite(exchange).all()):
                raise ValueError('Native reaction exchange differs from the wetted cells or components')
            selected['reaction_exchange_mol'] = exchange
        if 'shared_capacity_price' in pre_storage_reaction:
            price = np.asarray(pre_storage_reaction['shared_capacity_price'])
            constrained = np.flatnonzero(np.any(price > 0., axis=1))
            selected['shared_capacity_cells'] = constrained
            for key in ('shared_capacity_price', 'shared_capacity_target_si', 'shared_capacity_released_m3',
                        'shared_capacity_occupied_m3', 'shared_capacity_remaining_m3'):
                values = np.asarray(pre_storage_reaction[key])
                if len(values) != rows or not np.isfinite(values).all():
                    raise ValueError('Shared capacity diagnostics differ from the native reactor axis')
                selected[key] = values[constrained]
        artifacts['pre-storage-reaction.npz'] = _npz(**selected)
    scope = SCHEMA if state.mobile_routing is None else SHARED_SCHEMA
    metadata = dict(scope=scope, model=model, fluid=fluid, temperature_C=temperature_C, checks=checks,
                    inlet_mol=state.inlet_mol.tolist(), outlet_mol=state.outlet_mol.tolist())
    return store.commit(shape=shape, clock_s=engine.time, metadata=metadata, cells=state.rows(),
                        artifacts=artifacts, parent=parent)


def read(checkpoint, model):
    header = checkpoint.manifest['metadata']
    scope = SHARED_SCHEMA if 'mobile_routing' in model else SCHEMA
    if header.get('scope') != scope or json_bytes(header.get('model')) != json_bytes(model):
        raise ValueError('Dual-water checkpoint belongs to a different model or runtime')
    rows = list(checkpoint.read_cells())
    films = [row for row in rows if 'film' in row]
    cells = np.array([row['cell'] for row in films], dtype=int)
    routing = None
    if scope == SHARED_SCHEMA:
        routing = MobileRouting(np.asarray([row['mobile_owner'] for row in rows]))
        if routing.identity() != model['mobile_routing']:
            raise ValueError('Readback mobile routing does not match its checkpoint')
        _, first = np.unique(routing.owners,return_index=True)
        present = np.flatnonzero(['mobile' in row for row in rows])
        if not np.array_equal(np.sort(first),present):
            raise ValueError('Each reservoir needs exactly one canonical mobile record')
        mobile = [rows[i]['mobile'] for i in first]
    else:
        mobile = [row['mobile'] for row in rows]
    liquids = mobile + [row['film'] for row in films]
    wall = np.array([row['wall'] for row in films], dtype=float).reshape(-1, 2)
    volume, water, concentration = zip(*liquids, strict=True)
    if routing is None:
        layout = Layout(cells, wall[:, 0], np.array(volume), wall[:, 1])
    else:
        layout = SharedMobileLayout(routing.owners[cells],wall[:,0],np.array(volume),wall[:,1],cells)
    throat = {name:np.array([row[name] for row in rows]) for name in ('throat_stock_mol','throat_capacity_m3')
              if 'ct_throat' in model}
    exchange = None
    if 'fast_exchange' in model:
        exchange = np.array([row['reaction_exchange_mol'] for row in films]).reshape(len(films),len(model['components']))
    state = State(layout, np.array(concentration), np.array(water), np.array([row['pressure_Pa'] for row in rows]),
        np.array([row['class_stock_mol'] for row in rows]), np.array([row['class_pore_m3'] for row in rows]),
        np.array([row['class_K_m2'] for row in rows]), np.asarray(header['inlet_mol']), np.asarray(header['outlet_mol']),
        reaction_exchange_mol=exchange, mobile_routing=routing, **throat)
    state.check(checkpoint.cells, model)
    return state


def native_partition_index(checkpoint):
    return json.loads(gzip.decompress(checkpoint.read_artifact(_member_name(reaction_partitions.INDEX))))


def unpack_native(checkpoint, native):
    """Extract the archived native files for a checked owner-specific readback."""
    doc = native_partition_index(checkpoint)
    names = [reaction_partitions.INDEX]
    names.extend(f'rank-{rank:03d}/{name}' for rank in reaction_partitions.worker_ranks(doc)
                 for name in reaction_partitions.WORKER_FILES)
    for member in names:
        target = native/member
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(gzip.decompress(checkpoint.read_artifact(_member_name(member))))
    return doc


def equilibrium_assembly(config, stock, bulk, water):
    """Rebuild rank-dependent deck hashes from the original per-cell inputs."""
    if config['kinetics'] or config['gas_screen']:
        raise ValueError('Owner redistribution is limited to the finite equilibrium dual-water model')

    def identity(start, stop):
        local = config
        if config.get('precipitate') is not None:
            local = config | {'precipitate':config['precipitate'][start:stop]}
        return finite_phase_model.assembly_identity(**local,stock=stock[start:stop],bulk=bulk[start:stop],
                                                     water=water[start:stop])

    return identity


def _verify_rebound_inventory(engine, state, native, readback, config):
    """Check the live rewritten equilibrium amounts against the verified input."""
    engine.checkpoint(readback)
    eq = {phase:i for i,phase in enumerate(config['phases']) if phase in config['equilibrium']}
    for rank,(start,stop) in zip(engine.worker_ranks,engine.ranges,strict=True):
        name = f'rank-{rank:03d}'
        inverse = 1./engine.scaling.factor[start:stop]
        loaded = []
        for root in (native,readback):
            folder = root/name
            meta = json.loads((folder/reaction_partitions.INDEX).read_bytes())
            loaded.append(_reactors(folder/'engine.raw',meta,inverse,eq,{},len(config['phases'])))
        (expected,_),(stock,aqueous) = loaded
        np.testing.assert_allclose(stock,expected,rtol=2e-13,atol=1e-24)
        np.testing.assert_allclose(aqueous[:,1]*inverse,state.solvent_kg[start:stop],rtol=2e-10,atol=1e-20)


def restore(checkpoint, engine, model, *, workflow_directory, redistribute_assembly=None):
    """Reopen the native partitions, then verify the coupled accepted state."""
    state = read(checkpoint, model)
    applied_faces(checkpoint)
    apply_capacity(engine, state, checkpoint.manifest['metadata']['temperature_C'])
    directory = Path(workflow_directory)
    with TemporaryDirectory(prefix='frreact-interface-restore-', dir=directory) as folder:
        native = Path(folder)
        partition = unpack_native(checkpoint,native)
        former_ranges = [(row['start'],row['stop']) for row in partition['shards']]
        changed_owners = redistribute_assembly is not None and (former_ranges != engine.ranges
                         or reaction_partitions.worker_ranks(partition) != engine.worker_ranks)
        if changed_owners:
            redistributed = native/'redistributed'
            reaction_partitions.repartition_equilibrium(native,redistributed,engine.ranges,engine.worker_ranks,
                                                        equilibrium_assembly(*redistribute_assembly))
            work = engine.runtime_report()['workers'] if engine.worker_ranks[0]==0 else None
            reaction_partitions.write_index(redistributed,engine.ranges,time_s=checkpoint.manifest['clock_s'],
                                            components=engine.components,rank_work=work)
            native = redistributed
        with np.load(BytesIO(checkpoint.read_artifact('native-precision.npz')), allow_pickle=False) as z:
            precision = z['values']
        engine.restore(native, solution_precision=precision)
        if changed_owners:
            _verify_rebound_inventory(engine,state,native,Path(folder)/'readback',redistribute_assembly[0])
    if engine.time != checkpoint.manifest['clock_s']:
        raise ValueError('Restored native clock differs from the accepted dual-water clock')
    np.testing.assert_allclose(engine.concentration(), state.concentration_mol_L, rtol=1e-11, atol=1e-12)
    return state
