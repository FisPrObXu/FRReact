"""Conservative pressure and solvent redistribution over two water domains."""

from dataclasses import dataclass

import numpy as np

from .interface_domains import SharedMobileLayout
from .liquid_source_closure import close_reaction_source
from .storage_redistribution import advect_mass, equilibrated_bath, pressure_order


@dataclass(frozen=True)
class Closure:
    pressure_Pa: np.ndarray
    solute_mol: np.ndarray
    water_kg: np.ndarray
    film_cells: np.ndarray
    film_ids: np.ndarray
    film_outward_kg: np.ndarray
    connected_outward_kg: np.ndarray
    internal_transfer_kg: np.ndarray
    boundary_components_mol: np.ndarray
    maximum_eos_mass_residual_kg: float
    maximum_water_residual_kg: float
    iterations: int
    mobile_pressure_Pa: np.ndarray
    film_pressure_Pa: np.ndarray
    transported_water_by_pressure_node_kg: np.ndarray
    reacted_water_by_pressure_node_kg: np.ndarray


@dataclass(frozen=True)
class HydraulicStorageMap:
    """Keep each pressure node while several nodes use one mobile composition.

    Mobile water associated with a pressure node is the transport inventory
    before reaction. Its share of the reservoir inventory weights the source
    from the pooled mobile chemistry. Film water always uses its own source.
    """

    mobile_owners: np.ndarray
    film_ids: np.ndarray
    film_nodes: np.ndarray
    initial_mobile_volume_m3: np.ndarray
    final_mobile_volume_m3: np.ndarray
    transported_mobile_water_kg: np.ndarray

    def nodes_for(self, film_ids, film_owners, n_mobile):
        owners = self.mobile_owners
        if (owners.ndim != 1 or owners.dtype.kind not in 'iu'
                or np.any((owners<0)|(owners>=n_mobile))
                or np.any(np.bincount(owners,minlength=n_mobile)==0)
                or self.film_ids.shape!=film_ids.shape or self.film_ids.dtype.kind not in 'iu'
                or len(np.unique(self.film_ids))!=len(film_ids)
                or self.film_nodes.shape!=film_ids.shape or self.film_nodes.dtype.kind not in 'iu'
                or np.any((self.film_nodes<0)|(self.film_nodes>=len(owners)))):
            raise ValueError('Invalid hydraulic pressure-to-mobile map')
        order = np.argsort(self.film_ids)
        if (not np.array_equal(self.film_ids[order],film_ids)
                or not np.array_equal(owners[self.film_nodes[order]],film_owners)):
            raise ValueError('Hydraulic film routes disagree with the persistent film identity')
        for field in (self.initial_mobile_volume_m3,self.final_mobile_volume_m3,self.transported_mobile_water_kg):
            if field.shape!=owners.shape or not np.all(np.isfinite(field)&(field>0.)):
                raise ValueError('Each hydraulic pressure node needs positive volume and transported water')
        return self.film_nodes[order]


def storage_edges(flow, open_boundary, *, face_conductance=None):
    """Use the Darcy model's class contacts and face conductances for storage."""
    internal, boundary = flow.conductance(flow.material.permeability())
    if face_conductance is not None:
        if len(face_conductance) != len(internal) or any(
                np.shape(g) != base.shape or not np.all(np.isfinite(g) & (g >= 0.))
                for g,base in zip(face_conductance,internal,strict=True)):
            raise ValueError('Storage conductance does not cover the registered finite nonnegative faces')
        internal = face_conductance
    conductance = np.concatenate(internal)
    active = conductance > 0.
    a, b = map(np.concatenate, zip(*flow.edges, strict=True))
    ports = np.concatenate(flow.ends) if open_boundary else np.empty(0, dtype=int)
    port_g = np.concatenate(boundary) if open_boundary else np.empty(0)
    return a[active], b[active], conductance[active], ports, port_g


def close(previous, updated, transported, reacted, pressure, edges, *,
          duration_s, settings, bath_pressure_Pa, bath_mol_L, h2o, water_molar_mass_kg, hydraulic_map=None):
    """Share coarse pressure while retaining distinct mobile and film solutes.

    The coarse EOS uses all solvent in the cell. Only the mobile domain has
    connections to other cells and ports. The local film exchanges the water
    required to fill its updated fraction of the coarse pore volume at the
    common density. The mass displacement carries the donor solutes.
    """
    if isinstance(previous,SharedMobileLayout) != isinstance(updated,SharedMobileLayout):
        raise ValueError('Interface storage closure cannot change the film identity model')
    if previous.n_mobile != updated.n_mobile:
        raise ValueError('Interface storage closure cannot change the coarse grid')
    transported, reacted = (np.asarray(x, dtype=float) for x in (transported, reacted))
    pressure = np.asarray(pressure, dtype=float)
    volumes = previous.volume_m3
    pressure_count = previous.n_mobile if hydraulic_map is None else len(hydraulic_map.mobile_owners)
    if (transported.shape != reacted.shape or reacted.ndim != 2 or len(reacted) != len(volumes)
            or pressure.shape != (pressure_count,)
            or not np.isfinite(transported).all() or not np.isfinite(reacted).all()
            or not np.isfinite(water_molar_mass_kg) or water_molar_mass_kg <= 0.):
        raise ValueError('Invalid dissolved or solvent inventory for interface storage')
    n = previous.n_mobile
    film_ids = np.union1d(previous.film_ids,updated.film_ids)
    old_films = np.searchsorted(film_ids,previous.film_ids)
    new_films = np.searchsorted(film_ids,updated.film_ids)
    local_cells = np.full(len(film_ids),-1,dtype=int)
    local_cells[old_films] = previous.cells
    former = local_cells[new_films]
    if np.any((former>=0)&(former!=updated.cells)):
        raise ValueError('An existing film cannot change its mobile reservoir during storage closure')
    local_cells[new_films] = updated.cells
    old_rows,new_rows = n+old_films,n+new_films
    size = n+len(film_ids)

    before = transported[:, h2o] * (1000. * volumes * water_molar_mass_kg)
    inventory = reacted * (1000. * volumes[:, None])
    reacted_water = inventory[:, h2o] * water_molar_mass_kg
    if not np.all((before > 0.) & (reacted_water > 0.)):
        raise ValueError('Interface storage requires positive solvent in old liquid domains')
    if hydraulic_map is None:
        owners = np.arange(n)
        film_nodes = local_cells
        mobile_final_volume = updated.volume_m3[:n]
        storage_before = previous.aggregate(before)
        initial_volume = previous.aggregate(volumes)
        coarse_volume = updated.aggregate(updated.volume_m3)
        coarse_water = previous.aggregate(reacted_water)
    else:
        film_nodes = hydraulic_map.nodes_for(film_ids,local_cells,n)
        owners = hydraulic_map.mobile_owners
        mobile_final_volume = hydraulic_map.final_mobile_volume_m3
        hydraulic_water = hydraulic_map.transported_mobile_water_kg
        for extents,expected,tol in (
            (hydraulic_map.initial_mobile_volume_m3,volumes[:n],3e-13),
            (mobile_final_volume,updated.volume_m3[:n],3e-13),
            (hydraulic_water,before[:n],2e-10)):
            np.testing.assert_allclose(np.bincount(owners,weights=extents,minlength=n),expected,rtol=tol,atol=0.)
        parent_water = np.bincount(owners,weights=hydraulic_water,minlength=n)
        storage_before = hydraulic_water*(before[:n]/parent_water)[owners]
        coarse_water = hydraulic_water*(reacted_water[:n]/parent_water)[owners]
        initial_volume = hydraulic_map.initial_mobile_volume_m3.copy()
        coarse_volume = mobile_final_volume.copy()
        np.add.at(storage_before,film_nodes[old_films],before[n:])
        np.add.at(coarse_water,film_nodes[old_films],reacted_water[n:])
        np.add.at(initial_volume,film_nodes[old_films],volumes[n:])
        np.add.at(coarse_volume,film_nodes[new_films],updated.volume_m3[n:])
    provisional = pressure + settings['bulk_modulus_Pa'] * np.log(
        (coarse_water / coarse_volume) / (storage_before / initial_volume))
    a, b, _, ports, _ = edges
    if len(ports) and (bath_mol_L is None or bath_pressure_Pa is None):
        raise ValueError('Open interface storage needs bath pressure and composition')
    if bath_mol_L is None:
        recipe = None
    else:
        bath = np.asarray(bath_mol_L, dtype=float)
        if bath.shape != (reacted.shape[1],) or not np.isfinite(bath).all() or bath[h2o] <= 0.:
            raise ValueError('Storage bath needs a finite positive-water endmember')
        recipe = bath / (bath[h2o] * water_molar_mass_kg)
    # Only solvent is needed in the coarse solve. Transport the original
    # domain-resolved component columns using the resulting Darcy transfers.
    if duration_s is None:
        if (recipe is None or not np.isfinite(bath_pressure_Pa)
                or bath_pressure_Pa < settings['minimum_pressure_Pa']):
            raise ValueError('Static A0 needs the registered A0 liquid bath and pressure')
        coarse = equilibrated_bath(coarse_volume, coarse_water, coarse_water[:, None], provisional, edges,
            bulk_modulus_Pa=settings['bulk_modulus_Pa'], bath_pressure_Pa=bath_pressure_Pa,
            bath_mol_kg=np.ones(1), relative_mass_tolerance=settings['relative_mass_tolerance'])
        if not np.all(np.isfinite(coarse.pressure_Pa) & (coarse.pressure_Pa >= settings['minimum_pressure_Pa'])):
            raise ValueError('Static A0 pressure closure left the declared saturated liquid state')
    else:
        coarse = close_reaction_source(coarse_volume, coarse_water, coarse_water[:, None], provisional, edges,
            duration_s=duration_s, bulk_modulus_Pa=settings['bulk_modulus_Pa'],
            pressure_floor_Pa=settings['minimum_pressure_Pa'], bath_pressure_Pa=bath_pressure_Pa,
            reservoir_mol_kg=None if recipe is None else np.ones(1),
            relative_mass_tolerance=settings['relative_mass_tolerance'],
            newton_iteration_limit=settings['newton_iteration_limit'])

    initial_water = np.zeros(size)
    initial_water[:n] = reacted_water[:n]
    initial_water[old_rows] = reacted_water[n:]
    target_water = np.zeros(size)
    updated_nodes = film_nodes[new_films]
    target_water[new_rows] = (updated.volume_m3[n:] / coarse_volume[updated_nodes]) * coarse.water_kg[updated_nodes]
    target_water[:n] = np.bincount(owners,weights=coarse.water_kg,minlength=n)
    np.add.at(target_water,updated.cells,-target_water[new_rows])
    film_outward = initial_water[n:] - target_water[n:]

    stock = np.zeros((size, inventory.shape[1]))
    stock[:n], stock[old_rows] = inventory[:n], inventory[n:]
    # Internal pressure transfers within one mobile reservoir carry its
    # identical composition. Across reservoirs retain the original signed paths.
    connected = owners[a]!=owners[b]
    mobile_a, mobile_b = owners[a][connected], owners[b][connected]
    mobile_flux = coarse.internal_transfer_kg[connected]
    ordering = None
    if hydraulic_map is None and coarse.transport_pressure is not None:
        mobile_rank = np.empty(n, dtype=np.intp)
        # Preserve the exact reduced pressures used to compute the transfers.
        mobile_rank[pressure_order(coarse.transport_pressure, coarse.transport_pressure_tail)] = 3 * np.arange(n)
        # Each film is a leaf. Place it on the donor side of its owner.
        film_rank = mobile_rank[local_cells] + np.where(film_outward > 0., 1, -1)
        ordering = np.r_[mobile_rank, film_rank]
    stock, port_stock = advect_mass(stock, initial_water, target_water,
        np.r_[mobile_a,np.arange(n,size)],np.r_[mobile_b,local_cells],
        np.r_[mobile_flux,film_outward], owners[ports],coarse.boundary_transfer_kg,
        np.broadcast_to(recipe, (len(ports), stock.shape[1])) if len(ports) else np.empty((0, stock.shape[1])),
        reduced_pressure=ordering)
    defect = np.abs(stock[:, h2o] * water_molar_mass_kg - target_water)
    if not np.all(defect <= 2e-10 * target_water + 1e-20):
        raise ValueError('Redistributed interface component ledger disagrees with solvent flow')
    retained = np.r_[np.arange(n), new_rows]
    mobile_pressure = np.bincount(owners,weights=coarse.pressure_Pa*mobile_final_volume,minlength=n)/updated.volume_m3[:n]
    return Closure(coarse.pressure_Pa, stock[retained], target_water[retained], local_cells, film_ids, film_outward,
                   coarse.boundary_transfer_kg, coarse.internal_transfer_kg, port_stock,
                   coarse.maximum_eos_mass_residual_kg, float(defect.max()), coarse.iterations,
                   mobile_pressure,coarse.pressure_Pa[updated_nodes],storage_before,coarse_water)
