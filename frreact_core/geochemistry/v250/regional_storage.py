"""Transient Darcy relaxation across registered native wet contacts."""
import numpy as np

from . import native_flow_axes
from .connected_storage import ConnectedStorage
from .storage_redistribution import relax
from .water_capacity import NativeStorage
from .water_regions import adjacent


class RegionalStorage(ConnectedStorage):
    """Apply saturated pressure relaxation on a wet-region graph."""

    def __init__(self, settings, engine, volume, bulk, pressure, *, region, source, configuration):
        NativeStorage.__init__(self, settings, engine, volume, bulk, pressure)
        self.base_volume = volume.copy()
        self.reservoir_in = np.zeros(len(engine.components))
        self.reservoir_out = np.zeros_like(self.reservoir_in)
        self.internal_transfer = 0.
        self.relaxation_steps = 0
        self._edge_cache = {}
        self.owners = region.component - 1
        self.component_count = region.component_count
        self.drive = native_flow_axes.index(region.axis)
        ids, classes = source['native_region'], source['native_classes']
        self.geometry = (ids, region.spacing, region.factor, configuration['hydraulics']['viscosity_Pa_s'])
        wet = ids >= 0
        permeability = np.zeros(ids.shape)
        for cid in np.unique(classes[wet]):
            properties = configuration['classes'][str(int(cid))]
            if not properties['transport_active']:
                raise ValueError('Wet storage requires an active hydraulic class')
            permeability[(classes == cid) & wet] = properties['K_m2']
        self.set_native_conductivity(permeability, volume)

    def set_native_conductivity(self, permeability, reference_water):
        ids, spacing, factor, mu = self.geometry
        wet = ids >= 0
        voxel = float(np.prod(spacing))
        if (permeability.shape != ids.shape or not np.array_equal(permeability>0.,wet)
                or not np.isfinite(permeability).all() or reference_water.shape != self.volume.shape
                or np.any(~np.isfinite(reference_water) | (reference_water<=0.))):
            raise ValueError('Updated native pressure conductance must match the registered wet space')
        self.base_volume = reference_water.copy()
        self._edge_cache.clear()
        # Use mapped apertures and nominal regional half-cell resistance.
        left, right, r_left, r_right = [], [], [], []
        for axis, pitch in enumerate(spacing):
            low, high = adjacent(axis)
            a, b = ids[low], ids[high]
            shared = (a >= 0) & (b >= 0) & (a != b)
            coefficient = mu * factor * pitch**2 / (2 * voxel)
            left.append(a[shared])
            right.append(b[shared])
            r_left.append(coefficient / permeability[low][shared])
            r_right.append(coefficient / permeability[high][shared])
        self.a, self.b, self.r_a, self.r_b = map(np.concatenate, (left, right, r_left, r_right))
        if np.any(self.owners[self.a] != self.owners[self.b]):
            raise ValueError('Storage contacts cross disconnected native water components')

        # Wet boundary patches can exchange even with zero steady throughflow.
        faces = np.concatenate([np.take(ids,end,axis=self.drive).ravel() for end in (0,-1)])
        k = np.concatenate([np.take(permeability,end,axis=self.drive).ravel() for end in (0,-1)])
        self.boundary = faces[faces >= 0]
        self.port_conductance = 2 * voxel * k[faces >= 0] / (mu * factor * spacing[self.drive]**2)

    def _edges(self, open_x):
        cached = self._edge_cache.get(open_x)
        if cached is None or cached[0] is not self.volume:
            ratio = (self.volume / self.base_volume)**self.settings['permeability_exponent']
            contacts = 1. / (self.r_a / ratio[self.a] + self.r_b / ratio[self.b])
            ports = self.boundary if open_x else self.boundary[:0]
            edges = self.a, self.b, contacts, ports, self.port_conductance[:len(ports)] * ratio[ports]
            cached = self._edge_cache[open_x] = self.volume, edges
        return cached[1]

    def redistribute_regions(self, concentration, duration_s, reservoir, *, thermal=None, temperature_C=None):
        water = self.solute_water(concentration)
        inventory = concentration * (1000. * self.volume[:, None])
        recipe = None if reservoir is None else reservoir / (reservoir[self.h2o] * self.mw)
        if thermal is not None:
            before_heat = thermal.fluid_energy(concentration, self.volume)
            inventory = np.column_stack((inventory, before_heat))
            if recipe is not None:
                recipe = np.r_[recipe, thermal.bath_energy_per_kg(temperature_C)]
        edges = self._edges(recipe is not None)
        result = relax(self.volume, water, inventory, self.pressure, edges,
                       duration_s=duration_s, bulk_modulus_Pa=self.settings['bulk_modulus_Pa'],
                       pressure_floor_Pa=self.settings['minimum_pressure_Pa'],
                       reference_pressure_Pa=self.ambient, reservoir_pressure_Pa=self.ambient,
                       reservoir_mol_kg=recipe, relative_mass_tolerance=self.settings['relative_mass_tolerance'],
                       newton_iteration_limit=self.settings['newton_iteration_limit'])
        if not np.allclose(result.solute_mol[:, self.h2o] * self.mw, result.water_kg,
                           rtol=2e-10, atol=1e-20):
            raise ValueError('Regional pressure redistribution disagrees with native solvent mass')
        owner = self.owners[edges[3]]
        inward = result.boundary_transfer_kg < 0.
        boundary = result.boundary_components_mol
        amounts = result.solute_mol
        if thermal is not None:
            thermal.exchange_fluid_energy(before_heat, amounts[:, -1],
                -float(boundary[inward, -1].sum()), float(boundary[~inward, -1].sum()), 1)
            boundary, amounts = boundary[:, :-1], amounts[:, :-1]
        incoming = np.zeros((self.component_count, len(self.reservoir_in)))
        outgoing = np.zeros_like(incoming)
        np.add.at(incoming, owner[inward], -boundary[inward])
        np.add.at(outgoing, owner[~inward], boundary[~inward])
        self.pressure = result.pressure_Pa
        self._apply()
        self.reservoir_in += incoming.sum(axis=0)
        self.reservoir_out += outgoing.sum(axis=0)
        self.internal_transfer += float(np.abs(result.internal_transfer_kg).sum())
        self.relaxation_steps += 1
        return amounts / (1000. * self.volume[:, None]), incoming, outgoing

    def component_water(self, regional_mass):
        return np.bincount(self.owners, weights=regional_mass, minlength=self.component_count)
