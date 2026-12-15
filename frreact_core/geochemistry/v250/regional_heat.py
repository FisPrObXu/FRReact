"""Sensible heat on the coarse lithic domain of independent wet reactors."""
import numpy as np

from geochemistry.v200.frozen_exponential import ExponentialTransport
from .spatial_heat import HeatState


class RegionalHeat(HeatState):
    """Share a temperature within each physical heat cell, retaining separate liquid inventories."""

    def __init__(self, settings, region, mineral_volumes, liquid_density, concentration, h2o, water_mw):
        self.cell = region.regional_cell
        self.ncells = int(np.prod(region.shape))
        self.shape = region.shape
        self.pitch = region.spacing*region.factor
        self.region_bulk = region.bulk
        self.immobile_liquid = region.unresolved_pore_capacity
        self.liquid_density = liquid_density
        # The spatial cells keep the same thermal faces. Their heat capacity
        # follows the registered wet/solid ownership, including wall transfers.
        dry_solid = region.inaccessible @ mineral_volumes
        bulk = self._to_cells(region.bulk) + dry_solid + self.immobile_liquid
        if np.any(~np.isfinite(bulk) | (bulk<=0.)) or not np.isclose(
                bulk.sum(), region.total_bulk_m3, rtol=2e-12, atol=0.):
            raise ValueError('Regional thermal capacities must reconcile with the registered native domain')
        super().__init__(settings, self.shape, self.pitch, bulk, region.water,
                         concentration, h2o, water_mw)

    def _to_cells(self, amount):
        return np.bincount(self.cell, weights=amount, minlength=self.ncells)

    def capacity(self, concentration, water):
        masses = self.mass(concentration, water)
        if (np.any(~np.isfinite(masses) | (masses<=0.)) or
                np.any(~np.isfinite(water) | (water<=0.) | (water>self.region_bulk*(1.+1e-12)))):
            raise ValueError('Regional sensible heat needs a valid mobile liquid capacity')
        solid = self.bulk-self._to_cells(water)-self.immobile_liquid
        if np.any(solid < -self.bulk*1e-12):
            raise ValueError('Mobile liquid exceeds its registered thermal support')
        return (self.fluid_cp*(self._to_cells(masses)+self.liquid_density*self.immobile_liquid)
                + self.rock_cv*np.maximum(solid, 0.))

    def temperatures_for_chemistry(self, concentration, water):
        return super().temperatures_for_chemistry(concentration, water)[self.cell]

    def fluid_energy(self, concentration, water):
        return self.fluid_cp*self.mass(concentration, water)*self.temperature_K(concentration, water)[self.cell]

    def exchange_fluid_energy(self, before, after, incoming, outgoing, path):
        super().exchange_fluid_energy(self._to_cells(before), self._to_cells(after), incoming, outgoing, path)

    def advect(self, region, concentration, water, feed_vector, bath_C, left, right, duration):
        """Transport sensible energy with native Darcy advection; conduct heat separately."""
        graph = region.graph(water, opened=True)
        graph.diffusion_endpoints = np.empty((0, 2), dtype=np.int64)
        graph.diffusion_m3_s = np.empty(0)
        recipe = self.transport_recipe(feed_vector, bath_C)[-1:]
        schedule = {face: [dict(start_s=0., end_s=duration, recipe_id='energy')]
                    for face in set(graph.boundary_face[graph.boundary_outward_q_m3_s < 0.])}
        solver = ExponentialTransport(graph, {'energy':recipe}, schedule, duration)
        liters = 1000.*water
        before = self.fluid_energy(concentration, water)
        value, incoming, outgoing, _ = solver.advance((before/liters)[:, None], left, right)
        self.exchange_fluid_energy(before, value[:, 0]*liters, incoming[0], outgoing[0], 0)

    def snapshot(self, concentration, water):
        state = super().snapshot(concentration, water)
        return state | dict(thermal_shape_zyx=np.asarray(self.shape), thermal_spacing_zyx_m=self.pitch,
                            thermal_region_cell=self.cell, thermal_capacity_J_K=self.capacity(concentration, water))

    def restore(self, state, concentration, water):
        if not (np.array_equal(state['thermal_shape_zyx'], self.shape) and
                np.array_equal(state['thermal_spacing_zyx_m'], self.pitch) and
                np.array_equal(state['thermal_region_cell'], self.cell)):
            raise ValueError('Registered regional thermal coordinates have changed')
        super().restore(state, concentration, water)
        if not np.allclose(state['thermal_capacity_J_K'], self.capacity(concentration, water), rtol=2e-12, atol=0.):
            raise ValueError('Registered regional thermal capacity disagrees with restored liquid and rock')
