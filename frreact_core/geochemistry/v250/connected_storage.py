"""Conservative pressure relaxation coupled to the native reaction clock."""
import numpy as np

from .storage_redistribution import conductances, relax
from .water_capacity import NativeStorage



class ConnectedStorage(NativeStorage):
    """Add Darcy pressure relaxation to the local compressible pore update.

    The imposed steady flow uses its own field. This operator handles the
    transient pressure departure from the event's nominal bath pressure.
    """
    def __init__(self, settings, engine, volume, bulk, pressure, *,
                 class_volumes, class_permeability, spacing_zyx_m, viscosity_Pa_s):
        super().__init__(settings, engine, volume, bulk, pressure)
        self.shape = class_volumes.shape[1:]
        fractions = class_volumes.reshape(len(class_permeability), -1)/bulk
        if not np.allclose(fractions.sum(axis=0), 1., rtol=1e-10, atol=1e-12):
            raise ValueError('Pressure relaxation requires a full coarse hydraulic material map')
        self.base_k = np.exp(np.log(class_permeability) @ fractions)
        self.base_volume = volume.copy()
        self.spacing = spacing_zyx_m
        self.viscosity = viscosity_Pa_s
        self.reservoir_in = np.zeros(len(engine.components))
        self.reservoir_out = np.zeros_like(self.reservoir_in)
        self.internal_transfer = 0.
        self.relaxation_steps = 0
        self._edge_cache = {}

    def set_stage_pressure(self, pressure):
        # Closing a bath or changing its pressure does not instantaneously
        # reset pore pressure. The next relaxation supplies the transient.
        self.ambient = pressure

    def _edges(self, open_x):
        cached = self._edge_cache.get(open_x)
        if cached is None or cached[0] is not self.volume:
            conductivity = self.base_k * (self.volume/self.base_volume)**self.settings['permeability_exponent']
            cached = self.volume, conductances(conductivity.reshape(self.shape), self.spacing,
                                               self.viscosity, open_x)
            self._edge_cache[open_x] = cached
        return cached[1]

    def redistribute(self, concentration, duration_s, reservoir, *, thermal=None, temperature_C=None):
        water = self.solute_water(concentration)
        inventory = concentration*(1000.*self.volume[:, None])
        recipe = None if reservoir is None else reservoir/(reservoir[self.h2o]*self.mw)
        if thermal is not None:
            previous_heat = thermal.fluid_energy(concentration,self.volume)
            inventory = np.column_stack((inventory,previous_heat))
            if recipe is not None:
                recipe = np.r_[recipe,thermal.bath_energy_per_kg(temperature_C)]
        result = relax(self.volume, water, inventory, self.pressure, self._edges(recipe is not None),
                       duration_s=duration_s, bulk_modulus_Pa=self.settings['bulk_modulus_Pa'],
                       pressure_floor_Pa=self.settings['minimum_pressure_Pa'],
                       reference_pressure_Pa=self.ambient, reservoir_pressure_Pa=self.ambient,
                       reservoir_mol_kg=recipe, relative_mass_tolerance=self.settings['relative_mass_tolerance'],
                       newton_iteration_limit=self.settings['newton_iteration_limit'])
        if not np.allclose(result.solute_mol[:, self.h2o]*self.mw, result.water_kg,
                           rtol=2e-10, atol=1e-20):
            raise ValueError('Pressure redistribution disagrees with the native solvent mass')
        inward = result.boundary_transfer_kg < 0
        incoming = -result.boundary_components_mol[inward].sum(axis=0)
        outgoing = result.boundary_components_mol[~inward].sum(axis=0)
        self.pressure = result.pressure_Pa
        self._apply()
        extensive = result.solute_mol
        if thermal is not None:
            thermal.exchange_fluid_energy(previous_heat,extensive[:,-1],incoming[-1],outgoing[-1],1)
            extensive,incoming,outgoing = extensive[:,:-1],incoming[:-1],outgoing[:-1]
        self.reservoir_in += incoming
        self.reservoir_out += outgoing
        self.internal_transfer += float(np.abs(result.internal_transfer_kg).sum())
        self.relaxation_steps += 1
        return extensive/(1000.*self.volume[:, None]), incoming, outgoing

    def after_transport(self, previous, concentration):
        # The explicit transport operator draws and displaces solvent at the
        # current capacity. Advection and diffusion can change local density.
        before, after = map(self.solute_water, (previous, concentration))
        if not np.all(np.isfinite(after) & (after > 0)):
            raise ValueError('Transport left non-positive water mass during pressure relaxation')
        self.pressure += self.settings['bulk_modulus_Pa']*np.log(after/before)
        self._apply()

    def snapshot(self, concentration):
        return super().snapshot(concentration) | dict(
            reservoir_in_mol=self.reservoir_in, reservoir_out_mol=self.reservoir_out,
            storage_internal_transfer_kg=self.internal_transfer,
            storage_relaxation_steps=self.relaxation_steps)

    def restore(self, state):
        super().restore(state)
        self.reservoir_in = state['reservoir_in_mol'].copy()
        self.reservoir_out = state['reservoir_out_mol'].copy()
        self.internal_transfer = float(state['storage_internal_transfer_kg'])
        self.relaxation_steps = int(state['storage_relaxation_steps'])