"""Apply connected storage to the reaction source over the same physical step."""
from dataclasses import replace
from time import perf_counter

import numpy as np

from .connected_storage import ConnectedStorage
from .pending_feed_state import bind_native_solution
from .storage_redistribution import relax


def close_reaction_source(volume_m3, water_kg, stock_mol, provisional_pressure_Pa, edges, *,
                          duration_s, bulk_modulus_Pa, pressure_floor_Pa, bath_pressure_Pa,
                          reservoir_mol_kg, relative_mass_tolerance, newton_iteration_limit):
    """Return a conservative connected liquid state after applying a reaction source.

    The uncoupled EOS pressure is an algebraic anchor. Solve in a translated
    pressure coordinate so that anchor can be below the admissibility floor.
    The original physical floor is required on the returned state.
    """
    raw=np.asarray(provisional_pressure_Pa,dtype=float)
    if not np.isfinite(raw).all() or not raw.size:
        raise ValueError('The reaction source needs finite provisional pressures')
    if not np.isfinite(pressure_floor_Pa) or pressure_floor_Pa<=0.:
        raise ValueError('Define a positive liquid pressure floor')
    if bath_pressure_Pa is None:
        if len(edges[3]):
            raise ValueError('Sealed reaction-source closure cannot have reservoir edges')
        reference=max(pressure_floor_Pa,float(np.median(raw)))
    else:
        if not np.isfinite(bath_pressure_Pa) or bath_pressure_Pa<pressure_floor_Pa:
            raise ValueError('The reservoir must be in the stated liquid pressure domain')
        reference=bath_pressure_Pa
    offset=max(0.,pressure_floor_Pa-float(raw.min()))
    translated=raw+offset
    reference+=offset
    bath=None if bath_pressure_Pa is None else reference
    coordinate_floor=min(float(translated.min()),reference,pressure_floor_Pa+offset)
    response=relax(volume_m3,water_kg,stock_mol,translated,edges,
        duration_s=duration_s,bulk_modulus_Pa=bulk_modulus_Pa,pressure_floor_Pa=coordinate_floor,
        reference_pressure_Pa=reference,reservoir_pressure_Pa=bath,reservoir_mol_kg=reservoir_mol_kg,
        relative_mass_tolerance=relative_mass_tolerance,newton_iteration_limit=newton_iteration_limit)
    pressure=response.pressure_Pa-offset
    if np.any(pressure<pressure_floor_Pa):
        raise ValueError(f'Reaction-source relaxation leaves {np.count_nonzero(pressure<pressure_floor_Pa)} '
                         f'cells below the prescribed liquid pressure floor; minimum {pressure.min():.8g} Pa')
    return replace(response,pressure_Pa=pressure)


class ReactionSourceStorage(ConnectedStorage):
    """Close one connected pressure step after advancing the native reaction source."""

    def react_and_redistribute(self, concentration, answer, pore, duration_s, reservoir,
                               *, pending_path, thermal=None, temperature_C=None, native_update='full_raw'):
        started=perf_counter()
        old=self.volume
        if not np.all(np.isfinite(pore)&(pore>0.)&(pore<=self.bulk*(1.+1e-12))):
            raise ValueError('Reaction source leaves an invalid liquid pore capacity')
        transported=self.solute_water(concentration)
        reacted=answer['native_solution_scalars'][:,2]/self.engine.scaling.factor
        if not np.all(np.isfinite(transported)&(transported>0.)&np.isfinite(reacted)&(reacted>0.)):
            raise ValueError('Reaction source leaves an invalid solvent mass')
        np.testing.assert_allclose(self.solute_water(answer['c']),reacted,rtol=1e-10,atol=1e-18)
        provisional=self.pressure+self.settings['bulk_modulus_Pa']*np.log((reacted/pore)/(transported/old))
        inventory=answer['c']*(1000.*old[:,None])
        recipe=None if reservoir is None else reservoir/(reservoir[self.h2o]*self.mw)
        if thermal is not None:
            heat=thermal.fluid_energy(inventory/(1000.*pore[:,None]),pore)
            inventory=np.column_stack((inventory,heat))
            if recipe is not None:
                recipe=np.r_[recipe,thermal.bath_energy_per_kg(temperature_C)]
        self.volume=pore
        try:
            result=close_reaction_source(pore,reacted,inventory,provisional,self._edges(recipe is not None),
                duration_s=duration_s,bulk_modulus_Pa=self.settings['bulk_modulus_Pa'],
                pressure_floor_Pa=self.settings['minimum_pressure_Pa'],
                bath_pressure_Pa=None if recipe is None else self.ambient,reservoir_mol_kg=recipe,
                relative_mass_tolerance=self.settings['relative_mass_tolerance'],
                newton_iteration_limit=self.settings['newton_iteration_limit'])
        except ValueError:
            self.volume=old
            raise
        np.testing.assert_allclose(result.solute_mol[:,self.h2o]*self.mw,result.water_kg,
                                   rtol=2e-10,atol=1e-20)
        inward=result.boundary_transfer_kg<0.
        incoming=-result.boundary_components_mol[inward].sum(axis=0)
        outgoing=result.boundary_components_mol[~inward].sum(axis=0)
        extensive=result.solute_mol
        if thermal is not None:
            thermal.exchange_fluid_energy(heat,extensive[:,-1],incoming[-1],outgoing[-1],1)
            extensive,incoming,outgoing=extensive[:,:-1],incoming[:-1],outgoing[:-1]
        self.pressure=result.pressure_Pa
        self._apply()
        c=extensive/(1000.*pore[:,None])
        if thermal is not None:
            temperature=thermal.temperatures_for_chemistry(c,pore)
            self.engine.check(self.engine.rm.SetTemperature(temperature),'committed liquid temperature')
        binding=perf_counter()
        precision=bind_native_solution(self.engine,c,pore,pending_path,method=native_update)
        self.reaction_water+=reacted-transported
        self.reservoir_in+=incoming
        self.reservoir_out+=outgoing
        self.internal_transfer+=float(np.abs(result.internal_transfer_kg).sum())
        self.relaxation_steps+=1
        self.last_reaction_storage_timing=dict(result.timing or {},native_binding_s=perf_counter()-binding,
                                              total_wall_s=perf_counter()-started,newton_residual_checks=result.iterations)
        return c,incoming,outgoing,precision
