"""Explicit local water-storage alternatives for reaction-driven pore change.

The independent water reaction source is an amount in kg per voxel.
Dissolved components are absolute amounts after chemistry, before storage
exchange. These closures do not solve internal pressure equilibration.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Storage:
    volume_m3: np.ndarray
    water_kg: np.ndarray
    solute_mol: np.ndarray
    pressure_Pa: np.ndarray
    boundary_water_kg: np.ndarray
    boundary_solute_mol: np.ndarray


def reconcile(old_volume, new_volume, old_water, reaction_water_kg, reacted_moles, *, mode,
              reference_pressure_Pa, bulk_modulus_Pa=None, inlet_mol_m3=None):
    """Apply an explicitly closed compressible or open constant-density update.

    Sign: boundary water and component exchange are positive inward. The
    open reservoir uses the original local density. Outflow takes the local
    post-reaction mixture. Any solute exchange is added on an absolute basis.
    """
    old,new,water,source=np.broadcast_arrays(*map(lambda x:np.asarray(x,float),
                                                  (old_volume,new_volume,old_water,reaction_water_kg)))
    stock=np.asarray(reacted_moles,float)
    if (stock.shape[:-1]!=old.shape or not np.isfinite(stock).all()
            or not np.all(np.isfinite(old)&np.isfinite(new)&np.isfinite(water)&np.isfinite(source)
                          &(old>0)&(new>0)&(water>0)&(water+source>0))):
        raise ValueError('Invalid physical capacity, water mass, or post-reaction solute inventory')
    reacted_water=water+source
    density0=water/old
    pressure=np.broadcast_to(reference_pressure_Pa,old.shape).astype(float,copy=True)
    if not np.all(np.isfinite(pressure)&(pressure>0)):
        raise ValueError('The reference pressures must be positive and finite')
    if mode=='closed_compressible':
        if bulk_modulus_Pa is None or not np.all(np.isfinite(bulk_modulus_Pa)&(np.asarray(bulk_modulus_Pa)>0)):
            raise ValueError('Specify the fluid bulk modulus at the modeled thermodynamic state')
        pressure+=bulk_modulus_Pa*np.log((reacted_water/new)/density0)
        if np.any(pressure<=0):
            raise ValueError('The saturated single-phase closure is outside its pressure domain')
        return Storage(new,reacted_water,stock.copy(),pressure,np.zeros_like(water),np.zeros_like(stock))
    if mode!='open_saturated':
        raise ValueError('Unknown local storage closure')
    if inlet_mol_m3 is None:
        raise ValueError('Open storage needs a declared reservoir composition')
    inlet=np.broadcast_to(np.asarray(inlet_mol_m3,float),stock.shape)
    if not np.isfinite(inlet).all():
        raise ValueError('Invalid reservoir concentration')
    fixed_mass=new*density0
    exchange=fixed_mass-reacted_water
    reservoir_flux=np.maximum(exchange,0.)[...,None]*(inlet/density0[...,None])
    exported_moles=np.maximum(-exchange,0.)[...,None]*(stock/reacted_water[...,None])
    transfer=reservoir_flux-exported_moles
    return Storage(new,fixed_mass,stock+transfer,pressure,exchange,transfer)


class NativeStorage:
    """Evolve the local compressible closure on the live native chemistry state."""
    def __init__(self, settings, engine, volume, bulk, pressure):
        from geochemistry.rc3.fluids import ATM_PA

        self.engine = engine
        self.bulk = bulk
        self.volume = volume.copy()
        self.pressure = np.full(volume.shape,pressure)
        self.ambient = pressure
        self.atm = ATM_PA
        self.settings = settings
        self.h2o = engine.components.index('H2O')
        self.mw = float(np.asarray(engine.rm.GetGfw())[self.h2o])*1e-3
        self.reaction_water = np.zeros_like(volume)

    def _check_pressure(self):
        if np.any(self.pressure<self.settings['minimum_pressure_Pa']):
            raise ValueError('动态储量低于声明的单相液体压力下限')

    def _apply(self):
        phi = self.volume/self.bulk
        if not np.all(np.isfinite(phi)&(phi>0)&(phi<=1.+1e-12)):
            raise ValueError('动态储量需要有效的正孔容')
        self._check_pressure()
        self.engine.check(self.engine.rm.SetPorosity(np.minimum(phi,1.)),'dynamic pore capacity')
        self.engine.check(self.engine.rm.SetPressure(self.pressure/self.atm),'dynamic liquid pressure')

    def solute_water(self, concentration):
        return concentration[:,self.h2o]*(1000.*self.volume)*self.mw

    def set_stage_pressure(self, pressure):
        self.pressure += pressure-self.ambient
        self.ambient = pressure
        self._check_pressure()
        self.engine.check(self.engine.rm.SetPressure(self.pressure/self.atm),'stage dynamic liquid pressure')

    def react(self, concentration, answer, pore):
        transported = self.solute_water(concentration)
        reacted = answer['native_solution_scalars'][:,2]/self.engine.scaling.factor
        if not np.allclose(self.solute_water(answer['c']),reacted,rtol=1e-10,atol=1e-18):
            raise ValueError('Native aqueous and solvent-mass ledgers disagree')
        old = self.volume
        source = reacted-transported
        self.reaction_water += source
        result = reconcile(old,pore,transported,source,answer['c']*(1000.*old[:,None]),
            mode='closed_compressible',reference_pressure_Pa=self.pressure,
            bulk_modulus_Pa=self.settings['bulk_modulus_Pa'])
        self.volume,self.pressure = result.volume_m3,result.pressure_Pa
        self._apply()
        new = self.engine.concentration()
        if not np.allclose(new*(1000.*self.volume[:,None]),result.solute_mol,rtol=2e-10,atol=1e-19):
            raise ValueError('Changing native pore capacity altered absolute solute inventories')
        return new

    def restore(self, state):
        self.volume = state['water_volume_m3']
        self.pressure = state['pressure_Pa']
        self.ambient = float(state['ambient_pressure_Pa'])
        self.reaction_water = state['water_reaction_kg']
        self._apply()

    def snapshot(self, concentration):
        return dict(water_volume_m3=self.volume,water_kg=self.solute_water(concentration),
                    pressure_Pa=self.pressure,ambient_pressure_Pa=self.ambient,
                    water_reaction_kg=self.reaction_water)
