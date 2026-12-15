"""Conservative sensible heat on the evolving chemistry grid."""
import math

import numpy as np


CHANNELS = ('through_flow', 'pressure_storage', 'conduction')
DEFAULTS = {
    'initial_temperature_C': 280.,
    'rock_heat_capacity_J_m3_K': 2.3e6,
    'fluid_heat_capacity_J_kg_K': 4180.,
    'conductivity_W_m_K': 2.,
    'conductive_boundary': 'insulated',
    'maximum_split_step_s': .05,
    'conduction_cfl': .45,
}


def normalize(settings):
    """Resolve and validate every effective spatial-heat template parameter."""
    if not isinstance(settings, dict) or set(settings)-set(DEFAULTS):
        raise ValueError('空间传热配置含未知字段')
    result = DEFAULTS | settings
    ranges = {
        'initial_temperature_C': (0., 300.),
        'rock_heat_capacity_J_m3_K': (1.e3, 1.e8),
        'fluid_heat_capacity_J_kg_K': (1.e2, 1.e5),
        'conductivity_W_m_K': (0., 1000.),
        'maximum_split_step_s': (.001, 3600.),
        'conduction_cfl': (.01, .95),
    }
    for name, (lo, hi) in ranges.items():
        value = result[name]
        if type(value) not in (float, int) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'空间传热参数 {name} 应位于 [{lo:g}, {hi:g}]')
        result[name] = float(value)
    if result['conductive_boundary'] not in ('insulated', 'x_baths'):
        raise ValueError('传热边界须为绝热或 x 两端给定温度')
    return result


def conduction_graph(shape, spacing, conductivity):
    """Return shared-face endpoints and conductances on a rectilinear grid."""
    ids = np.arange(math.prod(shape)).reshape(shape)
    size = float(np.prod(spacing))
    a, b, g = [], [], []
    for axis, pitch in enumerate(spacing):
        left = tuple(slice(None, -1) if d == axis else slice(None) for d in range(3))
        right = tuple(slice(1, None) if d == axis else slice(None) for d in range(3))
        a.append(ids[left].ravel())
        b.append(ids[right].ravel())
        g.append(np.full(ids[left].size, conductivity * size / pitch**2))
    return np.concatenate(a), np.concatenate(b), np.concatenate(g)


class HeatState:
    """Balance rock and water sensible heat with local thermal equilibrium."""
    def __init__(self, settings, shape, spacing, bulk, water, concentration, h2o, water_mw):
        self.settings = settings
        self.bulk = bulk
        self.h2o = h2o
        self.water_mw = water_mw
        self.fluid_cp = settings['fluid_heat_capacity_J_kg_K']
        self.rock_cv = settings['rock_heat_capacity_J_m3_K']
        self.left, self.right, self.conductance = conduction_graph(
            shape, spacing, settings['conductivity_W_m_K'])
        self.ports = np.empty(0, dtype=int)
        self.port_conductance = 0.
        if settings['conductive_boundary'] == 'x_baths':
            ids = np.arange(bulk.size).reshape(shape)
            self.ports = np.r_[ids[...,0].ravel(), ids[...,-1].ravel()]
            self.port_conductance = 2*settings['conductivity_W_m_K']*math.prod(spacing)/spacing[-1]**2
        self.conductive_loss = (self._totals(self.left, self.conductance)
                                + self._totals(self.right, self.conductance)
                                + self._totals(self.ports, np.full(self.ports.size, self.port_conductance)))
        self.energy = self.capacity(concentration, water) * (settings['initial_temperature_C']+273.15)
        self.initial_energy = float(self.energy.sum())
        self.exchange = np.zeros((len(CHANNELS), 2))
        self.conduction_steps = 0
        self.transport_windows = 0

    def _totals(self, indices, amounts):
        return np.bincount(indices, weights=amounts, minlength=self.bulk.size)

    def mass(self, concentration, water):
        return concentration[:, self.h2o] * (1000.*water) * self.water_mw

    def capacity(self, concentration, water):
        fluid = self.mass(concentration, water) * self.fluid_cp
        if np.any(~np.isfinite(fluid) | (fluid<=0)) or np.any(water>self.bulk*(1.+1e-12)):
            raise ValueError('Invalid liquid mass or volume in the sensible heat balance')
        return fluid + self.rock_cv*np.maximum(0., self.bulk-water)

    def temperature_K(self, concentration, water):
        temp = self.energy / self.capacity(concentration, water)
        if np.any(~np.isfinite(temp) | (temp<=0)):
            raise ValueError('Sensible heat left the positive temperature domain')
        return temp

    def temperatures_for_chemistry(self, concentration, water):
        temp_C = self.temperature_K(concentration, water) - 273.15
        if temp_C.min() < -1e-10 or temp_C.max() > 300.+1e-10:
            raise ValueError('Calculated thermal field is outside current chemistry limits (0–300 °C)')
        return np.clip(temp_C, 0., 300.)

    def fluid_energy(self, concentration, water):
        return self.fluid_cp*self.mass(concentration, water)*self.temperature_K(concentration, water)

    def bath_energy_per_kg(self, temperature_C):
        return self.fluid_cp*(temperature_C+273.15)

    def transport_recipe(self, recipe, temperature_C):
        return np.r_[recipe, recipe[self.h2o]*self.water_mw*self.bath_energy_per_kg(temperature_C)]

    def exchange_fluid_energy(self, before, after, incoming, outgoing, path):
        self.energy += after-before
        self.exchange[path] += incoming, outgoing
        if path == 0:
            self.transport_windows += 1

    def transport(self, solver, concentration, water, start, end):
        """Advect fluid sensible heat with exactly the tracer's oriented links."""
        liters = 1000.*water
        before = self.fluid_energy(concentration, water)
        advected, incoming, outgoing, steps = solver.advance(
            np.column_stack((concentration, before/liters)), start, end)
        self.exchange_fluid_energy(before, advected[:, -1]*liters, incoming[-1], outgoing[-1], 0)
        return advected[:, :-1], incoming[:-1], outgoing[:-1], steps

    def conduct(self, concentration, water, duration, boundary_temperature_C):
        """Apply local conductive heat fluxes with an explicit stability limit."""
        capacity = self.capacity(concentration,water)
        rate = float(np.max(self.conductive_loss/capacity))
        if rate == 0:
            return
        steps = max(1, math.ceil(duration*rate/self.settings['conduction_cfl']))
        dt = duration/steps
        bath = boundary_temperature_C + 273.15
        for _ in range(steps):
            temp = self.energy/capacity
            power = self.conductance*(temp[self.left]-temp[self.right])
            outward = self.port_conductance*(temp[self.ports]-bath)
            self.energy += dt*(self._totals(self.right,power) - self._totals(self.left,power)
                               - self._totals(self.ports,outward))
            self.exchange[2] += dt*float(np.maximum(-outward,0.).sum()), dt*float(np.maximum(outward,0.).sum())
        self.conduction_steps += steps

    def ledger(self, concentration, water):
        t = self.temperature_K(concentration,water)-273.15
        domain = float(self.energy.sum())
        residual = float(domain-self.initial_energy-self.exchange[:,0].sum()+self.exchange[:,1].sum())
        if abs(residual)>2e-9*max(self.initial_energy, float(self.exchange.sum()), 1e-12):
            raise ValueError('Sensible heat budget exceeded the registered tolerance')
        return dict(initial_energy_J=self.initial_energy, domain_energy_J=domain, residual_J=residual,
                    temperature_min_C=float(t.min()), temperature_max_C=float(t.max()),
                    temperature_capacity_weighted_C=float(np.average(t,weights=self.capacity(concentration,water))),
                    conduction_steps=self.conduction_steps, transport_windows=self.transport_windows,
                    boundary_J={name:dict(in_J=float(pair[0]), out_J=float(pair[1]))
                                for name,pair in zip(CHANNELS,self.exchange,strict=True)})

    def snapshot(self, concentration, water):
        return dict(thermal_energy_J=self.energy, thermal_initial_energy_J=self.initial_energy,
                    thermal_exchange_J=self.exchange, thermal_conduction_steps=self.conduction_steps,
                    thermal_transport_windows=self.transport_windows,
                    thermal_temperature_C=self.temperature_K(concentration,water)-273.15)

    def restore(self, state, concentration, water):
        self.energy = state['thermal_energy_J'].copy()
        self.exchange = state['thermal_exchange_J'].copy()
        self.initial_energy = float(state['thermal_initial_energy_J'])
        self.conduction_steps = int(state['thermal_conduction_steps'])
        self.transport_windows = int(state['thermal_transport_windows'])
        if (self.energy.shape!=self.bulk.shape or self.exchange.shape!=(len(CHANNELS),2)
                or np.any(~np.isfinite(self.exchange) | (self.exchange<0)) or self.initial_energy<=0
                or not np.allclose(self.temperature_K(concentration,water)-273.15,
                                   state['thermal_temperature_C'], rtol=1e-12, atol=1e-10)):
            raise ValueError('Registered heat checkpoint has inconsistent state')