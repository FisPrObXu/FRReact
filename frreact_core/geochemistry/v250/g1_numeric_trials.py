"""Read scalar pressure trials and retain their exact native states in memory."""
from contextlib import contextmanager
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Mapping

import numpy as np

from . import charge_policy
from .g1_native_equilibrium import GasEquilibrium
from .g1_transport import MobileBasis


_SOLUTION_OUTPUT=(('total_h','TOTMOLE("H")'),('total_o','TOTMOLE("O")'),
                  ('mass_water','TOT("water")'),('cb','CHARGE_BALANCE'),('mu','MU'))
_SOLUTION_NAMES=frozenset(name for name,_ in _SOLUTION_OUTPUT)


@dataclass(frozen=True)
class PressureTrial:
    group: object
    slot: int
    output: Mapping[str,float]
    scale: float
    mobile: tuple[float,...]


class NumericTrialEquilibrium(GasEquilibrium):
    """Try regular controls on one reactor without materializing unselected RAW states."""

    def __init__(self, database_id, overlay, phases, gases, basis, *, elements, dissolve_only=()):
        elements=tuple(elements)
        if (len(set(elements))!=len(elements) or any(not re.fullmatch('[A-Z][a-z]?',e) or e in ('H','O') for e in elements)):
            raise ValueError('Expected distinct mobile element names excluding H and O')
        extra=(*_SOLUTION_OUTPUT,*((f'total_{e}',f'TOTMOLE("{e}")') for e in elements))
        super().__init__(database_id,overlay,phases,gases,basis,dissolve_only=dissolve_only,extra_output=extra)
        self._group=None
        self._slots=0
        self._resident=None
        self._basis=MobileBasis(elements)
        self.versioned_charge=True

    def _regular_trial(self, inputs):
        self._resident=None
        charge_policy.set_knobs(self,'regular')
        self.small_updates=False
        self._solve_trial(*inputs)
        with self._measure('readback_s'):
            result=self._read_selected()
        if not np.isfinite(list(result.values())).all():
            raise ValueError('Nonfinite numeric equilibrium result')
        self._timing['completed_trials']+=1
        return result

    @contextmanager
    def pressure_trials(self):
        """Keep only the states for the current cell, and release them on failure as well."""
        if self._group is not None:
            raise ValueError('Nested native pressure-trial groups are not supported')
        self._group=object()
        try:
            yield self
        finally:
            with self._measure('native_state_cache_s'):
                for slot in range(self._slots):
                    self.check(self.rm.StateDelete(slot),'release cached pressure trial')
            self._group=None
            self._slots=0
            self._resident=None

    def trial(self, liquid, gas, moles, temperature_c, pressure_pa, *, scale):
        if self._group is None:
            raise ValueError('Pressure trials require a native state scope')
        if not np.isfinite(scale) or scale<=0.:
            raise ValueError('Expected a positive reactor-to-cell scale')
        inputs=(liquid,gas,tuple(map(float,moles)),float(temperature_c),float(pressure_pa))
        output=self._regular_trial(inputs)
        scalars={name:output[name] for name,_ in _SOLUTION_OUTPUT}
        totals={name:output[f'total_{name}'] for name in self._basis.elements}
        if scalars['mass_water']<=0. or scalars['mu']<0. or any(value<0. for value in totals.values()):
            raise ValueError('Invalid numeric aqueous inventory')
        mobile=self._basis.read_parsed(scalars|{'totals':totals},scale)
        with self._measure('native_state_cache_s'):
            self.check(self.rm.StateSave(self._slots),'cache exact native pressure trial')
        trial=PressureTrial(self._group,self._slots,MappingProxyType(output),float(scale),tuple(map(float,mobile)))
        self._slots+=1
        self._resident=trial
        return trial

    def evaluate_state(self, *args, **kwargs):
        self._resident=None
        return super().evaluate_state(*args,**kwargs)

    def materialize(self, trial):
        if trial.group is not self._group:
            raise ValueError('Pressure trial is outside its native state scope')
        if self._resident is not trial:
            with self._measure('native_state_cache_s'):
                self.check(self.rm.StateApply(trial.slot),'restore selected native pressure trial')
            self._timing['materialization_restores']+=1
            self._resident=trial
        with self._measure('readback_s'):
            raw,gas,solution=self._read_snapshot()
        for name,_ in _SOLUTION_OUTPUT:
            if solution[name]!=trial.output[name]:
                raise ValueError(f'Native snapshot scalar {name} differs from the pressure trial')
        actual=self._basis.read_parsed(solution,trial.scale)
        np.testing.assert_allclose(actual,trial.mobile,rtol=2e-13,atol=0.)
        self._timing['materialized_trials']+=1
        output={k:v for k,v in trial.output.items() if k not in _SOLUTION_NAMES and not k.startswith('total_')}
        return raw,gas,output,solution
