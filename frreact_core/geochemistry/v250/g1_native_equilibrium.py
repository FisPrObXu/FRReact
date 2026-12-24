"""Evaluate a finite liquid, mineral and local gas state in PhreeqcRM."""
from collections import Counter
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from geochemistry.rc3.fluids import ATM_PA, database
from geochemistry.rc3.database_input import phreeqc_database
from geochemistry.rc3.raw_totals import normalize_native_input
from geochemistry.v200.aqueous_preparation import raw_state


_HEADER = re.compile(r'(?m)^[ \t]*([A-Z_]+_RAW)[ \t]+(-?\d+)[^\r\n]*\n')
_GAS = re.compile(r'\A(GAS_PHASE(?:_RAW)?)[ \t]+\d+[^\r\n]*')
_GAS_RAW_TEMPERATURE = re.compile(r'(?m)^  -temperature[ \t]+[^\r\n]+')
_GAS_COLUMNS = ('gas_pressure_atm', 'gas_molar_volume_L')
_OUTPUT = ('TC', 'PRESSURE', '-LA("H+")', '-LA("e-")', 'GAS_P', 'GAS_VM')
_CONTROLS = 'KNOBS\n -diagonal_scale true\n -convergence_tolerance 1e-13\n'


TEMPERATURE_MODES = ('isothermal', 'frozen-feed')


def prescribed_temperatures(events, initial_c, feed_temperatures, mode):
    if mode not in TEMPERATURE_MODES:
        raise ValueError(f'Unknown G1 temperature mode: {mode}')
    stage_c={}
    current_c=initial_c
    for label, feed in events:
        if mode=='frozen-feed' and feed is not None:
            current_c=feed_temperatures[feed]
        stage_c[label]=current_c
    return dict(mode=mode,initial_C=initial_c,by_stage_C=stage_c)


def gas_at_temperature(gas, temperature_c):
    # Raw checkpoints store Kelvin, while the GAS_PHASE input uses Celsius.
    if not gas.startswith('GAS_PHASE_RAW '):
        return gas
    text,count=_GAS_RAW_TEMPERATURE.subn(f'  -temperature {temperature_c+273.15:.17g}',gas)
    if count!=1:
        raise ValueError('Expected one temperature in the retained native gas state')
    return text


def parsed_solution(body):
    state=raw_state(body)
    del state['activities'],state['gammas']
    return state


def snapshot_blocks(text):
    """Yield each native record's type, reactor identifier and payload."""
    headers = list(_HEADER.finditer(text))
    for i, header in enumerate(headers):
        stop = headers[i+1].start() if i+1<len(headers) else len(text)
        yield header[1],header[2],text[header.end():stop]


def unpack_snapshot(records):
    """Read the liquid and gas payloads from records for a single reactor."""
    body = records['SOLUTION_RAW']
    # PhreeqcRM indents the block four columns more than IPhreeqc.
    body = ''.join(line[4:] if line.startswith('    ') else line for line in body.splitlines(keepends=True))
    solution=parsed_solution(body)
    gas = records.get('GAS_PHASE_RAW')
    if gas is not None:
        gas = 'GAS_PHASE_RAW 2\n'+''.join(line[4:] if line.startswith('    ') else line
                                       for line in gas.splitlines(keepends=True))
    return body,gas or '',solution


def parse_snapshot(text, *, include_solution=False):
    records = {}
    for name,cell,body in snapshot_blocks(text):
        if cell!='0' or name in records:
            raise ValueError('Expected one cell in the native G1 snapshot')
        records[name]=body
    state=unpack_snapshot(records)
    return state if include_solution else state[:2]


class GasEquilibrium(AbstractContextManager):
    """Keep the database loaded and replace the entire finite state per trial."""

    def __init__(self, database_id, overlay, phases, gases, basis, *, dissolve_only=(), reactors=1, extra_output=()):
        import phreeqcrm

        self.phases = tuple(phases)
        self.gases = tuple(gases)
        self.dissolve_only = frozenset(dissolve_only)
        if self.dissolve_only.difference(self.phases):
            raise ValueError('Invalid G1 dissolution-only mineral stock')
        self.names = ('TC','pressure_atm','pH','pe',*_GAS_COLUMNS,
                      *(f'n_g_{key}' for key in self.gases),*(f'n_s_{key}' for key in self.phases),
                      *(name for name,_ in extra_output))
        expressions = (*_OUTPUT,*(f'GAS("{name}")' for name in self.gases),
                       *(f'EQUI("{name}")' for name in self.phases),*(expr for _,expr in extra_output))
        punch = ''.join(f'{10*(i+1)} PUNCH {value}\n' for i,value in enumerate(expressions))
        selected = ('SELECTED_OUTPUT 1\n -reset false\n -high_precision true\nUSER_PUNCH 1\n'
                    ' -headings '+' '.join(self.names)+'\n -start\n'+punch+' -end\n')
        if type(reactors) is not int or reactors<1:
            raise ValueError('Expected a positive independent reactor count')
        self.reactors=reactors
        self.rm = rm = phreeqcrm.PhreeqcRM(reactors,1)
        self.rm.SetErrorHandlerMode(0)
        self.rm.SetScreenOn(False)
        with phreeqc_database(database(database_id)[0]) as loadable:
            self.check(rm.LoadDatabase(str(loadable)), 'load G1 Thermoddem database')
        self.check(rm.RunString(True,True,True,overlay), 'install G1 gas property overlay')
        zero_gas = 'GAS_PHASE 1\n -fixed_pressure\n -pressure 187\n -temperature 280\n -volume 1\n'
        zero_gas += ''.join(f' {g} 0\n' for g in self.gases)
        self.check(rm.RunString(False,True,False,self._deck(1,basis,zero_gas,np.zeros(len(self.phases)))),
                   'register G1 components')
        if rm.FindComponents()<=0 or set(rm.GetGasComponents())!=set(self.gases):
            raise ValueError('Native G1 component discovery failed')
        for method, value in (
                ('SetPorosity',[1.]*reactors), ('SetSaturationUser',[1.]*reactors), ('SetRepresentativeVolume',[1.]*reactors),
                ('SetTimeStep',0.), ('SetSelectedOutputOn',True)):
            self.check(getattr(rm,method)(value),method)
        self.check(rm.RunString(True,False,False,selected+'END\n'), 'register G1 selected outputs')
        self.small_updates = None
        self._timing = Counter()
        self._temporary = TemporaryDirectory(prefix='frlbm-g1-native-')
        self._snapshot = Path(self._temporary.name)/'engine.raw'
        self.check(rm.SetDumpFileName(str(self._snapshot)), 'register G1 native dump')

    def check(self, rc, operation):
        if rc not in (None,0):
            raise ValueError(f'{operation}: {self.rm.GetErrorString()}')

    def prepare_input(self, cell, liquid, moles):
        if not np.all(np.isfinite(moles)) or np.any(np.asarray(moles)<0.):
            raise ValueError('Invalid native G1 mineral inventory')
        phases = f'EQUILIBRIUM_PHASES {cell}\n'+''.join(
            f' {name} 0 {amount:.17g}'+(' dissolve_only' if name in self.dissolve_only else '')+'\n'
            for name,amount in zip(self.phases,moles,strict=True))
        return normalize_native_input(f'SOLUTION_RAW {cell}\n'+liquid.rstrip()+'\n'), phases+'END\n'

    def _deck(self, cell, liquid, gas, moles, *, prepared=None):
        gas, count = _GAS.subn(lambda m: f'{m[1]} {cell}', gas, count=1)
        if count!=1:
            raise ValueError('Invalid native G1 gas header')
        liquid_block, phases = self.prepare_input(cell,liquid,moles) if prepared is None else prepared
        return liquid_block+gas.rstrip()+'\n'+phases

    @contextmanager
    def _measure(self, key):
        started=perf_counter()
        try:
            yield
        finally:
            self._timing[key]+=perf_counter()-started

    def timing_snapshot(self):
        """Cumulative per-engine times and attempts, including rejected trials."""
        return dict(self._timing)

    def count_closure(self, name):
        self._timing['closure_'+name]+=1

    def evaluate(self, liquid, gas, moles, temperature_c, pressure_pa, *, small_updates=False):
        # Older frozen drivers continue to consume this three-item interface.
        state, dump, output, _ = self.evaluate_state(liquid,gas,moles,temperature_c,pressure_pa,
                                                    small_updates=small_updates)
        return state,dump,output

    def evaluate_state(self, liquid, gas, moles, temperature_c, pressure_pa, *, small_updates=False, prepared=None):
        self._solve_trial(liquid,gas,moles,temperature_c,pressure_pa,small_updates=small_updates,prepared=prepared)
        with self._measure('readback_s'):
            output=self._read_selected()
            state,gas,solution=self._read_snapshot()
        self._timing['completed_trials']+=1
        return state,gas,output,solution

    def _solve_trial(self, liquid, gas, moles, temperature_c, pressure_pa, *, small_updates=False, prepared=None):
        rm = self.rm
        self._timing['trials']+=1
        self._timing['tight_control_trials']+=int(bool(small_updates))
        if small_updates=='balance':
            self._timing['balance_refinement_trials']+=1
        with self._measure('state_load_s'):
            if small_updates!=self.small_updates:
                controls = _CONTROLS + (' -step_size 10\n -pe_step_size 2\n' if small_updates else
                                         ' -step_size 100\n -pe_step_size 10\n')
                if small_updates=='balance':
                    controls+=' -tolerance 1e-14\n'
                self.check(rm.RunString(True,False,False,controls+'END\n'), 'set G1 nonlinear controls')
                self.small_updates = small_updates
            with self._measure('input_text_s'):
                gas=gas_at_temperature(gas,temperature_c)
                deck=self._deck(0,liquid,gas,moles,prepared=prepared)
            self.check(rm.RunString(True,False,False,deck), 'load finite G1 state')
            # Set after loading RAW, which may carry a previous pressure.
            self.check(rm.SetTemperature([temperature_c]), 'set G1 reaction temperature')
            self.check(rm.SetPressure([pressure_pa/ATM_PA]), 'set G1 reaction pressure')
        self._timing['run_cells_calls']+=1
        with self._measure('run_cells_s'):
            self.check(rm.RunCells(), 'solve native G1 equilibrium')

    def _read_selected(self):
        with self._measure('numeric_readback_s'):
            names=tuple(self.rm.GetSelectedOutputHeadings())
            if names!=self.names:
                raise ValueError('Unexpected G1 selected output')
            output=dict(zip(names,map(float,self.rm.GetSelectedOutput()),strict=True))
            moles=np.asarray(self.rm.GetGasCompMoles())
            for name,amount in zip(self.rm.GetGasComponents(),moles,strict=True):
                if amount>=0. and not np.isclose(amount,output[f'n_g_{name}'],rtol=2e-12,atol=1e-15):
                    raise ValueError('Native G1 gas API and selected output differ')
        return output

    def _read_snapshot(self):
        with self._measure('native_dump_s'):
            self.check(self.rm.DumpModule(True,False), 'dump native G1 liquid, minerals and gas')
            text=self._snapshot.read_text(encoding='utf-8')
        with self._measure('raw_parse_s'):
            return parse_snapshot(text,include_solution=True)

    def __exit__(self,*exc):
        self.rm.CloseFiles()
        self._temporary.cleanup()
