"""Regular G1 trials on independent reactors in one PhreeqcRM instance."""
from time import perf_counter

import numpy as np

from . import charge_policy, g1_native_equilibrium as native


def _snapshots(text, size):
    blocks=[{} for _ in range(size)]
    for name,identifier,body in native.snapshot_blocks(text):
        cell=int(identifier)
        if not 0<=cell<size:
            raise ValueError('Native batch snapshot has an out-of-range reactor')
        if name in blocks[cell]:
            raise ValueError('Duplicate record in the native batch snapshot')
        blocks[cell][name]=body
    return tuple(native.unpack_snapshot(records) for records in blocks)


class RegularBatch(native.GasEquilibrium):
    """A full batch keeps one RAW solution, finite inventory and pressure per cell."""
    def __init__(self, database_id, overlay, phases, gases, basis, *, reactors, dissolve_only=()):
        super().__init__(database_id,overlay,phases,gases,basis,dissolve_only=dissolve_only,reactors=reactors)
        self.versioned_charge=True
        charge_policy.set_knobs(self,'regular')
        self.small_updates=False

    def count_failed_group(self):
        self._timing['batch_group_failures']+=1

    def count_cell_replay(self):
        self._timing['batch_cell_replays']+=1

    def combined_timing(self, earlier, scalar):
        batch={key:value-earlier.get(key,0) for key,value in self._timing.items()}
        totals=scalar|{'run_cells_reactors':scalar.get('run_cells_calls',0)}
        for key,value in batch.items():
            totals[key]=totals.get(key,0)+value
        totals['batch_run_cells_calls']=batch.get('run_cells_calls',0)
        totals['batch_run_cells_reactors']=batch.get('run_cells_reactors',0)
        return totals

    def evaluate_batch(self, requests):
        if len(requests)!=self.reactors:
            raise ValueError('All independent reactors must belong to this batch')
        start=perf_counter()
        rm=self.rm
        self._timing['trials']+=self.reactors
        with self._measure('state_load_s'):
            with self._measure('input_text_s'):
                deck=''.join(self._deck(i,liquid,native.gas_at_temperature(gas,temp),moles)
                             for i,(liquid,gas,moles,temp,pressure) in enumerate(requests))
            self.check(rm.RunString(True,False,False,deck),'load independent G1 batch')
            self.check(rm.SetTemperature([item[3] for item in requests]),'set G1 batch temperatures')
            self.check(rm.SetPressure([item[4]/native.ATM_PA for item in requests]),'set G1 batch pressures')
        self._timing.update(dict(run_cells_calls=1,run_cells_reactors=self.reactors))
        with self._measure('run_cells_s'):
            self.check(rm.RunCells(),'solve independent G1 batch')
        with self._measure('readback_s'):
            with self._measure('numeric_readback_s'):
                names=tuple(rm.GetSelectedOutputHeadings())
                if names!=self.names:
                    raise ValueError('Unexpected G1 batch selected output')
                values=np.asarray(rm.GetSelectedOutput()).reshape(len(names),self.reactors).T.copy()
                gases=tuple(rm.GetGasComponents())
                abundance=np.asarray(rm.GetGasCompMoles()).reshape(len(gases),self.reactors).T
                gas_columns=values[:,[names.index(f'n_g_{name}') for name in gases]]
                actual=abundance>=0.
                if not np.isfinite(values).all() or not np.isfinite(abundance).all() or not np.allclose(
                        abundance[actual],gas_columns[actual],rtol=2e-12,atol=1e-15):
                    raise ValueError('Native G1 batch gas API and selected output differ')
            with self._measure('native_dump_s'):
                self.check(rm.DumpModule(True,False),'dump independent G1 batch')
                text=self._snapshot.read_text(encoding='utf-8')
            with self._measure('raw_parse_s'):
                states=_snapshots(text,self.reactors)
        self._timing.update(dict(completed_trials=self.reactors,wall_s=perf_counter()-start))
        return tuple((raw,gas,dict(zip(names,map(float,row),strict=True)),solution)
                     for (raw,gas,solution),row in zip(states,values,strict=True))
