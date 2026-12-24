"""Persist independent native chemistry engines behind a global cell axis."""
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from geochemistry.rc3.reaction import Scaling

from . import class_precipitation, failure_evidence, finite_phase_model, reaction_partitions
from .gem_system import GEMS, PHREEQC, engine
from .pending_feed_state import advance_materialized, bind_native_solution, solution_activity_guess, solve_bound_feed


def _array_key(value):
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


class ReactionWorker:
    """A rank owns one native engine and its contiguous slice for an entire history."""

    def __init__(self, rank, communicator_size):
        self.rank=rank
        self.communicator_size=communicator_size
        self.engine=None
        self.updates=0
        self.failed_updates=0
        self.wall_s=0.
        self.trial_parent=None
        self._trial_result=None
        self.trial_reuses=0
        self.reversible=None
        self.coupling_states={}
        self.activity_guess=None
        self.gem_mapping=None

    def exchange_adapter(self, model, spec, revision):
        from .exchange_reaction import GemExchange, RmExchange
        factory = {GEMS: GemExchange, PHREEQC: RmExchange}
        return factory[engine(spec)](self, model, spec, revision)

    def load_system(self, config):
        """Inspect a GEMS3K system on the owning rank without advancing a cell."""
        if self.engine is not None:
            raise ValueError('Chemistry worker is already initialized')
        if (engine(config) != GEMS or 'gem_system' not in config or
                set(config) - {'chemistry_engine', 'gem_system', 'resolved_phases'}):
            raise ValueError('Expected an isolated GEMS3K binding')
        from .gem_node import GemNode
        from .gem_mapping import validate
        mapping = validate(config['gem_system'], config['resolved_phases']) if 'resolved_phases' in config else None
        self.engine = GemNode(config['gem_system'])
        if mapping is not None:
            self.engine.identity["phase_map_sha256"] = mapping["sha256"]
        self.gem_mapping = mapping
        from copy import deepcopy
        return dict(deepcopy(self.engine.identity), rank=self.rank, communicator_size=self.communicator_size)

    def gem_codec(self, revision_sha256, *, scope):
        from .gem_checkpoint import GemCheckpointCodec
        if self.gem_mapping is None:
            raise ValueError('GEMS3K requires a verified phase mapping record')
        if scope == "chemistry" and (self.gem_mapping["unresolved"] or not self.gem_mapping["mapped"]):
            raise ValueError("实际化学状态需要完整的矿物映射")
        return GemCheckpointCodec(self.engine, revision_sha256, scope=scope)

    def initialize(self, config, stock, bulk, water):
        if self.engine is not None:
            raise ValueError('Chemistry worker is already initialized')
        if engine(config, legacy={"phases","recipes","initial","database_id"} <= config.keys()) != PHREEQC:
            raise ValueError('GEMS3K requires its own component and finite-inventory mapping')
        config = dict(config)
        config.pop('chemistry_engine', None)
        self.engine=finite_phase_model.assemble(**config,stock=stock,bulk=bulk,water=water,threads=1)
        self.reversible = self.engine.modes == 'equilibrium'
        if config.get('precipitate') is not None:
            self.reversible &= config['precipitate']
        return dict(chemistry_engine=PHREEQC,rank=self.rank,communicator_size=self.communicator_size,native_threads=self.engine.native_threads,
                    components=list(self.engine.components),gfw=list(self.engine.rm.GetGfw()),
                    engine_sha256=self.engine.engine_sha256,database_sha256=self.engine.database_sha256,
                    n=self.engine.n)

    @contextmanager
    def measure_update(self):
        start=perf_counter()
        try:
            yield
        except Exception:
            self.failed_updates+=1
            raise
        else:
            self.updates+=1
        finally:
            self.wall_s+=perf_counter()-start

    def work_report(self):
        row=dict(rank=self.rank,communicator_size=self.communicator_size,pid=os.getpid(),cells=self.engine.n,
                 native_threads=int(self.engine.rm.GetThreadCount()),successful_updates=self.updates,
                 failed_updates=self.failed_updates,cell_updates=self.updates*self.engine.n,
                 native_update_wall_s=self.wall_s,
                 thread_environment={k:os.environ.get(k) for k in
                                     ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
        if self.trial_reuses:
            row['native_trial_reuses']=self.trial_reuses
        if os.name=='posix':
            import resource
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            row['process_peak_rss_bytes']=int(peak if sys.platform=='darwin' else peak*1024)
        return row

    def set_field(self, method, values):
        self._trial_result=None
        fields={'porosity':self.engine.rm.SetPorosity,'pressure':self.engine.rm.SetPressure,
                'temperature':self.engine.rm.SetTemperature}
        self.engine.check(fields[method](values),method)

    def concentration(self):
        return self.engine.concentration()

    def charge_solution(self):
        from .class_charge import local_solution
        return local_solution(self.engine)

    def charge_knobs(self, mode):
        from .charge_policy import set_knobs
        self._trial_result=None
        set_knobs(self.engine,mode)

    def set_solution_activity_guess(self, folder):
        self.activity_guess = None
        if folder is not None:
            with TemporaryDirectory(dir=folder,prefix=f'activities-{self.rank:03d}-') as scratch:
                raw = self.engine.dump_native(Path(scratch)/'solution.raw')
                self.activity_guess = solution_activity_guess(raw,self.engine.n)

    def set_clock(self, time_s):
        self._trial_result=None
        self.engine.check(self.engine.rm.SetTime(time_s),'transport-only time')
        self.engine.time=time_s

    def run(self, concentration, time_s, dt_s, capture=None, limits=None):
        self._trial_result=None
        def solve():
            return self.engine.run(concentration,time_s,dt_s,capture=capture)

        with self.measure_update():
            return solve() if limits is None else class_precipitation.equilibrate(self.engine, limits, solve)

    def bind(self, concentration, volume, pending, method):
        self._trial_result=None
        return bind_native_solution(self.engine,concentration,volume,self._pending(pending),method=method)

    def advance(self, concentration, volume, time_s, dt_s, pending, method, capture=None, limits=None,
                saturation_phases=(), mineral_trial=None):
        self._trial_result=None
        def solve():
            return advance_materialized(self.engine,concentration,volume,time_s,dt_s,
                                        self._pending(pending),method=method,capture=capture,
                                        saturation_phases=saturation_phases,activity_guess=self.activity_guess)

        with self.measure_update():
            release = self._seed_trial_minerals(mineral_trial, limits) if mineral_trial is not None else None
            if limits is None:
                return solve()
            limited = None if release is None else release[:, limits.phases]
            engine = self.engine
            if method != 'targeted' or limits.shared is None or np.any(engine.modes == 'kinetic'):
                return class_precipitation.equilibrate(engine, limits, solve, release=limited)

            def bind_feed():
                bind_native_solution(engine,concentration,volume,self._pending(pending),method=method,
                                     activity_guess=self.activity_guess)

            def solve_bound(cells=None):
                if cells is None:
                    return solve_bound_feed(engine,concentration,time_s,dt_s,capture=capture,
                                            saturation_phases=saturation_phases)
                saturation = np.zeros_like(engine.scaling.saturation)
                saturation[cells] = engine.scaling.saturation[cells]
                try:
                    engine.check(engine.rm.SetSaturationUser(saturation),'restrict repeated native trial to changed cells')
                    return solve_bound_feed(engine,concentration,time_s,dt_s,saturation_phases=saturation_phases)
                finally:
                    engine.check(engine.rm.SetSaturationUser(engine.scaling.saturation),'restore native reactor saturation')

            return class_precipitation.equilibrate(engine,limits,solve,release=limited,
                                                   bind_feed=bind_feed,solve_bound=solve_bound)

    def replay_advance(self, concentration, volume, time_s, dt_s, pending, method, capture=None, limits=None,
                       saturation_phases=(), mineral_trial=None):
        """Rewind and solve unless this shard already holds the identical trial."""
        if self.trial_parent is None:
            raise ValueError('No native reaction trial is open')
        key = None
        if capture is None:
            limits_key = None if limits is None else (tuple(limits.phases),tuple(limits.sites),
                _array_key(limits.molar_volume),_array_key(limits.capacity),_array_key(limits.stock))
            trial_key = None if mineral_trial is None else tuple(map(_array_key,mineral_trial))
            key = (_array_key(concentration),_array_key(volume),time_s,dt_s,pending,method,
                   limits_key,tuple(saturation_phases),trial_key)
            if self._trial_result is not None and self._trial_result[0]==key:
                self.trial_reuses+=1
                return {name:value.copy() for name,value in self._trial_result[1].items()}
        self.rewind_trial()
        result = self.advance(concentration,volume,time_s,dt_s,pending,method,capture,limits,
                              saturation_phases,mineral_trial)
        if key is not None:
            self._trial_result=(key,{name:value.copy() for name,value in result.items()})
        return result

    def _seed_trial_minerals(self, trial, limits):
        stock, release = trial
        engine = self.engine
        shape = engine.modes.shape
        if (self.trial_parent is None or stock.shape != shape or release.shape != shape
                or not np.all(np.isfinite(stock) & (stock >= 0.))
                or not np.all(np.isfinite(release) & (release >= 0.) & (release <= stock))
                or np.any((release > 0.) & ~self.reversible)):
            raise ValueError('Mineral release must use available equilibrium stock in an open native trial')
        if limits is not None and np.any((release[:, limits.phases] > 0.) & (limits.capacity[:, limits.sites] == 0.)):
            raise ValueError('Mineral release cannot use a dissolve-only phase with no wetted capacity')
        blocks = []
        for cell in np.flatnonzero(np.any(release > 0., axis=1)):
            blocks.append(f'EQUILIBRIUM_PHASES_MODIFY {cell}\n')
            for i in np.flatnonzero(release[cell] > 0.):
                moles = (stock[cell, i] - release[cell, i]) * engine.scaling.factor[cell]
                blocks.append(f' -component {engine.phases[i]}\n -moles {moles:.17g}\n')
        if blocks:
            engine.check(engine.rm.RunString(True, False, False, ''.join(blocks) + 'END\n'), 'seed trial minerals')
        return release

    def _pending(self, filename):
        path=Path(filename)
        return path.with_name(f'rank-{self.rank:03d}-{path.name}')

    def start_trial(self):
        if self.trial_parent is not None:
            raise ValueError('A native reaction trial is already open')
        size=self.engine.n
        # The capacity-limited precipitation replay owns [size, 2*size).
        deck=''.join(f'COPY cell {cell} {2*size+cell}\n' for cell in range(size))
        self.engine.check(self.engine.rm.RunString(True,False,False,deck+'END\n'),'store pretrial reactants')
        self.trial_parent=(self.engine.time,float(self.engine.rm.GetTimeStep()),
                           self.engine._checkpoint_exact_state)
        self._trial_result=None

    def rewind_trial(self):
        if self.trial_parent is None:
            raise ValueError('No native reaction trial is open')
        size=self.engine.n
        deck=''.join(f'COPY cell {2*size+cell} {cell}\n' for cell in range(size))
        self.engine.check(self.engine.rm.RunString(True,False,False,deck+'END\n'),'restore pretrial reactants')
        time_s,step,precision=self.trial_parent
        self.set_clock(time_s)
        self.engine.check(self.engine.rm.SetTimeStep(step),'restore pretrial step length')
        self.engine._checkpoint_exact_state=precision

    def finish_trial(self, accepted):
        if self.trial_parent is None:
            raise ValueError('No native reaction trial is open')
        if not accepted:
            self.rewind_trial()
        size=self.engine.n
        delete=f'DELETE\n -cells {2*size}-{3*size-1}\nEND\n'
        self.engine.check(self.engine.rm.RunString(True,False,False,delete),'clear native trial copies')
        self.trial_parent=None
        self._trial_result=None

    def save_coupling_state(self, slot):
        if slot not in (1024, 1025) or slot in self.coupling_states or self.trial_parent is not None:
            raise ValueError('Invalid outer coupling snapshot slot')
        engine = self.engine
        engine.check(engine.rm.StateSave(slot), 'save outer coupling state')
        self.coupling_states[slot] = (engine.time, float(engine.rm.GetTimeStep()), engine._checkpoint_exact_state)

    def apply_coupling_state(self, slot):
        if self.trial_parent is not None:
            raise ValueError('Cannot rewind an open interface reaction trial')
        time_s, dt_s, precision = self.coupling_states[slot]
        engine = self.engine
        engine.check(engine.rm.StateApply(slot), 'restore outer coupling state')
        self.set_clock(time_s)
        engine.check(engine.rm.SetTimeStep(dt_s), 'restore outer coupling step')
        engine._checkpoint_exact_state = precision

    def discard_coupling_state(self, slot):
        if slot in self.coupling_states:
            self.engine.check(self.engine.rm.StateDelete(slot), 'release outer coupling state')
            del self.coupling_states[slot]

    def checkpoint(self, folder):
        return self.engine.checkpoint(folder)

    def restore(self, folder, precision):
        self._trial_result=None
        self.engine.restore(folder,solution_precision=precision)
        return self.engine.time

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine=None
        self.gem_mapping = None


# These are the complete native operations accepted by the rank command loop.
CALLS = {method.__name__:method for method in (
    ReactionWorker.initialize,ReactionWorker.set_field,ReactionWorker.concentration,
    ReactionWorker.run,ReactionWorker.bind,ReactionWorker.advance,ReactionWorker.replay_advance,ReactionWorker.set_clock,
    ReactionWorker.charge_solution,ReactionWorker.charge_knobs,ReactionWorker.set_solution_activity_guess,
    ReactionWorker.start_trial,
    ReactionWorker.rewind_trial,ReactionWorker.finish_trial,
    ReactionWorker.save_coupling_state,ReactionWorker.apply_coupling_state,ReactionWorker.discard_coupling_state,
    ReactionWorker.checkpoint,ReactionWorker.restore,ReactionWorker.work_report,ReactionWorker.close)}


class PartitionedReaction:
    """Expose chemistry in global order while the transport supplies rank execution.

    exchange(op, payloads) must dispatch exactly one request to each worker
    and return its result in the same partition order. The coordinator
    retains global transport, thermal and storage operations.
    """
    component_h2o=True

    def __init__(self, exchange, ranges, config, stock, bulk, water):
        self.exchange=exchange
        self.ranges=list(ranges)
        self.n=len(water)
        # Check the same axes that the native checkpoint and results use.
        reaction_partitions.validate_allocation(self.ranges,self.n)
        if self.ranges[-1][1]!=self.n or len(stock)!=self.n or len(bulk)!=self.n:
            raise ValueError('Partitioned native assembly does not cover its input cells')
        self.scaling=Scaling.create(bulk,water,bulk/water)
        self.time=0.
        requests=[]
        for a,b in self.ranges:
            local=config if 'precipitate' not in config else config | {'precipitate':config['precipitate'][a:b]}
            requests.append((local,stock[a:b],bulk[a:b],water[a:b]))
        identities=exchange('initialize',requests)
        base=identities[0]
        self.communicator_size=base['communicator_size']
        self.worker_ranks=[v['rank'] for v in identities]
        if self.worker_ranks not in (list(range(self.communicator_size)),list(range(1,self.communicator_size))):
            raise ValueError('Native chemistry workers do not cover the assigned MPI ranks')
        for rank,identity,(a,b) in zip(self.worker_ranks,identities,self.ranges,strict=True):
            if identity!=(base|{'n':b-a,'rank':rank,'native_threads':1}):
                raise ValueError('Native workers disagree on component, molecular mass or runtime identity')
        self.components=tuple(base['components'])
        self.gfw=tuple(base['gfw'])
        self.database_sha256=base['database_sha256']
        self.engine_sha256=base['engine_sha256']
        # Existing storage and thermal code use these public read/write methods.
        self.rm=self

    def check(self, result, operation):
        if result not in (None,0):
            raise ValueError(f'Partitioned reaction failed during {operation}')

    def GetGfw(self):
        return self.gfw

    def _set(self, method, values):
        values=np.asarray(values,dtype=float)
        if values.shape!=(self.n,) or not np.isfinite(values).all():
            raise ValueError(f'Invalid partitioned native {method} field')
        self.exchange('set_field',[(method,values[a:b]) for a,b in self.ranges])

    def SetPorosity(self, values):
        self._set('porosity',values)

    def SetPressure(self, values):
        self._set('pressure',values)

    def SetTemperature(self, values):
        self._set('temperature',values)

    def concentration(self):
        return reaction_partitions.join_cells(self.exchange('concentration',[() for _ in self.ranges]),self.ranges)

    def _aqueous(self, concentration):
        array=np.asarray(concentration,dtype=float)
        if array.shape!=(self.n,len(self.components)) or not np.isfinite(array).all():
            raise ValueError('Invalid partitioned dissolved composition')
        return array

    def _react(self, command, payloads, time_s):
        results=self.exchange(command,payloads)
        columns=results[0].keys()
        if any(result.keys()!=columns for result in results):
            raise ValueError('Native workers disagree on reaction output columns')
        output={key:reaction_partitions.join_cells([row[key] for row in results],self.ranges)
                for key in columns}
        self.time=time_s
        return output

    def _reaction_requests(self, arguments, capture, limits, *options):
        if capture is None and limits is None and not options:
            return arguments
        return [row+(None if capture is None else failure_evidence.for_partition(capture,rank,span),
                     None if limits is None else limits.cells(*span))+options
                for rank,span,row in zip(self.worker_ranks,self.ranges,arguments,strict=True)]

    def run(self, concentration, time_s, dt_s, *, capture=None, limits=None):
        c=self._aqueous(concentration)
        requests=[(c[a:b],time_s,dt_s) for a,b in self.ranges]
        return self._react('run',self._reaction_requests(requests,capture,limits),time_s)

    def bind_partitioned(self, concentration, volume, pending, method):
        c=self._aqueous(concentration)
        if np.shape(volume)!=(self.n,):
            raise ValueError('Invalid partitioned pore capacity')
        result=self.exchange('bind',[(c[a:b],volume[a:b],str(pending),method) for a,b in self.ranges])
        return reaction_partitions.join_cells(result,self.ranges)

    def set_transport_clock(self,time_s):
        self.exchange('set_clock',[(time_s,) for _ in self.ranges])
        self.time=time_s

    @contextmanager
    def retry_solution_activities(self, folder):
        """Keep trial activity guesses through the outer native rollback only."""
        try:
            self.exchange('set_solution_activity_guess',[(str(folder),) for _ in self.ranges])
            yield
        finally:
            self.exchange('set_solution_activity_guess',[(None,) for _ in self.ranges])

    def advance_partitioned(self, concentration, volume, time_s, dt_s, pending, method, *, capture=None, limits=None,
                            saturation_phases=(), mineral_trial=None, _replay=False):
        c=self._aqueous(concentration)
        if np.shape(volume)!=(self.n,):
            raise ValueError('Invalid partitioned pore capacity')
        requests=[(c[a:b],volume[a:b],time_s,dt_s,str(pending),method) for a,b in self.ranges]
        options=(saturation_phases,) if saturation_phases or mineral_trial is not None else ()
        requests = self._reaction_requests(requests,capture,limits,*options)
        if mineral_trial is not None:
            stock, release = mineral_trial
            if stock.shape != release.shape or stock.ndim != 2 or stock.shape[0] != self.n:
                raise ValueError('Mineral trial data differ from the partitioned reactor axis')
            requests = [row + ((stock[a:b], release[a:b]),)
                        for row, (a, b) in zip(requests, self.ranges, strict=True)]
        return self._react('replay_advance' if _replay else 'advance',requests,time_s)

    @contextmanager
    def reaction_trial(self, *, reuse_unchanged=False):
        """Open a parent and yield a rewind callback or an exact replay advance."""
        parent_time=self.time
        parent_precision=getattr(self,'precision',None)
        empty=[() for _ in self.ranges]
        self.exchange('start_trial',empty)
        def rewind():
            self.exchange('rewind_trial',empty)
            self.time=parent_time
            if hasattr(self,'precision'):
                self.precision=parent_precision

        try:
            yield partial(self.advance_partitioned,_replay=True) if reuse_unchanged else rewind
        except BaseException as failure:
            try:
                self.exchange('finish_trial',[(False,) for _ in self.ranges])
                self.time=parent_time
                if hasattr(self,'precision'):
                    self.precision=parent_precision
            except Exception as rollback:
                failure.add_note(f'Could not rewind the failed native trial: {rollback}')
            raise
        else:
            self.exchange('finish_trial',[(True,) for _ in self.ranges])

    def checkpoint(self, folder):
        folder=Path(folder)
        folder.mkdir(exist_ok=False)
        self.exchange('checkpoint',[(str(folder/f'rank-{i:03d}'),) for i in self.worker_ranks])
        work=self.runtime_report()['workers'] if self.worker_ranks[0]==0 else None
        return reaction_partitions.write_index(folder,self.ranges,time_s=self.time,components=self.components,rank_work=work)

    def runtime_report(self):
        workers=self.exchange('work_report',[() for _ in self.ranges])
        for rank,(start,stop),row in zip(self.worker_ranks,self.ranges,workers,strict=True):
            if (row['rank']!=rank or row['cells']!=stop-start or row['communicator_size']!=self.communicator_size
                    or row['native_threads']!=1 or any(n!='1' for n in row['thread_environment'].values())):
                raise ValueError('Native partition work or thread allocation disagrees with the MPI session')
            row.update(start=start,stop=stop)
        return dict(backend='mpi',ranks=self.communicator_size,threads_per_worker=1,allocation=self.ranges,
                    scope='Actual native reaction calls and wall time since this worker pool opened',
                    workers=workers)

    def restore(self, folder, *, solution_precision=None):
        folder=Path(folder)
        doc=reaction_partitions.read_index(folder,expected_ranges=self.ranges)
        if (reaction_partitions.worker_ranks(doc)!=self.worker_ranks
                or doc['components']!=list(self.components) or doc['engine_extension_sha256']!=self.engine_sha256
                or doc['database_sha256']!=self.database_sha256):
            raise ValueError('Partitioned native checkpoint requires the same database, runtime and components')
        if solution_precision is not None and np.shape(solution_precision) not in ((self.n,3),(self.n,4)):
            raise ValueError('Invalid partitioned explicit-water axes')
        reopened=self.exchange('restore',[(str(folder/f'rank-{i:03d}'),
            None if solution_precision is None else solution_precision[a:b])
            for i,(a,b) in zip(self.worker_ranks,self.ranges,strict=True)])
        if not all(time==doc['time_s'] for time in reopened):
            raise ValueError('Native partitions did not reopen at the registered reaction time')
        self.time=doc['time_s']

    def close(self):
        self.exchange('close',[() for _ in self.ranges])
