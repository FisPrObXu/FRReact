"""One synchronized native reaction round on persistent, disjoint workers."""

from collections.abc import Callable
from hashlib import sha256
import json
from math import isfinite
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import MappingProxyType

import numpy as np

from geochemistry.v200 import group_reaction_checkpoint as group_checkpoint
from geochemistry.v200.group_reaction_checkpoint import native_trial
from project_results.store import _path_lock


class _Rollback(Exception):
    pass


class _StopWorker(Exception):
    pass


def _serve_interval(engine, channel):
    """Keep the accepted native state until all substeps are approved."""
    try:
        with native_trial((engine,)):
            channel.send(("interval_ready", engine.time))
            while True:
                op, payload = channel.recv()
                if op == "stop":
                    raise _StopWorker()
                if op == "rollback":
                    raise _Rollback()
                if op == "commit":
                    break
                if op != "interval_tick":
                    raise RuntimeError(f"unexpected interval command {op}")
                try:
                    fields = engine.run(*payload)
                    channel.send(("interval_tick", fields))
                except Exception as error:
                    channel.send(("interval_failed", str(error)))
                    # The coordinator must discard the entire interval.
                    op, _ = channel.recv()
                    if op == "stop":
                        raise _StopWorker()
                    if op != "rollback":
                        raise RuntimeError("a failed native interval must roll back")
                    raise _Rollback()
    except _Rollback:
        channel.send(("rolled_back", engine.time))
    else:
        channel.send(("committed", engine.time))


def _worker(channel, parent_channel, initialize, provenance):
    # Close the inherited coordinator endpoint on Linux fork as well as spawn.
    parent_channel.close()
    engine = None
    try:
        engine = initialize()
        metadata = ((engine.modes, engine.deck, engine.observed_phases) if provenance else None)
        channel.send(("ready", (engine.n, tuple(engine.components), engine.time, engine.identity(), metadata)))
        while True:
            op, payload = channel.recv()
            if op == "stop":
                break
            if op == "concentration":
                channel.send(("concentration", engine.concentration()))
                continue
            if op == "checkpoint":
                engine.checkpoint(payload, file_native=True)
                channel.send(("checkpoint", engine.time))
                continue
            if op == "restore":
                engine.restore(payload, file_native=True)
                channel.send(("restore", engine.time))
                continue
            if op == "interval_begin":
                _serve_interval(engine, channel)
                continue
            if op != "trial":
                raise RuntimeError(f"unexpected worker command {op}")
            try:
                with native_trial((engine,)):
                    c, end, dt = payload
                    fields = engine.run(c, end, dt)
                    channel.send(("trial", fields))
                    decision, _ = channel.recv()
                    if decision == "stop":
                        raise _StopWorker()
                    if decision == "rollback":
                        raise _Rollback()
                    if decision != "commit":
                        raise RuntimeError(f"unexpected reaction decision {decision}")
            except _StopWorker:
                break
            except _Rollback:
                channel.send(("rolled_back", engine.time))
            except ExceptionGroup as error:
                channel.send(("fatal", str(error)))
                break
            except Exception as error:
                channel.send(("failed", str(error)))
            else:
                channel.send(("committed", engine.time))
    except (EOFError, BrokenPipeError, ConnectionResetError, _StopWorker):
        pass
    except Exception as error:
        channel.send(("failed", str(error)))
    finally:
        try:
            if engine is not None:
                engine.close()
        finally:
            channel.close()


class _CheckpointOwner:
    """Adapt a worker's existing native checkpoint interface to the group format."""

    def __init__(self, pool, channel, n, identity):
        self.pool = pool
        self.channel = channel
        self.n = n
        self.components = pool.components
        self.time = pool.time
        self._identity = identity

    def identity(self):
        return self._identity

    def _invoke(self, operation, payload=None):
        self.channel.send((operation, payload))
        return self.pool._values(self.pool._receive([self.channel]), operation)[0]

    def concentration(self):
        return self._invoke("concentration")

    def checkpoint(self, path):
        if self._invoke("checkpoint", path) != self.time:
            raise RuntimeError("native checkpoint clock changed")

    def restore(self, path):
        self.time = self._invoke("restore", path)


def _reaction_rates(values, owners):
    rates = tuple(values)
    if (len(rates) != owners or any(type(n) is not int or not 1 <= n <= 1024
                                  or n & (n-1) for n in rates)):
        raise ValueError("native cadences must be powers of two through 1024, one per owner")
    return rates


def cadence_schedule_identity(events):
    return sha256(json.dumps(events, separators=(',', ':')).encode()).hexdigest() if events else None


def active_reaction_rates(base, events, time_s, *, at_interval_end=False):
    for event, rates in reversed(events):
        if event < time_s or (event == time_s and not at_interval_end):
            return rates
    return base


class NativeProcessRound:
    """Persistent native owners with a parent-validated, synchronous commit.

    A recoverable trial failure restores every surviving owner before the
    coordinator returns. A process exit or protocol/rollback failure closes
    the pool and requires a durable restart. Use one coordinator at a time.
    """

    def __init__(self, partitions, *, timeout_s, start_method="spawn", provenance=False, cadences=None, cadence_events=()):
        if not np.isfinite(timeout_s) or timeout_s <= 0.:
            raise ValueError("positive worker reply timeout required")
        settings = tuple(partitions)
        if not settings:
            raise ValueError("at least one native owner is required")
        self.cadences = _reaction_rates((1,) * len(settings) if cadences is None else cadences, len(settings))
        previous = 0.
        events = []
        for time_s, rates in cadence_events:
            if type(time_s) not in (int, float) or not isfinite(time_s) or time_s <= previous:
                raise ValueError("native cadence event times must be positive and strictly increasing")
            events.append((float(time_s), _reaction_rates(rates, len(settings))))
            previous = time_s
        self.cadence_events = tuple(events)
        self.cadence_schedule_sha256 = cadence_schedule_identity(self.cadence_events)
        self.multirate = bool(events) or max(self.cadences) > 1
        self.cells = tuple(np.asarray(cells) for cells, _ in settings)
        if any(c.ndim != 1 or not c.size or c.dtype.kind not in "iu" for c in self.cells):
            raise ValueError("native owner cells must be nonempty integer vectors")
        indexes = np.concatenate(self.cells)
        self.n = len(indexes)
        if not np.array_equal(np.sort(indexes), np.arange(self.n)):
            raise ValueError("native owners must cover the shared cells exactly once")
        self.cells = tuple(c.astype(np.intp, copy=True) for c in self.cells)
        self.timeout_s = timeout_s
        self.channels = []
        self.workers = []
        self.closed = False
        self._running = False
        context = get_context(start_method)
        try:
            for _, initialize in settings:
                parent, child = context.Pipe()
                process = context.Process(target=_worker, args=(child, parent, initialize, provenance))
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self.channels.append(parent)
                self.workers.append(process)
            replies = self._receive(self.channels)
            self._values(replies, "ready")
            identities = [replies[ch][1] for ch in self.channels]
            if any(item[0] != len(c) for item, c in zip(identities, self.cells, strict=True)):
                raise ValueError("native workers initialized a different cell assignment")
            clocks = {row[2] for row in identities}
            bases = {row[1] for row in identities}
            if len(clocks) != 1 or len(bases) != 1 or not all(isfinite(t) and t >= 0. for t in clocks):
                raise ValueError("native workers must share components and the absolute clock")
            self.time = clocks.pop()
            self.components = bases.pop()
            self.identities = tuple(row[3] for row in identities)
            if provenance:
                shards = [item[4] for item in identities]
                self.modes = self._assemble([{"modes": r[0]} for r in shards])["modes"]
                self.observed_phases = tuple(shards[0][2])
                if any(tuple(r[2]) != self.observed_phases for r in shards):
                    raise ValueError("native workers have different observation axes")
                self.deck = json.dumps({"format": "phreeqcrm_sharded_input",
                    "shards": [{"cells": c.tolist(), "deck": r[1]}
                               for c, r in zip(self.cells, shards, strict=True)]}, ensure_ascii=False)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def identity(self):
        return {"layout": "persistent_processes", "components": list(self.components),
                "n": self.n, "workers": list(self.identities)}

    def _receive(self, channels):
        pending = set(channels)
        replies = {}
        deadline = monotonic() + self.timeout_s
        while pending:
            ready = wait(pending, timeout=max(0., deadline-monotonic()))
            if not ready:
                raise TimeoutError("native worker reply timeout")
            for channel in ready:
                replies[channel] = channel.recv()
                pending.remove(channel)
        return replies

    @staticmethod
    def _values(replies, expected):
        if any(op != expected for op, _ in replies.values()):
            raise RuntimeError(f"native workers expected {expected}: " + ", ".join(op for op, _ in replies.values()))
        return [payload for _, payload in replies.values()]

    def _check_open(self):
        if self.closed:
            raise RuntimeError("native process round is closed")
        if self._running:
            raise RuntimeError("a native trial is already awaiting validation")

    def _assemble(self, shards):
        keys = set(shards[0])
        if any(set(row) != keys for row in shards):
            raise ValueError("native workers returned different fields")
        output = {}
        for name, first in shards[0].items():
            if not isinstance(first, np.ndarray) or first.ndim < 1:
                raise ValueError("native result fields must use a leading cell axis")
            combined = np.empty((self.n, *first.shape[1:]), dtype=first.dtype)
            for cells, shard in zip(self.cells, shards, strict=True):
                field = shard[name]
                if (field.shape != (len(cells), *first.shape[1:]) or field.dtype != first.dtype):
                    raise ValueError(f"native result field shape or dtype differs: {name}")
                combined[cells] = field
            output[name] = combined
        return output

    def _finish(self, channels, op, reply, time_s):
        for channel in channels:
            channel.send((op, None))
        acknowledgements = self._values(self._receive(channels), reply)
        if any(t != time_s for t in acknowledgements):
            raise RuntimeError("native workers left the synchronized clock")

    def run(self, concentration, end_s, dt_s, *, validate: Callable | None = None):
        self._check_open()
        if self.multirate and not (end_s == self.time == 0. and dt_s == 0.):
            raise ValueError("fixed multirate workers must advance through a shared interval")
        self._running = True
        try:
            return self._run(concentration, end_s, dt_s, validate)
        finally:
            self._running = False

    def _run(self, concentration, end_s, dt_s, validate):
        c = np.asarray(concentration, dtype=float)
        if c.shape != (self.n, len(self.components)) or not np.isfinite(c).all():
            raise ValueError("invalid shared reaction concentrations")
        if not isfinite(end_s) or not isfinite(dt_s) or dt_s < 0. or end_s < self.time:
            raise ValueError("invalid synchronized reaction time")
        clock_roundoff = 8 * np.finfo(float).eps * max(1., abs(end_s), abs(self.time))
        if abs((end_s-self.time)-dt_s) > clock_roundoff:
            raise ValueError("reaction duration disagrees with the synchronized clock")
        try:
            for channel, cells in zip(self.channels, self.cells, strict=True):
                channel.send(("trial", (c[cells], end_s, dt_s)))
            replies = self._receive(self.channels)
        except BaseException:
            self.close()
            raise
        if any(op == "fatal" for op, _ in replies.values()):
            self.close()
            raise RuntimeError("native worker could not restore its rejected trial")
        pending = [channel for channel in self.channels if replies[channel][0] == "trial"]
        try:
            failures = [message for op, message in replies.values() if op != "trial"]
            if failures:
                raise ValueError("native trial rejected: " + "; ".join(map(str, failures)))
            fields = self._assemble([replies[channel][1] for channel in self.channels])
            if validate is not None:
                for field in fields.values():
                    field.flags.writeable = False
                validate(MappingProxyType(fields))
                for field in fields.values():
                    field.flags.writeable = True
        except BaseException:
            try:
                self._finish(pending, "rollback", "rolled_back", self.time)
            except BaseException:
                self.close()
                raise
            raise
        try:
            self._finish(pending, "commit", "committed", end_s)
        except BaseException:
            self.close()
            raise
        self.time = end_s
        return fields

    def advance_frozen(self, graph, concentration, start_s, stop_s, *, time_origin_s=0.,
                       validate=None, observe_transport=None):
        """Stage shared frozen transport and one synchronized reaction tick.

        The caller publishes returned inlet/outlet amounts only after commit.
        An optional transport observer records work whether or not chemistry
        is subsequently accepted.
        """
        self._check_open()
        if (not 0. <= start_s < stop_s <= graph.duration or not isfinite(time_origin_s)
                or time_origin_s < 0. or time_origin_s+start_s != self.time):
            raise ValueError("shared transport and native clocks differ")
        if graph.size != len(self.components) or len(graph.grid.water_m3) != self.n:
            raise ValueError("shared transport and native field dimensions differ")
        if any(start_s < event < stop_s for event in graph.events):
            raise ValueError("split native rounds at prescribed boundary events")
        transported, inlet, outlet, count = graph.advance(concentration, start_s, stop_s,
                                                             observe_transport=observe_transport)
        def precommit(fields):
            if validate is not None:
                for array in (transported, inlet, outlet):
                    array.flags.writeable = False
                try:
                    validate(transported, inlet, outlet, fields)
                finally:
                    for array in (transported, inlet, outlet):
                        array.flags.writeable = True
        fields = self.run(transported, time_origin_s+stop_s, stop_s-start_s,
                          validate=precommit if validate is not None else None)
        return fields, inlet, outlet, count

    def cadences_at(self, time_s):
        """Return the registered per-owner rates at the start of the interval."""
        return active_reaction_rates(self.cadences, self.cadence_events, time_s)

    def advance_frozen_multirate(self, graph, concentration, start_s, stop_s, *, time_origin_s=0.,
                                 validate_tick=None, validate_interval=None, observe_transport=None):
        """Advance one shared interval with fixed native ownership and atomic rollback.

        Each validator sees read-only arrays. Tick validation receives only the
        owners due at that tick. The interval validator sees synchronized fields
        and the aggregate boundary ledger. Any exception discards the full interval.
        """
        self._check_open()
        c = np.asarray(concentration, dtype=float)
        previous = self.time
        if (c.shape != (self.n, len(self.components)) or not np.isfinite(c).all()
                or graph.size != len(self.components) or len(graph.grid.water_m3) != self.n
                or not 0. <= start_s < stop_s <= graph.duration or not isfinite(time_origin_s)
                or time_origin_s < 0. or time_origin_s+start_s != previous):
            raise ValueError("invalid shared interval input or clock")
        if any(start_s < event < stop_s for event in graph.events):
            raise ValueError("split native rounds at prescribed boundary events")
        begin = time_origin_s + start_s
        end = time_origin_s + stop_s
        if any(begin < event < end for event, _ in self.cadence_events):
            raise ValueError("split native rounds at registered cadence events")
        rates = self.cadences_at(begin)
        ticks = max(rates)
        clock = np.linspace(start_s, stop_s, ticks+1)
        physical = time_origin_s + clock
        if not np.isfinite(physical).all() or np.any(np.diff(physical) <= 0.):
            raise ValueError("shared tick spacing cannot be resolved on the absolute clock")
        strands = [(ch, cells, ticks//n) for ch,cells,n in
                   zip(self.channels,self.cells,rates,strict=True)]
        self._running = True
        try:
            try:
                self._finish(self.channels, "interval_begin", "interval_ready", previous)
            except BaseException:
                self.close()
                raise
            try:
                incoming = np.zeros(graph.size)
                outgoing = np.zeros(graph.size)
                count = 0
                c = c.copy()
                for i in range(1,ticks+1):
                    c,inc,out,num = graph.advance(c, float(clock[i-1]), float(clock[i]),
                                                 observe_transport=observe_transport)
                    incoming += inc
                    outgoing += out
                    count += num
                    due = [(ch,cells) for ch,cells,stride in strands if i%stride == 0]
                    if not due:
                        continue
                    for ch,cells,stride in strands:
                        if i%stride == 0:
                            ch.send(("interval_tick",(c[cells],float(physical[i]),
                                                         float(clock[i]-clock[i-stride]))))
                    replies = self._receive([ch for ch,_ in due])
                    self._values(replies,"interval_tick")
                    shards = [replies[ch][1] for ch,_ in due]
                    for (_,cells),fields in zip(due,shards,strict=True):
                        after = fields["c"]
                        if after.shape != c[cells].shape or not np.isfinite(after).all():
                            raise ValueError("native interval returned invalid concentrations")
                        if validate_tick is not None:
                            before = c[cells]
                            before.flags.writeable = False
                            for field in fields.values():
                                field.flags.writeable = False
                            validate_tick(cells.copy(),before,MappingProxyType(fields),float(physical[i]))
                        c[cells] = after
                fields = self._assemble(shards)
                if validate_interval is not None:
                    for array in (*fields.values(),incoming,outgoing):
                        array.flags.writeable = False
                    validate_interval(MappingProxyType(fields),incoming,outgoing)
                    for array in (*fields.values(),incoming,outgoing):
                        array.flags.writeable = True
            except BaseException:
                try:
                    self._finish(self.channels,"rollback","rolled_back",previous)
                except BaseException:
                    self.close()
                    raise
                raise
            try:
                self._finish(self.channels,"commit","committed",float(physical[-1]))
            except BaseException:
                self.close()
                raise
            self.time = float(physical[-1])
            return fields,incoming,outgoing,count
        finally:
            self._running = False

    def _checkpoint_groups(self):
        # The checksum binds all wet-cell owners and their fixed cadence.
        return tuple((cells, cadence, _CheckpointOwner(self, channel, len(cells), identity))
                     for cells, channel, identity, cadence in
                     zip(self.cells, self.channels, self.identities, self.cadences, strict=True))

    def checkpoint_frozen(self, path, graph, clock, step, arrays, ledger, *, time_origin_s=0.):
        """Publish an immutable checkpoint after all committed shards are saved."""
        self._check_open()
        destination = Path(path).absolute()
        try:
            with _path_lock(destination):
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError(destination)
                with TemporaryDirectory(dir=destination.parent, prefix=".native-round-") as directory:
                    staged = Path(directory)/"checkpoint"
                    receipt = group_checkpoint.save(staged, graph, self._checkpoint_groups(), clock, step,
                                                    arrays, ledger, time_origin_s=time_origin_s,
                                                    cadence_schedule_sha256=self.cadence_schedule_sha256)
                    staged.rename(destination)
        except (EOFError, OSError, RuntimeError) as error:
            if not isinstance(error, FileExistsError):
                self.close()
            raise
        return receipt

    def restore_frozen(self, path, graph, clock, step, *, time_origin_s=0., uniform_source_sha256=None, uniform_source_identities=None):
        """Continue in fresh workers with identical ownership and native models."""
        self._check_open()
        if self.time != 0.:
            raise ValueError("restore requires fresh native workers")
        groups = self._checkpoint_groups()
        try:
            if uniform_source_sha256 is None:
                arrays, ledger = group_checkpoint.restore(path, graph, groups, clock, step,
                                                           time_origin_s=time_origin_s,
                                                           cadence_schedule_sha256=self.cadence_schedule_sha256)
            else:
                if time_origin_s!=0. or self.cadence_events or not hasattr(self,'modes') or not set(np.unique(self.modes))<={
                        'equilibrium','inert','inactive'}:
                    raise ValueError('uniform native restore requires a pinned equilibrium-only model')
                arrays, ledger, self.uniform_restart_evidence = group_checkpoint.restore_uniform_refinement(
                    path,graph,groups,clock,step,source_sha256=uniform_source_sha256,
                    source_identities=uniform_source_identities)
            self.time = float(time_origin_s+clock[step])
            if any(owner.time != self.time for _, _, owner in groups):
                raise RuntimeError("restored workers disagree with the shared clock")
            return arrays, ledger
        except BaseException:
            self.close()
            raise

    def concentration(self):
        self._check_open()
        try:
            for channel in self.channels:
                channel.send(("concentration", None))
            replies = self._receive(self.channels)
            shards = [dict(c=replies[ch][1]) for ch in self.channels]
            self._values(replies, "concentration")
            return self._assemble(shards)["c"]
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        self.closed = True
        for channel in self.channels:
            try:
                channel.send(("stop", None))
            except OSError:
                pass
            channel.close()
        for process in self.workers:
            process.join(timeout=.3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=.5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
