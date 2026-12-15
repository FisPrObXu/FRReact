"""Cumulative charge admission for class-material histories with a versioned policy."""
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

from project_results.store import _path_lock, _write_json
from . import charge_policy, reaction_partitions


class Rejected(ValueError):
    def __init__(self, kind, record):
        self.kind, self.record = kind, record
        super().__init__(f'{kind}: ' + json.dumps(record, allow_nan=False))


class ReplayFromParent(Exception):
    """The registered parent can be reopened for the reserved strict replay."""


def read_solution(path, n):
    """Read the three SOLUTION_RAW fields in native reactor order, after any bath exchange."""
    values = np.empty((n, 3))
    seen = np.zeros((n, 3), dtype=bool)
    owners = np.zeros(n, dtype=bool)
    columns = {b'-mu': 0, b'-mass_water': 1, b'-cb': 2}
    cell = None
    with path.open('rb') as raw:
        stream = gzip.GzipFile(fileobj=raw) if raw.peek(2)[:2] == b'\x1f\x8b' else raw
        with stream:
            for line in stream:
                words = line.split(None, 2)
                if not words:
                    continue
                if words[0].endswith(b'_RAW') or words[0] == b'END':
                    cell = None
                    if words[0] == b'SOLUTION_RAW':
                        cell = int(words[1])
                        if not 0 <= cell < n or owners[cell]:
                            raise ValueError('Duplicate or out-of-range native charge cell')
                        owners[cell] = True
                elif cell is not None and words[0] in columns:
                    col = columns[words[0]]
                    if seen[cell, col]:
                        raise ValueError('Duplicate native charge quantity')
                    values[cell, col] = float(words[1])
                    seen[cell, col] = True
    if (not seen.all() or not np.isfinite(values).all()
            or np.any(values[:, 0] < 0) or np.any(values[:, 1] <= 0)):
        raise ValueError('Incomplete or invalid native charge solution')
    return values


def local_solution(engine):
    with TemporaryDirectory(prefix='frreact-native-charge-') as folder:
        path = engine._write_native_dump(Path(folder) / 'solution.raw')
        return read_solution(path, engine.n)


def solution(engine):
    if hasattr(engine, 'ranges'):
        parts = engine.exchange('charge_solution', [() for _ in engine.ranges])
        return reaction_partitions.join_cells(parts, engine.ranges)
    return local_solution(engine)


def knobs(engine, mode):
    if hasattr(engine, 'ranges'):
        engine.exchange('charge_knobs', [(mode,) for _ in engine.ranges])
    else:
        charge_policy.set_knobs(engine, mode)


def amounts(native, inverse):
    native = np.asarray(native)
    if (native.shape != (len(inverse), 3) or not np.isfinite(native).all()
            or np.any(native[:, 0] < 0) or np.any(native[:, 1] <= 0)):
        raise ValueError('Invalid archived native charge quantities')
    kg = native[:, 1] * inverse
    return fsum(kg), fsum(2 * native[:, 0] * kg), fsum(native[:, 2] * inverse)


def initial(native, inverse):
    water, z2, charge = amounts(native, inverse)
    return dict(W_A0_kg=water, Z2_A0=z2, Q_A0_mol_eq=charge, Z2_end=z2, signed_residual_mol_eq=0.)


def frozen_budget(parent):
    return charge_policy.budget(parent['W_A0_kg'], parent['Z2_A0'], parent['Z2_end'])


def trial(parent, frozen, native, inverse, incoming, outgoing):
    _, z2, q = amounts(native, inverse)
    expected = fsum((parent['Q_A0_mol_eq'], incoming, -outgoing))
    result = charge_policy.diagnostic(frozen, q, expected, parent['signed_residual_mol_eq'], z2)
    return result | dict(Q_A0_mol_eq=parent['Q_A0_mol_eq'])


def local_check(q):
    if q.ndim != 2 or q.shape[1] != 3 or not np.isfinite(q).all() or np.any(q[:, 2] <= 0):
        raise ValueError('Invalid strict local reaction charge ledger')
    frac = np.abs(q[:, 1] - q[:, 0]) / (charge_policy.POLICY['strict_local_floor_mol_eq_per_kg'] * q[:, 2])
    cell = int(np.argmax(frac))
    record = dict(cell=cell, max_local_fraction=float(frac[cell]), submitted_mol_eq=float(q[cell,0]),
                  reacted_mol_eq=float(q[cell,1]), solvent_kg=float(q[cell,2]))
    if frac[cell] > 1:
        raise Rejected('STRICT_LOCAL_CHARGE', record)
    return record


def native_endpoint(folder, inverse):
    """Reopen a native checkpoint independently of the per-update sample in memory."""
    meta = json.loads((folder / 'checkpoint.json').read_bytes())
    if meta['n'] != len(inverse):
        raise ValueError('Native charge checkpoint coverage differs')
    if 'shards' not in meta:
        return read_solution(folder / 'engine.raw', len(inverse))
    meta = reaction_partitions.read_index(folder)
    ranges = [(s['start'], s['stop']) for s in meta['shards']]
    parts = [read_solution(folder / f'rank-{rank:03d}' / 'engine.raw', b-a)
             for rank, (a, b) in zip(reaction_partitions.worker_ranks(meta), ranges, strict=True)]
    return reaction_partitions.join_cells(parts, ranges)


def check_interval(doc, parent, incoming, outgoing, count, end):
    """Match the accepted updates to their physical interval and boundary ledger."""
    charge_policy.require_policy(doc['policy'])
    rows = doc['updates']
    if (doc['mode'] not in ('regular', 'strict') or len(rows) != count or not count
            or rows[-1]['end_s'] != end or rows[-1]['incoming_mol_eq'] != incoming
            or rows[-1]['outgoing_mol_eq'] != outgoing):
        raise ValueError('Charge ledger disagrees with stage clock, inputs, outputs or update count')
    for i,row in enumerate(rows):
        if (row['start_s'] != (doc['start_s'] if i == 0 else rows[i-1]['end_s'])
                or row['end_s'] < row['start_s'] or (end > doc['start_s'] and row['end_s']==row['start_s'])):
            raise ValueError('Charge update intervals are discontinuous')
    if parent is None and (count != 1 or doc['start_s'] != 0 or end != 0 or incoming != 0 or outgoing != 0):
        raise ValueError('The initial native charge reference is inconsistent')


def verify(folder, doc, inverse, parent, incoming, outgoing, count, end):
    """Recalculate every admitted update, including its start scale, from native source arrays."""
    check_interval(doc,parent,incoming,outgoing,count,end)
    rows = doc['updates']
    endpoint = native_endpoint(folder / 'native', inverse)
    with np.load(folder / 'charge_inputs.npz', allow_pickle=False) as source:
        expected_files = set()
        for i, row in enumerate(rows):
            key = f'update-{i}'
            expected_files.add(key)
            native = source[key]
            if parent is None:
                parent = initial(native, inverse)
            # Rebuild the signed balance and its reference without calling the run-time trial.
            _, z2, charge = amounts(native, inverse)
            observed = frozen_budget(parent)
            target = fsum((parent['Q_A0_mol_eq'], row['incoming_mol_eq'], -row['outgoing_mol_eq']))
            error = charge - target
            if abs(error) > observed['threshold_mol_eq']:
                raise ValueError('Independent cumulative charge exceeds its frozen start budget')
            observed.update(Q_A0_mol_eq=parent['Q_A0_mol_eq'], Q_state_mol_eq=charge, Q_expected_mol_eq=target,
                Z2_end=z2, signed_residual_mol_eq=error, increment_mol_eq=error-parent['signed_residual_mol_eq'],
                threshold_fraction=abs(error)/observed['threshold_mol_eq'], charge_residual_over_Z2=error/z2 if z2 else None)
            if observed != row['cumulative']:
                raise ValueError('Cumulative charge record differs from native per-update readback')
            if doc['mode'] == 'strict':
                local = f'local-{i}'
                expected_files.add(local)
                cells = source[local]
                if cells.shape != (len(inverse),3) or local_check(cells) != row['local']:
                    raise ValueError('Strict cell charge ledger differs on readback')
            parent = observed
        if set(source.files) != expected_files or not np.array_equal(native, endpoint):
            raise ValueError('Charge source coverage or final native solution differs from its checkpoint')
    return parent


def checkpoint_header(row, meta, cells):
    if row['time_s'] != meta['time_s'] or meta['n'] != cells:
        raise ValueError('Charge checkpoint disagrees with the native clock or cell coverage')
    doc=row['cumulative_charge']
    expected=None if row['chemistry_mode']=='frozen' else native_controls(doc['mode'])
    if doc['native_knobs'] != expected:
        raise ValueError('Recorded native settings differ from the declared charge mode')
    return meta['components'].index('Charge')


def verify_checkpoint(folder, inverse, parent):
    row = json.loads((folder / 'ledger.json').read_bytes())
    meta = json.loads((folder / 'native/checkpoint.json').read_bytes())
    col = checkpoint_header(row,meta,len(inverse))
    with np.load(folder / 'state.npz', allow_pickle=False) as state:
        incoming, outgoing = float(state['inlet'][col]), float(state['outlet'][col])
    return verify(folder, row['cumulative_charge'], inverse, parent, incoming, outgoing,
                  (row['reaction_updates'] or {'count':1})['count'], row['time_s'])


def identity(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def native_controls(mode):
    return dict(zip(charge_policy.KNOB_NAMES,charge_policy.MODES['balance' if mode=='strict' else 'regular'],strict=True))


def finish_recovery(project_dir, key, digest):
    if not isinstance(key,str) or len(key)!=64 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Invalid strict recovery event')
    path=project_dir/'model/class_charge_recovery'/(key+'.json')
    with _path_lock(path):
        doc=json.loads(path.read_bytes())
        if doc['event']!=key or doc['policy']!=charge_policy.VERSION:
            raise ValueError('Strict replay lost its reservation')
        if doc['status']=='accepted' and doc['accepted_checkpoint']==digest:
            return
        if doc['status']!='reserved':
            raise ValueError('Conflicting strict replay endpoint')
        doc.update(status='accepted',accepted_checkpoint=digest)
        _write_json(path,doc)


PUBLICATION = 'class_charge_publication.json'


def register_snapshot(store, project, run, receipt, *, just_saved=False, already_committed=False):
    index=receipt['stage_index']
    if type(index) is not int or index<0 or receipt['run']!=run:
        raise ValueError('Invalid audited snapshot publication')
    folder=store.run_dir(project,run)/'fields'/f'stage-{index:02d}'
    names={'state.npz','ledger.json','charge_inputs.npz',*('native/'+n for n in reaction_partitions.members(folder/'native'))}
    if set(receipt['members'])!=names:
        raise ValueError('Invalid audited snapshot member set')
    if not already_committed:
        # The saving process already digested its private files before the
        # directory rename. A recovery process reads and verifies the files itself.
        if just_saved:
            entries=[dict(path=f'fields/{folder.name}/{name}',kind='stage_snapshot',
                          sha256=receipt['members'][name],size_bytes=(folder/name).stat().st_size)
                     for name in sorted(names)]
        else:
            entries=[store._describe_artifact(project,run,folder/name,'stage_snapshot') for name in sorted(names)]
            if any(e['sha256']!=receipt['members'][e['path'].split('/',2)[2]] for e in entries):
                raise ValueError('A saved snapshot changed before publication')
        store._commit_artifacts(project,run,entries,replace=False)
        store.update_run(project,run,completed_stage_index=index)
    if receipt.get('strict_event'):
        finish_recovery(store.project_dir(project),receipt['strict_event'],receipt['members']['native/checkpoint.json'])


def resume_publication(reg, run):
    """Finish a checked stage if the process stopped between native publication and registration."""
    from geochemistry.v200.simulation import registered_input
    store,project=reg.store,reg.project_id
    manifest=store.read_manifest(project,run)
    index=manifest.get('completed_stage_index')
    artifact='diagnostics/'+PUBLICATION
    if not any(a['path']==artifact for a in manifest['artifacts']):
        return index
    _,path=registered_input(reg,run,artifact)
    receipt=json.loads(path.read_bytes())
    pos=receipt['stage_index']
    if type(pos) is not int or (pos!=index and pos!=(0 if index is None else index+1)):
        raise ValueError('Audited publication diverges from the last accepted parent')
    folder=store.run_dir(project,run)/'fields'/f'stage-{pos:02d}'
    if folder.is_dir():
        register_snapshot(store,project,run,receipt,already_committed=pos==index)
        return pos
    if pos==index:
        raise ValueError('Published class checkpoint is missing')
    return index


class Recovery:
    """One strict replay per physical interval. A process restart consumes the same budget."""
    def __init__(self, project_dir, physical, attempt):
        self.key = identity(physical)
        self.path = project_dir / 'model/class_charge_recovery' / (self.key + '.json')
        self.attempt = attempt
        self.source = {k:physical[k] for k in ('parent','start_s','end_s','forcing')}
        self.mode = 'regular'
        self.lock = ExitStack()

    def _read(self):
        doc = json.loads(self.path.read_bytes())
        if doc['event'] != self.key or doc['policy'] != charge_policy.VERSION:
            raise ValueError('Charge replay identity conflict')
        return doc

    def enter(self, resources):
        from .supply_recovery import MAX_REQUEUES, RecoveryStop
        if not self.path.exists():
            return
        # Keep competing restarts from advancing a strict trial concurrently.
        resources.callback(self.lock.close)
        self.lock.enter_context(_path_lock(self.path.with_suffix('.execution'),wait_for_slot=True))
        with _path_lock(self.path):
            doc = self._read()
            if doc['status'] == 'accepted':
                return
            if doc['status'] == 'stopped':
                raise RecoveryStop('STRICT_REPLAY_EXHAUSTED', window=self.key)
            if doc['status'] != 'reserved':
                raise ValueError('Unknown charge replay state')
            if len(doc['strict_starts']) >= 1 + MAX_REQUEUES:
                doc.update(status='stopped', stop_reason='NO_PHYSICAL_PROGRESS')
                _write_json(self.path, doc)
                raise RecoveryStop('NO_PHYSICAL_PROGRESS', window=self.key)
            doc['strict_starts'].append(self.attempt)
            _write_json(self.path, doc)
            self.mode = 'strict'

    def reject(self, error):
        from .supply_recovery import RecoveryStop
        with _path_lock(self.path):
            proof = dict(reason=error.kind, record=error.record, attempt=self.attempt)
            if self.path.exists():
                doc = self._read()
                if doc['status']=='reserved' and self.mode=='regular':
                    raise ReplayFromParent() from error
                if doc['status'] in ('accepted','stopped'):
                    raise RecoveryStop('STRICT_REPLAY_EXHAUSTED',window=self.key) from error
                doc.update(status='stopped', last_rejection=proof, stop_reason='STRICT_REPLAY_EXHAUSTED')
                _write_json(self.path, doc)
                raise RecoveryStop('STRICT_REPLAY_EXHAUSTED', window=self.key) from error
            doc = dict(event=self.key, policy=charge_policy.VERSION, status='reserved',
                       physical_source=self.source, strict_starts=[], first_rejection=proof)
            _write_json(self.path, doc)
        raise ReplayFromParent() from error

class Stage:
    def __init__(self, workspace, inverse, parent, start, recovery=None):
        self.path = workspace / 'charge_inputs.npz'
        self.path.unlink(missing_ok=True)
        self.inverse = inverse
        self.parent = parent
        self.current = parent
        self.frozen = frozen_budget(parent) if parent else None
        self.recovery = recovery
        mode = recovery.mode if recovery else 'regular'
        self.doc = dict(policy=charge_policy.POLICY, mode=mode, start_s=start, updates=[])
        if recovery:
            self.doc['physical_event'] = recovery.key
            self.doc['attempt'] = recovery.attempt
        self.local = None

    def observe(self, engine, end, incoming, outgoing):
        native = solution(engine)
        i = len(self.doc['updates'])
        previous = self.current if self.current is not None else initial(native, self.inverse)
        record = trial(previous, self.frozen or frozen_budget(previous), native, self.inverse, incoming, outgoing)
        row = dict(start_s=self.doc['updates'][-1]['end_s'] if i else self.doc['start_s'],
                   end_s=end, incoming_mol_eq=incoming, outgoing_mol_eq=outgoing, cumulative=record)
        if record['threshold_fraction'] > 1:
            raise Rejected('CUMULATIVE_CHARGE', row)
        arrays = {f'update-{i}':native}
        if self.doc['mode'] == 'strict':
            if self.local is None:
                raise ValueError('Missing strict local charge ledger')
            row['local'] = local_check(self.local)
            arrays[f'local-{i}'] = self.local
        with zipfile.ZipFile(self.path, 'a', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for key, array in arrays.items():
                with archive.open(key + '.npy', 'w', force_zip64=True) as member:
                    np.lib.format.write_array(member, array, allow_pickle=False)
        self.doc['updates'].append(row)
        self.current = record
        self.frozen = frozen_budget(record)
        self.local = None
