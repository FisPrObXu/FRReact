"""Stop at the rejected Darcy or static bath solve of an initial CT trial.

No scheduler, rolling store, stage loop, storage transfer or catalog writes.
"""
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
from time import perf_counter
from uuid import uuid4

import numpy as np
from frreact_desktop import paths
from frreact_desktop.core import gem_queue
from geochemistry.v250 import gem_conditions, gem_design, gem_numerics
from geochemistry.v250.ct_inlet import put
from geochemistry.v250.ct_verification_store import hashfile, load
from geochemistry.v250.gem_production import Grid, archive_linear_failure
from geochemistry.v250.gem_system import fingerprint, require
from geochemistry.v250.petsc_coupling import LinearDivergence, linear_world

BASE = paths.VAR_DIR/'diagnostics/gem-pressure'
EQUATION = 'class_darcy_pressure'
STORAGE = 'static_storage_bath'


class _Snapshot:
    """Only the read methods needed to revalidate an immutable registered request."""
    def __init__(self, db):
        self.db = db

    def get_run(self, rid):
        return self.db.execute('SELECT * FROM runs WHERE id=?', (rid,)).fetchone()

    def run_params(self, rid):
        return json.loads(self.get_run(rid)['params_json'])

    def scalar(self, query, args):
        return self.db.execute(query, args).fetchone()[0]


def source(rid, equation=EQUATION):
    require(equation in (EQUATION, STORAGE), 'Unknown diagnostic equation')
    uri = paths.CATALOG_PATH.resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        cat = _Snapshot(db)
        row = cat.get_run(rid)
        require(row and row['status']=='FAILED' and row['accepted_s'] is None and
                not row['parent_checkpoint'] and not row['parent_run_id'], 'Expected a failed independent start')
        path = Path(row['output_dir'])
        require(path == gem_queue.ROOT/row['identity_hash'] and not path.is_symlink(), 'Unexpected CT directory')
        require(not (path/'checkpoints/HEAD.json').exists() and not (path/'pause-after-commit').exists()
                and not (path/'endpoints').exists(), 'Cannot inspect a committed or paused request')
        require(not db.execute('SELECT 1 FROM run_stages WHERE run_id=? AND '
                "(accepted_s IS NOT NULL OR coalesce(checkpoint,'')!='')", (rid,)).fetchone(),
                'A feed stage has already started')
        req = gem_queue.registered(cat, rid)
        model = req['plan']['model']
        require(model['ranks']==cat.run_params(rid)['mpi_ranks']==30 and
                model.get('numerics','strict')=='strict', 'Expected a strict 30-rank request')
        events = [json.loads(line) for line in (path/'ledger.jsonl').read_text().splitlines()]
        require(events and all(e['task']==rid and e['checkpoint'] is None and
                e['accepted_s']==e['trial_s']==0 for e in events), 'Not an isolated zero-time rejection')
        last = load(path/'status.json')
        require(last==events[-1] and last['event']=='REJECTED' and last['failed_phase']=='close_grid'
                and last['error'].startswith(equation+' '), 'Unexpected initial rejection')
        return req


class _PressureReturned(Exception):
    """Stop as soon as the pressure solver returns, before computing any flux."""


class PressureCapture:
    """Observe the diagnostic KSP without changing its method or stopping test."""
    capture = None
    equation = EQUATION

    def _assemble(self, option, part):
        ownership = super()._assemble(option, part)
        # All ranks build the KSP. Use PETSc's own buffer, reset on each RHS.
        # Only rank zero has the diagnostic path, so do not branch on it here.
        if option[1]:
            self.ksp.setConvergenceHistory(self.ksp.getTolerances()[-1]+1, reset=True)
        return ownership

    def operator(self, matrix, name, *, symmetric=False):
        solve, record = super().operator(matrix, name, symmetric=symmetric)
        if self.capture is None or name != self.equation:
            return solve, record

        def observe(rhs):
            try:
                step = solve(rhs)
            except LinearDivergence as exc:
                self._snapshot(rhs, exc.estimate)
                raise
            self._snapshot(rhs, step)
            return step

        return observe, record

    def _snapshot(self, rhs, step):
        # Refinement overwrites its RHS in place. Keep the physical vectors and
        # the scaled iteration history separate, including a rejected last call.
        ksp = self.ksp
        norm = ksp.getNormType()
        label = next((key for key in ('PRECONDITIONED','UNPRECONDITIONED','NATURAL','NONE')
                      if getattr(ksp.NormType, key) == norm), str(norm))
        self._calls.append(dict(rhs=rhs.copy(), correction=step.copy(),
                                history=ksp.getConvergenceHistory().copy(), norm=label,
                                iterations=ksp.getIterationNumber(), reason=int(ksp.getConvergedReason()),
                                ksp=ksp.getType(), pc=ksp.getPC().getType(), tolerances=ksp.getTolerances()))

    def _write_calls(self, record):
        if not self._calls:
            return
        record['corrections'] = files = []
        for n, call in enumerate(self._calls, 1):
            path = self.capture/f'correction-{n:02d}.npz'
            with path.open('xb') as f:
                np.savez_compressed(f, **call)
            files.append(dict(file=path.name, sha256=hashfile(path)))

    def solve(self, matrix, rhs, name, *, symmetric=False):
        if self.capture is None:
            return super().solve(matrix, rhs, name, symmetric=symmetric)
        require(name==self.equation and symmetric and rhs.ndim==1, 'Unexpected post-reaction equation')
        # Static bath assembly returns CSC. Persist the same canonical CSR as
        # the distributed operator and refinement kernel, even on rejection.
        matrix = matrix.tocsr(copy=True)
        matrix.sum_duplicates()
        matrix.sort_indices()
        folder = self.capture
        self._calls = []
        with (folder/'system.npz').open('xb') as f:
            np.savez_compressed(f, indptr=matrix.indptr, indices=matrix.indices,
                                data=matrix.data, shape=matrix.shape, rhs=rhs)
        try:
            x, record = super().solve(matrix, rhs, name, symmetric=True)
        except LinearDivergence as exc:
            put(folder/'failure.json', {'error':str(exc),exc.archive_key:archive_linear_failure(folder,exc)})
            self._write_calls(exc.record)
            put(folder/'linear.json', exc.record)
            raise
        self._write_calls(record)
        put(folder/'linear.json', record)
        with (folder/('potential.npy' if name==STORAGE else 'pressure.npy')).open('xb') as f:
            np.save(f, x, allow_pickle=False)
        raise _PressureReturned


class _SavedContacts:
    """Reuse DBRs only after matching their parent to a rejected trial's signed summary."""
    def __init__(self, original, saved, contact, donor=None):
        self.original = original
        self.saved = saved
        self.contact = contact
        self.donor = donor

    def execute(self, world, folder):
        self.contact.parent.check_head()
        native = self.saved/'trial/reaction/native'
        reference = self.contact.reference
        if self.donor is not None:
            reference = dict(reference,request=self.donor.name)
        require(load(native/'parent.json')==reference,
                'Saved native contacts have another parent')
        require(load(self.saved/'trial/interval.json')==load(folder.parent/'interval.json'),
                'Changed diagnostic interval')
        with np.load(self.saved/'trial/contact.npz') as old, np.load(folder.parent/'contact.npz') as new:
            for key in ('aq','solid_mol'):
                require(np.array_equal(old[key],new[key]), 'Changed initial inventory')
        matches = []
        for path in self.original.glob('rejected-*/reaction-chemical.json'):
            meta = load(path)
            if meta['controls']==self.contact.reference and meta['sources']==self.contact.sources:
                matches.append(path)
        require(len(matches)==1, 'Need one matching rejected chemistry certificate')
        certificate = matches[0]
        target = folder/'native'
        summary = certificate.with_name('native-chemical.json')
        require(hashfile(summary)==load(certificate)['native'], 'Invalid chemistry certificate')
        if self.donor is not None:
            # The new failed trial has its own genuine parent and summary.
            # Require every field other than request ID to match the donor.
            donor = [p for p in self.donor.glob('rejected-*/reaction-chemical.json')
                     if load(p)==dict(load(certificate), controls=reference)]
            require(len(donor)==1 and hashfile(donor[0].with_name('native-chemical.json'))==hashfile(summary),
                    'Different donor chemistry certificate')
            parent = certificate.with_name('native-parent.json')
            require(load(parent)==self.contact.reference, 'Wrong storage trial parent')
            shutil.copytree(native, target, ignore=lambda path, names:
                            ['parent.json'] if Path(path)==native else [])
            shutil.copyfile(parent, target/'parent.json')
            put(folder.parent/'chemistry-origin.json', dict(donor=self.donor.name,
                source_parent=hashfile(native/'parent.json'), target_parent=hashfile(parent),
                source_certificate=hashfile(donor[0]), target_certificate=hashfile(certificate),
                native_summary=hashfile(summary)))
        else:
            shutil.copytree(native, target)
        shutil.copyfile(summary, target/'chemical.json')
        shutil.copyfile(certificate, folder/'chemical.json')

    def readback(self, world, folder):
        # Standard cold readback checks every row signature and original contact budget.
        return self.contact.readback(world, folder)


class PressureGrid(Grid):
    saved = None
    donor = None

    def head(self):
        path = self.original/'checkpoints/HEAD.json'
        return load(path) if path.exists() else []

    def contact(self, old, aq, interval):
        self.check_head()
        contact = super().contact(old, aq, interval)
        if self.saved is not None:
            return _SavedContacts(self.original, self.saved, contact, self.donor)
        return contact

    def hydraulics(self, material, layout, occupied):
        require(self.end==0 and self.parent is None, 'Only initial conditioning is permitted')
        self.check_head()
        if material is self.material:
            return super().hydraulics(material, layout, occupied)
        world = linear_world()
        require(isinstance(world, PressureCapture) and world.capture is None,
                'Pressure capture is unavailable')
        if world.equation==STORAGE:
            result = super().hydraulics(material, layout, occupied)
            require(world.records and world.records[-1]['equation']==EQUATION,
                    'Missing prior Darcy correction')
            put(self.folder/'prior-darcy.json', world.records[-1])
            world.capture = self.folder
            return result
        world.capture = self.folder
        super().hydraulics(material, layout, occupied)
        raise RuntimeError('Updated material did not trigger a Darcy correction')

    def move(self, *args, **kwargs):
        raise RuntimeError('Transport is disabled during pressure diagnostics')


def diagnose(world, folder, req, saved=None, *, storage=False):
    key = fingerprint(req)
    donor = storage_donor(req, saved) if storage else None
    world.equation = STORAGE if storage else EQUATION
    label = 'STORAGE' if storage else 'PRESSURE'
    plan = gem_design.verify(req['plan'])
    gem_conditions.verify_schedule(plan, req['schedule'])
    require(world.size==plan['model']['ranks']==30 and plan['model'].get('numerics','strict')=='strict',
            'Incompatible diagnostic configuration')
    world.darcy_gamg = gem_numerics.darcy_controls(plan)
    world.static_bath_gamg = gem_numerics.static_bath_controls(plan)
    world.static_bath_fsum = gem_numerics.static_bath_fsum(plan)
    plan['model']['request'] = key
    grid = PressureGrid(plan)
    grid.folder = folder
    grid.original = gem_queue.ROOT/key
    grid.expected = []
    grid.saved = saved
    grid.donor = donor
    grid.check_head()
    trial = folder/'trial'
    trial.mkdir()
    start = perf_counter()
    try:
        grid.advance(world, None, req['schedule'][0], 0, trial, prior=grid)
    except _PressureReturned:
        result = label+'_SOLVED'
    except LinearDivergence:
        if not (folder/'failure.json').is_file():
            raise
        result = label+'_REJECTED'
    else:
        raise RuntimeError('Missing pressure stop')
    interval = load(trial/'interval.json')
    require(interval['parent'] is None and interval['start_s']==interval['end_s']==0
            and not interval['transport'], 'Unexpected pressure trial interval')
    grid.check_head()
    report = dict(scope='INITIAL_'+label+'_ONLY', request=key, revision=req['revision'],
                  cold_from=saved.name if saved else None,
                  result=result, ranks=world.size, elapsed_s=perf_counter()-start,
                  bath=interval['bath'], temperature_K=plan['table']['T_K'], pressure_Pa=plan['table']['P_Pa'],
                  accepted_s=None, checkpoint=None, system_sha256=hashfile(folder/'system.npz'),
                  linear_sha256=hashfile(folder/'linear.json'),
                  chemistry_sha256=hashfile(trial/'reaction/chemical.json'))
    if storage:
        report.update(equation=STORAGE,donor=donor.name,
                      prior_darcy_sha256=hashfile(folder/'prior-darcy.json'),
                      origin_sha256=hashfile(trial/'chemistry-origin.json'))
    put(folder/'diagnosis.json', report)
    return report


def saved_source(name, rid, key):
    folder = BASE/name
    require(folder.parent==BASE and folder.name.startswith(rid+'-') and not folder.is_symlink(),
            'Invalid saved diagnostic directory')
    require(load(folder/'source.json')==dict(run=rid,request=key,directory=name)
            and not (folder/'system.npz').exists() and not (folder/'diagnosis.json').exists()
            and (folder/'trial/reaction/native/solve.json').is_file(),
            'Expected interrupted native rows before pressure')
    return folder


def storage_donor(req, saved):
    """Allow a different request only for the pressure-only configuration change."""
    require(saved is not None and saved.parent==BASE and not saved.is_symlink(),
            'Storage diagnostics require archived chemistry')
    rid = load(saved/'source.json')['run']
    old = source(rid)
    key = fingerprint(old)
    saved_source(saved.name, rid, key)
    plan = req['plan'].copy()
    require(gem_numerics.darcy_controls(plan) is not None and
            plan.pop('darcy_gamg', None) is not None and dict(req, plan=plan)==old,
            'Changed physical inputs or revision between requests')
    return gem_queue.ROOT/key


def worker():
    from mpi4py import MPI
    from geochemistry.v250.interior_seed import InteriorWorld

    class World(PressureCapture, InteriorWorld):
        pass

    folder = Path.cwd()
    require(folder.parent==BASE.resolve(), 'Invalid pressure diagnostic workspace')
    world = World(MPI.COMM_WORLD)
    if world.rank:
        return world.serve()
    try:
        receipt = load(folder/'source.json')
        storage = receipt.get('storage',False)
        req = source(receipt['run'], STORAGE if storage else EQUATION)
        require(fingerprint(req)==receipt['request'] and folder.name==receipt['directory'],
                'Diagnostic source changed')
        saved = None
        if storage:
            saved = BASE/receipt['saved']
        elif 'saved' in receipt:
            saved = saved_source(receipt['saved'],receipt['run'],receipt['request'])
        with world.activate():
            print(diagnose(world, folder, req, saved, storage=storage), flush=True)
    finally:
        world.dispatch('stop')


def launch(rid, *, saved=None, storage=False):
    from project_results.store import _path_lock
    from transport_runtime.slot import SLOT
    from frreact_desktop.tools.gem_ct import CONTROL
    from frreact_desktop.tools.gem_worker_log import launch as log_mpi
    with _path_lock(CONTROL/'supervisor'), _path_lock(SLOT):
        require(not (CONTROL/'pause-after-commit').exists(), 'Computations are paused')
        req = source(rid, STORAGE if storage else EQUATION)
        key = fingerprint(req)
        with _path_lock(gem_queue.ROOT/key/'service'):
            receipt = dict(run=rid, request=key)
            if storage:
                require(saved and Path(saved).name==saved, 'Missing storage readback directory')
                storage_donor(req, BASE/saved)
                receipt.update(saved=saved,storage=True)
            elif saved is not None:
                receipt['saved'] = saved_source(saved, rid, key).name
            folder = BASE/(rid+'-'+uuid4().hex)
            folder.mkdir(parents=True)
            print(folder, flush=True)
            put(folder/'source.json', dict(receipt, directory=folder.name))
            args = ['mpiexec','--bind-to','none','--oversubscribe','-n','30',
                    str(paths.RUNTIME_HOME/'bin/frreact'),'native','gem-pressure-worker']
            env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            for var in ('MPI4PY_RC_INITIALIZE', 'MPI4PY_RC_FINALIZE'):
                env.pop(var, None)
            code = log_mpi(args, folder, env)
            require(code==0, f'Pressure diagnostic MPI exit {code}')
            result = load(folder/'diagnosis.json')
            require(result['request']==key and result['accepted_s'] is None and result['checkpoint'] is None,
                    'Invalid pressure diagnostic receipt')
            print(json.dumps(result, indent=2))
