"""Synchronized native restart for the experimental reaction groups."""

from contextlib import ExitStack, contextmanager
import json
import re
from pathlib import Path

import numpy as np

from geochemistry.rc3.checkpoint import transport_identity
from solver_build_identity import digest


SCHEMA='ctpro-v200-reaction-group-restart/1'


def _scope(graph, groups, clock, step, *, time_origin_s=0., cadence_schedule_sha256=None):
    clock=np.asarray(clock,dtype=float)
    if (not np.isfinite(time_origin_s) or time_origin_s<0. or type(step) is not int or clock.ndim!=1 or not 0<step<len(clock)-1
            or clock[0]!=0. or clock[-1]!=graph.duration or not np.isfinite(clock).all()
            or np.any(np.diff(clock)<=0) or not set(graph.events).issubset(clock)):
        raise ValueError('invalid synchronized checkpoint clock')
    absolute=time_origin_s+clock
    if not np.isfinite(absolute).all() or np.any(np.diff(absolute)<=0.):
        raise ValueError('physical checkpoint clock cannot resolve the registered intervals')
    identity=[]
    ownership=[]
    common=None
    for cells,cadence,engine in groups:
        if (not isinstance(cells,np.ndarray) or cells.ndim!=1 or cells.dtype.kind not in 'iu'
                or len(cells)!=engine.n or type(cadence) is not int
                or not 1<=cadence<=1024 or cadence&(cadence-1)):
            raise ValueError('invalid native group checkpoint ownership')
        components=tuple(engine.components)
        if len(components)!=graph.size or common is not None and components!=common:
            raise ValueError('inconsistent native component axis')
        common=components
        cells=cells.tolist()
        ownership.extend(cells)
        identity.append(dict(cells=cells,cadence=cadence,engine=engine.identity()))
    if sorted(ownership)!=list(range(len(graph.grid.water_m3))):
        raise ValueError('native groups do not own the checkpointed wet graph')
    meta=dict(schema=SCHEMA,graph_sha256=transport_identity(graph),clock_s=clock.tolist(),
              step=step,time_s=float(absolute[step]),groups=identity)
    if time_origin_s!=0.:
        meta['time_origin_s']=float(time_origin_s)
    if cadence_schedule_sha256 is not None:
        if not isinstance(cadence_schedule_sha256,str) or not re.fullmatch('[0-9a-f]{64}',cadence_schedule_sha256):
            raise ValueError('invalid registered cadence fingerprint')
        meta['cadence_schedule_sha256']=cadence_schedule_sha256
    return meta


def _check_arrays(graph, arrays):
    required={'concentration':(len(graph.grid.water_m3),graph.size),
              'incoming':(graph.size,),'outgoing':(graph.size,)}
    if not set(required)<=arrays.keys() or any(arrays[k].shape!=v for k,v in required.items()):
        raise ValueError('synchronized checkpoint transport dimensions mismatch')
    if any(a.dtype.kind not in 'fiu' or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('invalid synchronized checkpoint arrays')


def save(path, graph, groups, clock, step, arrays, ledger, *, time_origin_s=0., cadence_schedule_sha256=None):
    """Publish a manifest only after all native states and ledgers are written."""
    groups=tuple(groups)
    meta=_scope(graph,groups,clock,step,time_origin_s=time_origin_s,
                cadence_schedule_sha256=cadence_schedule_sha256)
    if any(engine.time!=meta['time_s'] for _,_,engine in groups):
        raise ValueError('all native groups must have reached the checkpoint time')
    arrays={name:np.asarray(a) for name,a in arrays.items()}
    _check_arrays(graph,arrays)
    for cells,_,engine in groups:
        delta=np.abs(engine.concentration()-arrays['concentration'][cells])
        if np.any(delta>1e-13+1e-9*np.abs(arrays['concentration'][cells])):
            raise ValueError('native groups disagree with the suspended transport state')
    payload=json.dumps(ledger,allow_nan=False)
    path=Path(path)
    path.mkdir(exist_ok=False)
    for i,(_,_,engine) in enumerate(groups):
        group=path/f'group-{i}'
        engine.checkpoint(group)
        meta['groups'][i]['receipt_sha256']=digest(group/'checkpoint.json')
    np.savez_compressed(path/'transport.npz',**arrays)
    (path/'ledger.json').write_text(payload,encoding='utf-8')
    meta['transport_sha256']=digest(path/'transport.npz')
    meta['ledger_sha256']=digest(path/'ledger.json')
    publication=path/'manifest.json.pending'
    publication.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    publication.replace(path/'manifest.json')
    return meta


def restore(path, graph, groups, clock, step, *, time_origin_s=0., cadence_schedule_sha256=None):
    """Open a synchronized state into freshly initialized native engines."""
    groups=tuple(groups)
    if any(engine.time!=0. for _,_,engine in groups):
        raise ValueError('restore requires fresh native engines')
    path=Path(path)
    meta=json.loads((path/'manifest.json').read_text())
    expected=_scope(graph,groups,clock,step,time_origin_s=time_origin_s,
                cadence_schedule_sha256=cadence_schedule_sha256)
    expected=json.loads(json.dumps(expected,allow_nan=False))
    receipts=[]
    for i,_ in enumerate(groups):
        folder=path/f'group-{i}'
        native=json.loads((folder/'checkpoint.json').read_text())
        if native['time_s']!=expected['time_s'] or digest(folder/'engine.raw')!=native['raw_sha256']:
            raise ValueError('native group receipt or RAW checksum mismatch')
        expected['groups'][i]['receipt_sha256']=digest(folder/'checkpoint.json')
        receipts.append(folder)
    expected['transport_sha256']=digest(path/'transport.npz')
    expected['ledger_sha256']=digest(path/'ledger.json')
    if meta!=expected:
        raise ValueError('synchronized checkpoint identity mismatch')
    with np.load(path/'transport.npz',allow_pickle=False) as z:
        arrays={name:z[name] for name in z.files}
    _check_arrays(graph,arrays)
    ledger=json.loads((path/'ledger.json').read_text())
    for (cells,_,engine),folder in zip(groups,receipts,strict=True):
        engine.restore(folder)
        c=arrays['concentration'][cells]
        if np.any(np.abs(engine.concentration()-c)>1e-13+1e-9*np.abs(c)):
            raise ValueError('restored concentrations disagree with shared transport arrays')
    return arrays,ledger


def verify_uniform_source_model(source,cells,source_identities):
    """Check the original native solver configuration before any workers start."""
    old=source['groups']
    rebuilt=tuple(source_identities)
    keys=('database_sha256','model_sha256','n')
    if [{k:row['engine'][k] for k in keys} for row in old]!=[
        {k:row[k] for k in keys} for row in rebuilt
    ] or [row['cells'] for row in old]!=[
            group.tolist() for group in np.array_split(np.arange(cells),len(old))]:
        raise ValueError('source owners no longer reproduce the original native model')

def restore_uniform_refinement(path, graph, groups, clock, step, *, source_sha256, source_identities):
    """Restore a registered equilibrium-only uniform checkpoint into more owners.

    The caller must pin the exact physical scenario and runtime before supplying
    the registered manifest digest. All per-cell RAW entities are retained.
    """
    from tempfile import TemporaryDirectory
    from geochemistry.v200.native_raw_partition import (
        equilibrium_raw_state, repartition_equilibrium_raw, write_uniform_equilibrium_raw,
    )

    path=Path(path)
    manifest_path=path/'manifest.json'
    if digest(manifest_path)!=source_sha256:
        raise ValueError('registered uniform checkpoint manifest checksum mismatch')
    source=json.loads(manifest_path.read_bytes())
    groups=tuple(groups)
    target=_scope(graph,groups,clock,step)
    common=('schema','graph_sha256','clock_s','step','time_s')
    if (any(source.get(k)!=target[k] for k in common) or source.get('time_origin_s',0.)!=0.
            or source.get('cadence_schedule_sha256') is not None):
        raise ValueError('uniform refinement requires the original graph and time table')
    old=source['groups']
    if not 1<len(old)<len(groups) or any(g['cadence']!=1 for g in (*old,*target['groups'])):
        raise ValueError('only more owners with unchanged uniform cadence are supported')
    if [cell for group in old for cell in group['cells']]!=list(range(len(graph.grid.water_m3))):
        raise ValueError('source owners must form the exact ordered wet-cell axis')
    if [cell for group in target['groups'] for cell in group['cells']]!=list(range(len(graph.grid.water_m3))):
        raise ValueError('new owners must form the exact ordered wet-cell axis')
    verify_uniform_source_model(source,len(graph.grid.water_m3),source_identities)
    for name,key in [('transport.npz','transport_sha256'),('ledger.json','ledger_sha256')]:
        if digest(path/name)!=source[key]:
            raise ValueError(f'uniform checkpoint {name} checksum mismatch')
    with np.load(path/'transport.npz',allow_pickle=False) as archive:
        arrays={name:archive[name] for name in archive.files}
    _check_arrays(graph,arrays)
    ledger=json.loads((path/'ledger.json').read_text())
    runtime=set()
    with TemporaryDirectory(prefix='ctpro-uniform-split-') as tmp, ExitStack() as opened:
        destinations=[Path(tmp)/f'new-{i}' for i in range(len(groups))]
        for destination in destinations:
            destination.mkdir()
        sources=[]
        for index,row in enumerate(old):
            folder=path/f'group-{index}'
            receipt=folder/'checkpoint.json'
            raw=folder/'engine.raw'
            if digest(receipt)!=row['receipt_sha256']:
                raise ValueError('source owner receipt checksum mismatch')
            native=json.loads(receipt.read_bytes())
            engine=row['engine']
            if (any(native.get(key)!=value for key,value in engine.items()) or native['n']!=len(row['cells'])
                    or native['time_s']!=source['time_s'] or digest(raw)!=native['raw_sha256']
                    or 'native_precision' in native):
                raise ValueError('source owner RAW or identity mismatch')
            runtime.add(native['engine_extension_sha256'])
            sources.append((opened.enter_context(raw.open('rb')),row['cells']))
        if len(runtime)!=1:
            raise ValueError('source native runtimes disagree')
        first=old[0]['engine']
        if any(g['engine'][key]!=first[key] for g in old for key in ('database_sha256','components')):
            raise ValueError('source database or component basis differs across owners')
        if any(g['engine']['database_sha256']!=first['database_sha256']
                or list(g['engine']['components'])!=first['components'] for g in target['groups']):
            raise ValueError('target database or component basis differs')
        write_uniform_equilibrium_raw(sources,[g['cells'] for g in target['groups']],
                                      [folder/'engine.raw' for folder in destinations])
        maximum=0.
        exact=True
        for (cells,_,engine),destination in zip(groups,destinations,strict=True):
            raw=destination/'engine.raw'
            native=engine.identity()|dict(time_s=source['time_s'],raw_sha256=digest(raw),
                                        engine_extension_sha256=next(iter(runtime)))
            (destination/'checkpoint.json').write_text(json.dumps(native,allow_nan=False))
            engine.restore(destination)
            current=engine.concentration()
            saved=arrays['concentration'][cells]
            delta=np.abs(current-saved)
            maximum=max(maximum,float(delta.max()))
            if not np.all(delta<=1e-13+1e-9*np.abs(saved)):
                raise ValueError('new owner concentration differs from checkpoint')
            returned=destination/'readback'
            engine.checkpoint(returned)
            local=list(range(len(cells)))
            with (returned/'engine.raw').open('rb') as stream:
                [canonical]=repartition_equilibrium_raw([(stream,local)],[local])
            deck=raw.read_bytes()
            if canonical!=deck:
                exact=False
                if equilibrium_raw_state(canonical)!=equilibrium_raw_state(deck):
                    raise ValueError('new owner changed physical native RAW state')
    return arrays,ledger,dict(source_groups=len(old),target_groups=len(groups),
        native_RAW_bytes_match=exact,native_RAW_physical_fields_match=True,
        max_concentration_difference_mol_L=maximum,source_checkpoint_sha256=source_sha256)


def restore_repartitioned(path, graph, clock, step, new_partitions, make_engine, *,
                          time_origin_s=0., manifest_sha256=None, cadence_schedule_sha256=None):
    """Resume verified equilibrium state into a different partition of the same wet cells."""
    from geochemistry.v200.equilibrium_regroup import regroup_equilibrium

    target=Path(path)/'manifest.json'
    if manifest_sha256 is not None and digest(target)!=manifest_sha256:
        raise ValueError('checkpoint manifest checksum mismatch')
    source=json.loads(target.read_bytes())
    if (source.get('schema')!=SCHEMA or source.get('graph_sha256')!=transport_identity(graph)
            or source.get('step')!=step or source.get('time_origin_s',0.)!=time_origin_s
            or source.get('clock_s')!=np.asarray(clock,dtype=float).tolist()
            or source.get('cadence_schedule_sha256')!=cadence_schedule_sha256):
        raise ValueError('checkpoint graph or synchronized clock mismatch')
    owners=[(np.asarray(row['cells']),row['cadence']) for row in source['groups']]
    n=len(graph.grid.water_m3)
    if not owners or any(cells.ndim!=1 or cells.dtype.kind not in 'iu' or not len(cells)
                         or np.any((cells<0)|(cells>=n)) for cells,_ in owners):
        raise ValueError('checkpoint native owners contain invalid cells')
    if sorted(i for cells,_ in owners for i in cells)!=list(range(n)):
        raise ValueError('checkpoint native ownership differs from the wet graph')
    groups=[]
    with ExitStack() as stack:
        for cells,cadence in owners:
            engine=make_engine(cells)
            stack.callback(engine.close)
            groups.append((cells,cadence,engine))
        arrays,ledger=restore(path,graph,groups,clock,step,time_origin_s=time_origin_s,
                cadence_schedule_sha256=cadence_schedule_sha256)
        old=[(cells,engine) for cells,_,engine in groups]
        owners,evidence=regroup_equilibrium(old,new_partitions,make_engine,arrays['concentration'])
    return owners,arrays,ledger,evidence


@contextmanager
def native_trial(engines):
    """Roll back a rejected trial in all native groups.

    Use one trial at a time per engine. Keep transport arrays and cumulative
    ledgers in private trial storage, publishing them only after validation.
    This in-memory diagnostic does not estimate a safe full-domain RSS.
    """
    snapshots=[]
    with ExitStack() as cleanup:
        for engine in engines:
            if getattr(engine,'_v200_trial_active',False):
                raise ValueError('native engine already has an active trial')
            token=200
            engine.check(engine.rm.StateSave(token),'save pretrial native state')
            engine._v200_trial_active=True
            cleanup.callback(setattr,engine,'_v200_trial_active',False)
            cleanup.callback(lambda e=engine:e.check(e.rm.StateDelete(token),'delete native trial state'))
            snapshots.append((engine,engine.time,engine._checkpoint_exact_state))
        try:
            yield
        except BaseException:
            errors=[]
            for engine,time,extra in snapshots:
                try:
                    engine.check(engine.rm.StateApply(token),'roll back native group')
                    engine.check(engine.rm.SetTime(time),'restore native group clock')
                    engine.check(engine.rm.SetTimeStep(0.),'clear rejected native time step')
                    engine.time=time
                    engine._checkpoint_exact_state=extra
                except Exception as error:
                    errors.append(error)
            if errors:
                raise ExceptionGroup('native trial rollback did not finish',errors)
            raise
