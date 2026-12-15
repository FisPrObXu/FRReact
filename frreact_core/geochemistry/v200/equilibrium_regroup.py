"""Synchronized equilibrium-only reassignment of native chemical cell owners."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geochemistry.v200.native_raw_partition import equilibrium_raw_state, repartition_equilibrium_raw


def regroup_equilibrium(owners, partitions, make_engine, concentration):
    """Open fresh native owners from the accepted old state without stepping time.

    The caller supplies the same per-cell equations in `make_engine`, and
    closes the old owners only after a successful handoff. Transport and
    element ledgers remain caller-owned.
    """
    def sequence(cells):
        cells=np.asarray(cells)
        if cells.ndim!=1 or cells.dtype.kind not in 'iu' or not len(cells):
            raise ValueError('regroup states require nonempty integer cell IDs')
        return tuple(map(int,cells))
    owners=tuple((sequence(cells),engine) for cells,engine in owners)
    partitions=tuple(sequence(cells) for cells in partitions)
    if not owners or len({engine.time for _,engine in owners})!=1:
        raise ValueError('old native owners must share one physical clock')
    first=owners[0][1]
    current_time=first.time
    native_key=lambda eng:(eng.components,eng.phases,eng.database_sha256,eng.engine_sha256,
                           eng.stock_units,eng.component_h2o,eng.native_solution_scalars,
                           eng.observed_phases,eng.native_extra_expressions)
    keys=native_key(first)
    codes={'equilibrium','inactive','inert'}
    if any(len(cells)!=engine.n or native_key(engine)!=keys or
           not set(np.unique(engine.modes))<=codes for cells,engine in owners):
        raise ValueError('incompatible old equilibrium owners')
    x=np.asarray(concentration)
    if (x.ndim!=2 or x.shape[1]!=len(first.components) or not np.isfinite(x).all()
            or sorted(cell for cells,_ in owners for cell in cells)!=list(range(len(x)))):
        raise ValueError('old owners must cover the shared transport state')
    if sorted(i for cells in partitions for i in cells)!=list(range(len(x))):
        raise ValueError('new owners must cover the same accepted transport state')
    if any(np.any(abs(engine.concentration()-x[list(cells)])>1e-13+1e-9*abs(x[list(cells)]))
           for cells,engine in owners):
        raise ValueError('old owners disagree with accepted transport state')
    def physical(engine):
        scaling=engine.scaling
        return {**vars(scaling),**engine.frozen_fluid,'phase_modes':engine.modes,
                'initial_stock':engine.initial_stock,'inert':engine.inert,'area_internal':engine.area_internal}
    order=np.argsort([i for cells,_ in owners for i in cells])
    before={key:np.concatenate([physical(engine)[key] for _,engine in owners])[order]
            for key in physical(first)}
    with TemporaryDirectory(prefix='ctpro-equilibrium-regroup-') as temp, ExitStack() as cleanup:
        root=Path(temp)
        snapshots=[(engine.dump_native(root/f'old-{i}.raw').splitlines(keepends=True),cells)
                   for i,(cells,engine) in enumerate(owners)]
        decks=repartition_equilibrium_raw(snapshots,partitions)
        next_owners=[]
        max_absolute=0.
        raw_bytes_match=True
        for i,(cells,deck) in enumerate(zip(partitions,decks,strict=True)):
            ids=np.asarray(cells,dtype=int)
            engine=make_engine(ids)
            cleanup.callback(engine.close)
            if engine.time!=0. or engine.n!=len(cells) or native_key(engine)!=keys or not set(np.unique(engine.modes))<=codes:
                raise ValueError('regrouping requires identical fresh equilibrium engines')
            if any(not np.array_equal(before[key][ids],value) for key,value in physical(engine).items()):
                raise ValueError('regrouping changed a per-cell physical or inventory parameter')
            path=root/f'new-{i}'
            path.mkdir()
            (path/'engine.raw').write_bytes(deck)
            receipt=engine.identity()|dict(time_s=current_time,engine_extension_sha256=engine.engine_sha256,
                                           raw_sha256=hashlib.sha256(deck).hexdigest())
            (path/'checkpoint.json').write_text(json.dumps(receipt))
            engine.restore(path)
            checked=engine.dump_native(path/'verified.raw')
            own=tuple(range(len(cells)))
            [canonical]=repartition_equilibrium_raw([(checked.splitlines(keepends=True),own)],[own])
            bytewise=canonical==deck
            raw_bytes_match&=bytewise
            if not bytewise and equilibrium_raw_state(canonical)!=equilibrium_raw_state(deck):
                raise ValueError('regrouped native state did not reproduce the physical RAW fields')
            changed=abs(engine.concentration()-x[ids])
            max_absolute=max(max_absolute,float(changed.max()))
            if np.any(changed>1e-13+1e-9*abs(x[ids])):
                raise ValueError('regrouped native state differs from accepted concentrations')
            next_owners.append((ids,engine))
        cleanup.pop_all()
    return next_owners, {'time_s':current_time,'native_RAW_matches':True,
                        'native_RAW_bytes_match':raw_bytes_match,'concentration_max_abs':max_absolute}
