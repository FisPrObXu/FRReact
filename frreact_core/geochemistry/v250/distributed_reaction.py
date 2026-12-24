"""MPI-distributed finite phase reaction state for the v2.5 project driver.

Rank zero owns transport and project state. Each other rank owns a contiguous,
exclusive slice of the reactors and one native PhreeqcRM object.
"""
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from project_results.store import sha256_file
from . import finite_phase_model


SCHEMA = 'frlbm.v25.distributed-finite-checkpoint/1'
MEMBERS = ('native/checkpoint.json', 'native/engine.raw', 'solution.npz')


def _shard_path(folder, rank):
    return Path(folder)/f'rank-{rank:03d}'


def _identity(engine):
    return engine.identity() | {'components':list(engine.components),
                                'engine_sha256':engine.engine_sha256}


def _write_shard(engine, precision, folder):
    from .history import _initial_solution_precision

    folder.mkdir()
    concentration=engine.concentration()
    if precision is None:
        precision=_initial_solution_precision(engine,concentration)
    np.savez_compressed(folder/'solution.npz', concentration=concentration, precision=precision)
    engine.checkpoint(folder/'native')
    return {name:sha256_file(folder/name) for name in MEMBERS}


def _restore_shard(engine, folder, expected):
    if set(expected)!=set(MEMBERS) or any(sha256_file(folder/name)!=expected[name] for name in MEMBERS):
        raise ValueError('A registered MPI reaction shard changed')
    with np.load(folder/'solution.npz',allow_pickle=False) as archive:
        precision=archive['precision']
        concentration=archive['concentration']
    engine.restore(folder/'native',solution_precision=precision)
    np.testing.assert_allclose(engine.concentration(),concentration,rtol=1e-11,atol=1e-12)
    return precision


def serve_finite_reactions(comm):
    """Run the finite phase worker loop on a non-coordinator MPI rank."""
    if comm.rank==0:
        raise ValueError('The MPI coordinator cannot serve a reaction shard')
    engine=None
    precision=None
    try:
        while True:
            action,common=comm.bcast(None,root=0)
            if action=='stop':
                break
            data=comm.scatter(None,root=0)
            try:
                if action=='initialize':
                    if engine is not None:
                        raise ValueError('The native shard is already initialized')
                    stock,bulk,water=data
                    engine=finite_phase_model.assemble(**common, stock=stock,bulk=bulk,water=water,threads=1)
                    result=_identity(engine)
                elif action=='concentration':
                    result=engine.concentration()
                elif action=='advance':
                    time_s,dt_s=common
                    c,temperature_C,pressure_atm=data
                    engine.check(engine.rm.SetTemperature(temperature_C),'MPI shard temperature')
                    engine.check(engine.rm.SetPressure(pressure_atm),'MPI shard pressure')
                    result=engine.run(c,time_s,dt_s)
                    precision=result['native_solution_scalars']
                elif action=='checkpoint':
                    result=_write_shard(engine,precision,_shard_path(common,comm.rank))
                elif action=='restore':
                    precision=_restore_shard(engine,_shard_path(common,comm.rank),data)
                    result=engine.time
                else:
                    raise ValueError(f'Unknown reaction command {action}')
                outcome=(True,result)
            except Exception as error:
                outcome=(False,f'{type(error).__name__}: {error}')
            comm.gather(outcome,root=0)
    finally:
        if engine is not None:
            engine.close()


class DistributedFiniteReaction:
    """Drive independent native finite phase shards and commit complete frames."""

    def __init__(self,comm):
        if comm.rank!=0 or comm.size<2:
            raise ValueError('Use the MPI coordinator on a communicator with worker ranks')
        self.comm=comm
        self.bounds=[]
        self.identities=[]
        self.components=()
        self.time=0.
        self._poisoned=False

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.comm.bcast(('stop',None),root=0)

    def _command(self,action,common=None,slices=None):
        if slices is None:
            slices=[None]*(self.comm.size-1)
        if len(slices)!=self.comm.size-1:
            raise ValueError('The requested shards disagree with the MPI worker count')
        self.comm.bcast((action,common),root=0)
        self.comm.scatter([None,*slices],root=0)
        rows=self.comm.gather(None,root=0)[1:]
        errors=[f'rank {i}: {value}' for i,(ok,value) in enumerate(rows,1) if not ok]
        if errors:
            raise ValueError('\n'.join(errors))
        return [value for _,value in rows]

    def _ready(self):
        if not self.identities or self._poisoned:
            raise ValueError('Initialize the native shards or restore a committed reaction frame')

    def _slices(self,*arrays):
        return [tuple(chunk[a:b] for chunk in arrays) for a,b in self.bounds]

    def initialize(self,binding,stock,bulk,water):
        stock,bulk,water=map(np.asarray,(stock,bulk,water))
        workers=self.comm.size-1
        n=len(bulk)
        if self.bounds or n<workers or water.shape!=bulk.shape or stock.shape!=(n,len(binding['phases'])):
            raise ValueError('The finite-phase arrays must supply at least one reactor per uninitialized worker')
        self.bounds=[(r*n//workers,(r+1)*n//workers) for r in range(workers)]
        identities=self._command('initialize',binding,self._slices(stock,bulk,water))
        components=identities[0]['components']
        if any(meta['components']!=components or
               meta['database_sha256']!=identities[0]['database_sha256'] or
               meta['engine_sha256']!=identities[0]['engine_sha256']
               for meta in identities):
            raise ValueError('All chemistry shards require the same native engine and component basis')
        self.identities=identities
        self.components=tuple(components)

    def concentration(self):
        self._ready()
        return np.concatenate(self._command('concentration'))

    def advance(self,c,*,time_s,dt_s,temperature_C,pressure_atm):
        self._ready()
        n=self.bounds[-1][1]
        c=np.asarray(c,dtype='f8')
        if (c.shape!=(n,len(self.components)) or not math.isfinite(time_s) or
                not math.isfinite(dt_s) or time_s<self.time or dt_s<0.):
            raise ValueError('Invalid dimensions or clock of the distributed reaction update')
        t=np.broadcast_to(np.asarray(temperature_C,dtype='f8'),(n,))
        p=np.broadcast_to(np.asarray(pressure_atm,dtype='f8'),(n,))
        if not (np.isfinite(c).all() and np.isfinite(t).all() and np.isfinite(p).all() and (p>0.).all()):
            raise ValueError('The distributed reaction requires finite inputs and positive pressure')
        try:
            out=self._command('advance',(time_s,dt_s),self._slices(c,t,p))
            state={key:np.concatenate([part[key] for part in out]) for key in out[0]}
        except Exception:
            self._poisoned=True
            raise
        self.time=time_s
        return state

    def checkpoint(self,destination):
        self._ready()
        destination=Path(destination).resolve()
        if destination.exists():
            raise FileExistsError(destination)
        directory=Path(mkdtemp(dir=destination.parent,prefix='.'+destination.name+'-'))
        files=self._command('checkpoint',str(directory))
        record=dict(schema=SCHEMA,time_s=self.time,mpi_ranks=self.comm.size,
                    bounds=[list(part) for part in self.bounds], identities=self.identities, files=files)
        with (directory/'checkpoint.json').open('x',encoding='utf-8') as stream:
            json.dump(record,stream,indent=2,allow_nan=False)
            stream.write('\n')
        directory.rename(destination)
        return record

    def restore(self,destination):
        destination=Path(destination).resolve()
        record=json.loads((destination/'checkpoint.json').read_bytes())
        if (record.get('schema')!=SCHEMA or record.get('mpi_ranks')!=self.comm.size
                or record.get('bounds')!=[list(part) for part in self.bounds]
                or record.get('identities')!=self.identities):
            raise ValueError('The distributed checkpoint must match the partition and native chemistry')
        time_s=record['time_s']
        if not math.isfinite(time_s) or time_s<0.:
            raise ValueError('The distributed checkpoint clock is invalid')
        self._poisoned=True
        times=self._command('restore',str(destination),record['files'])
        if any(time!=time_s for time in times):
            raise ValueError('Restored reaction shards disagree on the physical time')
        self.time=time_s
        self._poisoned=False
