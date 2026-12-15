"""Rank-zero scatter/gather for persistent finite-phase chemistry workers."""
from contextlib import contextmanager
from multiprocessing.connection import Client, Listener
import os
from pathlib import Path
from queue import Empty, Queue
import secrets
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

import numpy as np

from . import reaction_partitions
from .petsc_coupling import SharedChemistry, current_world
from .partitioned_reaction import CALLS, PartitionedReaction, ReactionWorker


OPERATIONS = (None, *CALLS)
OPERATION_CODES = {operation: code for code, operation in enumerate(OPERATIONS)}


def _operation(comm, name=None):
    command = np.array([OPERATION_CODES[name]], dtype=np.int32)
    try:
        pending = comm.Ibcast(command, root=0)
    except (AttributeError, NotImplementedError):
        return comm.bcast(name, root=0)
    if comm.rank == 0:
        pending.Wait()
    else:
        # The coordinator can spend minutes in transport between commands.
        # Poll the command without keeping a CPU busy during that interval.
        while not pending.Test():
            sleep(.002)
    return OPERATIONS[int(command[0])]


def _invoke(worker, operation, arguments):
    """Every rank enters gather even if its own native solver rejected the call."""
    try:
        return {'result':CALLS[operation](worker,*arguments)}
    except Exception as error:
        return {'error':str(error)}


def _gather(comm, local, operation):
    if operation in ('run', 'advance', 'replay_advance'):
        try:
            ready = comm.Ibarrier()
        except (AttributeError, NotImplementedError):
            pass
        else:
            # Early partitions can yield their CPUs while a slow partition solves.
            while not ready.Test():
                sleep(.002)
    return comm.gather(local, root=0)


class MpiReactionExchange:
    """Rank zero coordinates exchange and solves its own shard in new sessions."""

    def __init__(self,comm):
        if comm.rank!=0 or comm.size!=MPI_RANKS:
            raise ValueError('Native MPI chemistry requires the assigned 30-rank communicator')
        self.comm=comm
        self.worker=ReactionWorker(comm.rank,comm.size)
        self.first_rank=None

    def __call__(self,operation,payloads):
        first=self.comm.size-len(payloads)
        if operation not in CALLS or first not in (0,1):
            raise ValueError('Native MPI operation must cover all chemistry workers')
        if self.first_rank is None:
            if operation!='initialize':
                raise ValueError('Native MPI workers must be initialized before dispatch')
            self.first_rank=first
        if first!=self.first_rank:
            raise ValueError('Native MPI partition count changed during the history')
        _operation(self.comm, operation)
        args=self.comm.scatter([None,*payloads] if first else payloads,root=0)
        local=None if first else _invoke(self.worker,operation,args)
        results=_gather(self.comm,local,operation)[first:]
        errors=[f'rank {rank}: {row["error"]}' for rank,row in enumerate(results,first) if 'error' in row]
        if errors:
            raise ValueError('Native MPI chemistry failed: '+('; '.join(errors)))
        return [row['result'] for row in results]

    def shutdown(self):
        _operation(self.comm)
        self.worker.close()


def serve(comm):
    """Run the worker loop. No worker writes the global results registry."""
    if comm.rank==0 or comm.size!=MPI_RANKS:
        raise ValueError('Native MPI worker needs the full assigned communicator')
    worker=ReactionWorker(comm.rank,comm.size)
    try:
        while (operation:=_operation(comm)) is not None:
            arguments=comm.scatter(None,root=0)
            _gather(comm,_invoke(worker,operation,arguments),operation)
    finally:
        worker.close()

MPI_RANKS=30
ADDRESS='FRLBM_NATIVE_MPI_PORT'
AUTH='FRLBM_NATIVE_MPI_SESSION_KEY'


def launcher_path():
    if os.name=='nt':
        conda=Path(sys.executable).parent/'Library/bin/mpiexec.exe'
        if conda.is_file():
            return str(conda)
    return shutil.which('mpiexec')


def launcher_arguments():
    launcher=launcher_path()
    if launcher is None:
        raise ValueError('mpiexec is required for 30-rank native chemistry')
    return [launcher,'-n',str(MPI_RANKS),sys.executable,'-B','-m','geochemistry.v250.mpi_reaction_transport']


class ChemistryProcess:
    """Connect to an authenticated rank-zero process through a private loopback channel."""

    def __init__(self, log_path):
        self.log_path=Path(log_path)
        self.child=None
        self.connection=None

    def _accept(self, listener, answer):
        try:
            answer.put(listener.accept())
        except Exception as error:
            answer.put(error)

    def start(self):
        if self.child is not None:
            raise ValueError('The native MPI session is already running')
        command=launcher_arguments()
        token=secrets.token_bytes(32)
        with Listener(('127.0.0.1',0),family='AF_INET',authkey=token) as listener:
            env=os.environ|{ADDRESS:str(listener.address[1]),AUTH:token.hex(),
                **{key:'1' for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}
            extra={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {'start_new_session':True}
            with self.log_path.open('ab') as log:
                self.child=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,
                                             stderr=subprocess.STDOUT,**extra)
            answer=Queue()
            Thread(target=self._accept,args=(listener,answer),daemon=True).start()
            deadline=monotonic()+90.
            try:
                while self.connection is None:
                    try:
                        connection=answer.get(timeout=.25)
                    except Empty:
                        if self.child.poll() is not None or monotonic()>deadline:
                            raise ValueError(f'Native MPI startup failed; see {self.log_path}')
                        continue
                    if isinstance(connection,Exception):
                        raise ValueError('Native MPI loopback connection failed') from connection
                    self.connection=connection
                offered=self._receive(deadline=deadline)
                if offered!={'ranks':MPI_RANKS}:
                    raise ValueError('Native MPI launcher did not reserve exactly 30 ranks')
            except BaseException:
                self.stop()
                raise

    def _receive(self, *, deadline=None):
        while not self.connection.poll(.25):
            if self.child.poll() is not None or (deadline is not None and monotonic()>deadline):
                raise ValueError(f'Native MPI process ended or failed to start; see {self.log_path}')
        try:
            return self.connection.recv()
        except (EOFError,OSError) as error:
            raise ValueError(f'Native MPI connection ended; see {self.log_path}') from error

    def __call__(self, operation, payloads):
        if self.connection is None:
            raise ValueError('Native MPI chemistry session is not running')
        try:
            self.connection.send((operation,payloads))
        except OSError as error:
            raise ValueError(f'Native MPI command could not be sent; see {self.log_path}') from error
        answer=self._receive()
        if 'error' in answer:
            raise ValueError(answer['error'])
        return answer['result']

    def stop(self, *, require_clean=False):
        child,connection=self.child,self.connection
        self.child=self.connection=None
        if connection is not None:
            try:
                connection.send(None)
            except (EOFError,OSError):
                pass
            finally:
                connection.close()
        if child is not None:
            try:
                child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    child.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            if require_clean and child.returncode!=0:
                raise ValueError(f'Native MPI workers did not exit cleanly; see {self.log_path}')


class MpiPartitionedReaction(PartitionedReaction):
    """Suspend the whole chemistry pool before native PETSc acquires its ranks."""

    def __init__(self, config, stock, bulk, water, log_path, *, partitions=MPI_RANKS):
        if type(partitions) is not int or partitions not in (MPI_RANKS-1,MPI_RANKS):
            raise ValueError('Unrecognised frozen chemistry rank allocation')
        self.partitions=partitions
        self.world=current_world()
        self.session=ChemistryProcess(log_path) if self.world is None else SharedChemistry(self.world)
        self.original=(config,stock,bulk,water)
        self.bound_fields={}
        self.precision=None
        self._start()

    def _start(self):
        config,stock,bulk,water=self.original
        ranges=reaction_partitions.allocation(len(water),self.partitions)
        self.session.start()
        try:
            super().__init__(self.session,ranges,config,stock,bulk,water)
            if self.communicator_size!=MPI_RANKS:
                raise ValueError('Native worker and launcher disagree on the communicator size')
        except BaseException:
            self.session.stop()
            raise

    def _set(self, method, values):
        super()._set(method,values)
        self.bound_fields[method]=np.array(values,dtype=float,copy=True)

    def _react(self, command, payloads, time_s):
        answer=super()._react(command,payloads,time_s)
        self.precision=answer.get('native_solution_scalars')
        return answer

    def bind_partitioned(self, concentration, volume, pending, method):
        self.precision=super().bind_partitioned(concentration,volume,pending,method)
        return self.precision

    @contextmanager
    def coupling_trial(self):
        """Retain an outer parent and optional candidate without native files."""
        snapshots = {}

        def dispatch(command, slot):
            self.exchange(command, [(slot,) for _ in self.ranges])

        def save(slot):
            dispatch('save_coupling_state', slot)
            snapshots[slot] = self.time, self.precision, self.bound_fields.copy()

        def restore(slot):
            time_s, precision, fields = snapshots[slot]
            dispatch('apply_coupling_state', slot)
            for method, values in fields.items():
                previous = self.bound_fields.get(method)
                if previous is None or not np.array_equal(values, previous):
                    self._set(method, values)
            self.time, self.precision = time_s, precision

        try:
            save(1024)
            try:
                yield lambda: save(1025), lambda: restore(1024), lambda: restore(1025)
            except BaseException:
                try:
                    restore(1024)
                except Exception as error:
                    raise RuntimeError('Outer native rollback failed. Restart from the saved accepted state') from error
                raise
        finally:
            try:
                for slot in (1025, 1024):
                    dispatch('discard_coupling_state', slot)
            except Exception as error:
                raise RuntimeError('Could not release the outer native snapshot') from error

    @contextmanager
    def hydraulic_slot(self):
        if self.world is not None:
            yield
            return
        if self.precision is None:
            raise ValueError('Native PETSc handoff requires an accepted explicit-water state')
        with TemporaryDirectory(prefix='frlbm-native-mpi-feedback-') as folder:
            snapshot=Path(folder)/'native'
            before=self.concentration()
            self.checkpoint(snapshot)
            self.close()
            yield
            self._start()
            for field,values in self.bound_fields.items():
                super()._set(field,values)
            self.restore(snapshot,solution_precision=self.precision)
            np.testing.assert_allclose(self.concentration(),before,rtol=1e-11,atol=1e-12)

    def restore(self, folder, *, solution_precision=None):
        super().restore(folder,solution_precision=solution_precision)
        self.precision=solution_precision

    def runtime_report(self):
        report=super().runtime_report()
        if self.world is not None:
            report.update(ranks=self.world.size, logical_shards=len(self.ranges),
                          shard_to_mpi_rank=[i%self.world.size for i in self.worker_ranks])
            for row in report['workers']:
                row.update(logical_shard=row['rank'], physical_mpi_rank=row['rank']%self.world.size,
                           communicator_size=self.world.size)
        return report

    def close(self):
        if self.session.child is not None:
            try:
                super().close()
            except BaseException:
                self.session.stop()
                raise
            self.session.stop(require_clean=True)


def main():
    from mpi4py import MPI

    comm=MPI.COMM_WORLD
    if comm.size!=MPI_RANKS:
        raise ValueError('Launch the native chemistry service using exactly 30 MPI ranks')
    if comm.rank:
        serve(comm)
        return
    exchange=MpiReactionExchange(comm)
    try:
        with Client(('127.0.0.1',int(os.environ[ADDRESS])),family='AF_INET',
                    authkey=bytes.fromhex(os.environ[AUTH])) as client:
            client.send({'ranks':comm.size})
            while (request:=client.recv()) is not None:
                try:
                    response={'result':exchange(*request)}
                except Exception as error:
                    response={'error':str(error)}
                client.send(response)
    except EOFError:
        pass
    finally:
        exchange.shutdown()


if __name__=='__main__':
    main()
