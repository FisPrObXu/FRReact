"""Build or independently reopen one zero-time state on the qualified PETSc communicator."""
import os
from math import prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from transport_runtime.contract import DRIVER, read, sha256_file, checked_contract
from transport_runtime.native_libraries import libraries
from project_results.store import _write_json


def coordinate(world,action,directory,loaded):
    from transport_runtime.identity import fingerprint,evidence
    from transport_runtime.initial_state import build_static_a0
    from transport_runtime.adaptive import verify_checkpoint
    from geochemistry.v250 import interface_package
    checked_contract()
    folder=directory/'input'
    payload=read(folder/'a0-input.json')
    grid=payload['parameters']['grid']
    metadata=grid['geohistory_input']
    if (fingerprint(read(directory/'source.json'))!=metadata['specimen_sha256'] or
            any(sha256_file(DRIVER/k)!=v for k,v in read(directory/'preparation.json')['implementation'].items())):
        raise ValueError('A0 sources changed during startup')
    frame=grid['native_coordinates']
    world.mobile_rows=prod(grid['shape_zyx'])
    world.transport_method='superlu-dist-local'
    world.component_groups=5
    if action=='equilibrate':
        receipt=build_static_a0(directory,folder,evidence(metadata['source']['labels']),tuple(frame['shape_zyx']),frame)
        if not world.records:
            raise ValueError('No PETSc linear equations during assembly')
    else:
        receipt=read(directory/'build-receipt.json')
        package=directory/'package'
        if sha256_file(package/'package.json')!=receipt['package_sha256']:
            raise ValueError('A0 package changed before independent readback')
        index,data=interface_package.load(package)
        original=interface_package.open_state(package,index,0.)
        original.verify()
        if original.manifest['id']!=receipt['checkpoint'] or original.manifest['clock_s']!=0.:
            raise ValueError('Unexpected prepared native state')
        verify_checkpoint(data,original,directory,directory/'independent-readback.json')
    _write_json(directory/(action+'-worker.json'),dict(action=action,process_id=os.getpid(),ranks=world.size,
        input_sha256=sha256_file(folder/'a0-input.json'),checkpoint=receipt['checkpoint'],libraries=loaded,
        clock_s=receipt['clock_s'],equations=world.records))


def main():
    from mpi4py import MPI
    from geochemistry.v250.petsc_transport_condensed import CondensedTransportWorld
    action,path=sys.argv[1:]
    directory=Path(path).resolve()
    if (MPI.COMM_WORLD.size!=30 or action not in ('equilibrate','reopen')
            or os.environ.get('FRREACT_LAUNCHER_HOLDS_SLOT')!='1'):
        raise ValueError('Use the single-slot study entry')
    world=CondensedTransportWorld(MPI.COMM_WORLD)
    qualified=checked_contract()['libraries']
    try:
        loaded=libraries(qualified)
        if not world.petsc.Sys.hasExternalPackage('superlu_dist'):
            raise ValueError('Missing SuperLU_DIST')
        error=None
    except Exception as exc:
        error=f'rank {world.rank}: {exc}'
    failures=list(filter(None,MPI.COMM_WORLD.allgather(error)))
    if failures:
        raise ValueError(failures)
    previous=Path.cwd()
    with TemporaryDirectory(prefix='frreact-initial-') as scratch:
        os.chdir(scratch)
        try:
            if world.rank:
                world.serve()
            else:
                try:
                    with world.activate():
                        coordinate(world,action,directory,loaded)
                finally:
                    world.dispatch('stop')
        finally:
            os.chdir(previous)


if __name__=='__main__':
    main()
