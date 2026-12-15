"""The committed native files of a partitioned reaction checkpoint.

The coordinator owns the global cell order. Each worker writes an ordinary
ReactionModule checkpoint for its contiguous slice and never edits another
worker's files. The index is published only after every native file is closed.
"""
from contextlib import ExitStack
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


SCHEMA = 'frlbm-native-reaction-partitions/1'
RANK_SCHEMA = 'frreact.native-reaction-partitions/2'
SHARD_SCHEMA = 'frreact.native-reaction-partitions/3'
INDEX = 'checkpoint.json'
WORKER_FILES = ('checkpoint.json','engine.raw')


def allocation(cells, workers):
    """Distribute one contiguous, nonempty range to each worker."""
    if type(cells) is not int or type(workers) is not int or not 1<=workers<=cells:
        raise ValueError('Chemistry requires at least one wet reactor per worker')
    return [(i*cells//workers,(i+1)*cells//workers) for i in range(workers)]


def validate_allocation(ranges, count):
    cursor=0
    for start,stop in ranges:
        if type(start) is not int or type(stop) is not int or start!=cursor or not start<stop<=count:
            raise ValueError('Partitioned native state must cover each global cell exactly once')
        cursor=stop
    if cursor!=count or count<1:
        raise ValueError('Partitioned native state does not cover the full wet domain')


def _sha(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def _worker(folder, position):
    return folder/f'rank-{position:03d}'


def worker_ranks(doc):
    """Version 1 used ranks 1..N. Version 2 binds every actual communicator rank."""
    count = len(doc['shards'])
    if doc.get('schema') == SCHEMA:
        return list(range(1, count+1))
    size = doc.get('communicator_size')
    if type(size) is not int or size < 1:
        raise ValueError('Invalid native chemistry communicator size')
    if doc.get('schema') == SHARD_SCHEMA:
        if doc.get('logical_shards') != count or size > count:
            raise ValueError('Invalid native chemistry checkpoint shard count')
        for shard, row in enumerate(doc['shards']):
            if row.get('physical_mpi_rank') != shard % size:
                raise ValueError('Invalid chemistry shard to MPI rank map')
    elif doc.get('schema') != RANK_SCHEMA or size != count:
        raise ValueError('Invalid native chemistry communicator identity')
    ranks = [row.get('rank') for row in doc['shards']]
    if any(type(rank) is not int for rank in ranks) or ranks != list(range(count)):
        raise ValueError('Missing, reordered or duplicate native chemistry rank')
    return ranks


def _verify_work(work, rank, start, stop, size):
    counts=('rank','communicator_size','pid','cells','native_threads','successful_updates',
            'failed_updates','cell_updates','start','stop')
    if (any(type(work.get(key)) is not int for key in counts)
            or (work['rank'],work['communicator_size'],work['start'],work['stop'])!=(rank,size,start,stop)
            or work['cells']!=stop-start or work['native_threads']!=1 or work['pid']<1
            or min(work['successful_updates'],work['failed_updates'])<0
            or work['cell_updates']!=(stop-start)*work['successful_updates']):
        raise ValueError('Measured native chemistry work disagrees with its assigned shard')
    elapsed=work.get('native_update_wall_s')
    threads=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')
    if (type(elapsed) not in (float,int) or not np.isfinite(elapsed) or elapsed<0
            or work.get('thread_environment')!={key:'1' for key in threads}):
        raise ValueError('Invalid measured native timing or nested-thread allocation')


def write_index(folder, ranges, *, time_s, components, rank_work=None):
    """Register ordinary worker checkpoints already written below this folder."""
    folder=Path(folder)
    ranges=list(ranges)
    count=ranges[-1][1] if ranges else 0
    validate_allocation(ranges,count)
    names=list(components)
    if not np.isfinite(time_s) or time_s<0. or not names or len(names)!=len(set(names)):
        raise ValueError('Invalid time or component axis for partitioned native state')
    shards=[]
    common=None
    if rank_work is not None and len(rank_work)!=len(ranges):
        raise ValueError('Missing native work receipt for a partition')
    shared = bool(rank_work and 'physical_mpi_rank' in rank_work[0])
    size = rank_work[0]['communicator_size'] if shared else len(ranges)
    for index,(start,stop) in enumerate(ranges):
        position = index+1 if rank_work is None else index
        worker=_worker(folder,position)
        meta=json.loads((worker/INDEX).read_bytes())
        if (meta['n']!=stop-start or meta['time_s']!=time_s or meta['components']!=names
                or not meta.get('engine_extension_sha256')):
            raise ValueError(f'Native worker {position} has inconsistent axes, time, or runtime')
        identity=(meta['database_sha256'],meta['engine_extension_sha256'])
        if common is not None and common!=identity:
            raise ValueError('Native chemistry workers must use one database and runtime')
        common=identity
        shard=dict(start=start,stop=stop,files={name:_sha(worker/name) for name in WORKER_FILES})
        if rank_work is not None:
            receipt=rank_work[index]
            _verify_work(receipt,index,start,stop,size)
            if shared:
                if receipt.get('physical_mpi_rank') != index % size:
                    raise ValueError('Native worker returned an incorrect physical rank')
                shard['physical_mpi_rank'] = receipt['physical_mpi_rank']
            shard.update(rank=index,work=receipt)
        shards.append(shard)
    result=dict(schema=SCHEMA if rank_work is None else RANK_SCHEMA,n=count,time_s=time_s,components=names,
                database_sha256=common[0],engine_extension_sha256=common[1],shards=shards)
    if rank_work is not None:
        result['communicator_size']=size
        if shared:
            result.update(schema=SHARD_SCHEMA,logical_shards=len(ranges))
    # Exclusive create: the caller must write a fresh, unregistered stage.
    with (folder/INDEX).open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    return result


def _files(doc):
    shards=doc['shards']
    validate_allocation([(row['start'],row['stop']) for row in shards],doc['n'])
    for position,row in zip(worker_ranks(doc),shards,strict=True):
        if doc['schema'] in (RANK_SCHEMA,SHARD_SCHEMA):
            _verify_work(row['work'],position,row['start'],row['stop'],doc['communicator_size'])
        if set(row['files'])!=set(WORKER_FILES):
            raise ValueError(f'Invalid checkpoint file set for chemistry worker {position}')
        for name,expected in row['files'].items():
            if len(expected)!=64 or any(ch not in '0123456789abcdef' for ch in expected):
                raise ValueError(f'Invalid digest for chemistry worker {position}')
            yield f'rank-{position:03d}/{name}',expected


def members(folder):
    """Return relative files to register and to verify through the result store."""
    folder=Path(folder)
    doc=json.loads((folder/INDEX).read_bytes())
    if doc.get('schema') not in (SCHEMA,RANK_SCHEMA,SHARD_SCHEMA):
        if 'schema' in doc or 'shards' in doc or 'raw_sha256' not in doc or not (folder/'engine.raw').is_file():
            raise ValueError('Unknown legacy native chemistry checkpoint')
        return [INDEX,'engine.raw']
    return [INDEX,*[name for name,_ in _files(doc)]]


def read_index(folder, *, expected_ranges=None):
    """Verify all rank files before any worker restores its local model."""
    folder=Path(folder)
    doc=json.loads((folder/INDEX).read_bytes())
    for name,expected in _files(doc):
        target=folder/name
        if target.resolve()!=folder.resolve()/name or _sha(target)!=expected:
            raise ValueError(f'Native chemistry partition member changed: {name}')
    if expected_ranges is not None:
        current=[(item['start'],item['stop']) for item in doc['shards']]
        if current!=list(expected_ranges):
            raise ValueError('Native chemistry checkpoint requires its original cell allocation')
    return doc


def repartition_equilibrium(source, destination, ranges, ranks, assembly_identity):
    """Stage the same finite equilibrium cells under new native worker owners.

    The model identities on both sides come from the original physical assembly
    inputs. An existing native index remains immutable.
    """
    from geochemistry.v200.native_raw_partition import write_uniform_equilibrium_raw

    source, destination = Path(source), Path(destination)
    doc = read_index(source)
    ranges, ranks = list(ranges), list(ranks)
    validate_allocation(ranges,doc['n'])
    if ranks not in (list(range(len(ranges))),list(range(1,len(ranges)+1))):
        raise ValueError('New native owners must use a supported contiguous rank allocation')
    time_s, components = doc['time_s'], doc['components']
    for rank, row in zip(worker_ranks(doc),doc['shards'],strict=True):
        meta = json.loads((_worker(source,rank)/INDEX).read_bytes())
        identity = assembly_identity(row['start'],row['stop'])
        if (any(meta.get(key)!=value for key,value in identity.items())
                or meta.get('raw_sha256')!=row['files']['engine.raw']
                or meta.get('engine_extension_sha256')!=doc['engine_extension_sha256']
                or meta.get('database_sha256')!=doc['database_sha256']
                or meta.get('components')!=components or meta.get('time_s')!=time_s
                or 'native_precision' in meta):
            raise ValueError(f'Archived equilibrium rank {rank} differs from its source assembly')
    identities = [assembly_identity(start,stop) for start,stop in ranges]
    if any(row.get('database_sha256')!=doc['database_sha256'] or row.get('n')!=stop-start
           for row,(start,stop) in zip(identities,ranges,strict=True)):
        raise ValueError('Target assembly differs from the native database or cell counts')
    destination.mkdir(exist_ok=False)
    folders = [_worker(destination,rank) for rank in ranks]
    for path in folders:
        path.mkdir()
    with ExitStack() as stack:
        streams = [(stack.enter_context((_worker(source,rank)/'engine.raw').open('rb')),
                    range(row['start'],row['stop']))
                   for rank,row in zip(worker_ranks(doc),doc['shards'],strict=True)]
        write_uniform_equilibrium_raw(streams,[range(start,stop) for start,stop in ranges],
                                      [folder/'engine.raw' for folder in folders])
    for folder, identity in zip(folders,identities,strict=True):
        receipt = dict(identity,components=components,time_s=time_s,
                       engine_extension_sha256=doc['engine_extension_sha256'],raw_sha256=_sha(folder/'engine.raw'))
        (folder/INDEX).write_text(json.dumps(receipt,allow_nan=False)+'\n')
        (folder/'engine.raw.phases').unlink()
    return doc


def join_cells(partitions, ranges):
    """Return per-cell output in global order, checking the returned cell axes."""
    parts=list(partitions)
    ranges=list(ranges)
    if not ranges or len(parts)!=len(ranges):
        raise ValueError('Each chemistry worker must return one result')
    validate_allocation(ranges,ranges[-1][1])
    values=[np.asarray(part) for part in parts]
    shape=values[0].shape[1:]
    for array,(start,stop) in zip(values,ranges,strict=True):
        if array.shape!=(stop-start,*shape):
            raise ValueError('Chemistry worker returned inconsistent result axes')
    return np.concatenate(values,axis=0)
