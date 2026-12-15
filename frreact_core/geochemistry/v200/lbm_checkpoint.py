"""Read and verify the committed native OpenLB checkpoint within a project run."""
import json
from pathlib import Path
import re

from ctpro_version import SOLVER_RELATIVE
from project_results.store import sha256_file
from project_results.workflow import WorkflowRegistry, local_file

from . import simulation

SLOTS = ('solver_checkpoint_slot0', 'solver_checkpoint_slot1')
HEAD = 'solver_checkpoint.meta'
SHA = re.compile('[a-f0-9]{64}')
SHARD = re.compile(r'.+_rank(\d+)_size(\d+)\.dat')


def tokens(owner, path):
    file = local_file(owner,path)
    if file.stat().st_size > 1024:
        raise ValueError('检查点头文件长度无效')
    return file.read_text(encoding='ascii').split()


def committed_files(attempt):
    if (attempt/HEAD).is_symlink():
        return [],[], 'INVALID_GENERATION'
    head = tokens(attempt,HEAD)
    if (len(head) not in (5,6) or (len(head)==6 and head[5] not in SLOTS)
            or not all(SHA.fullmatch(s) for s in head[1:4])
            or not head[0].isdigit() or not head[4].isdigit()):
        return head,[], 'UNBOUND_METADATA'
    step, ranks_token = head[0],head[4]
    slot = head[5] if len(head)==6 else 'solver_checkpoint'
    ranks = int(ranks_token)
    if int(step)<=0 or ranks<=0:
        return head,[], 'INVALID_GENERATION'
    files = [attempt/HEAD]
    if len(head)==6:
        try:
            if (attempt/(slot+'.meta')).is_symlink() or tokens(attempt,slot+'.meta')!=head[:-1]:
                return head,[], 'INVALID_GENERATION'
        except (OSError, ValueError):
            return head,[], 'INVALID_GENERATION'
        files.append(attempt/(slot+'.meta'))
    shards = {}
    for path in attempt.glob(slot+'_rank*_size*.dat'):
        match = SHARD.fullmatch(path.name)
        if match is None:
            continue
        rank, size = map(int,match.groups())
        if size!=ranks or rank>=ranks or rank in shards:
            return head,[], 'INVALID_GENERATION'
        # Reject substituted symlinks even if they reference another local run.
        if path.is_symlink() or not path.is_file() or path.stat().st_size==0:
            return head,[], 'INVALID_GENERATION'
        shards[rank] = path
    if len(shards)!=ranks:
        return head,[], 'MISSING_SHARDS'
    return head,files+[shards[i] for i in sorted(shards)],None


def inspect(store, project, run):
    registry = WorkflowRegistry(store,project)
    trace = registry.run(run)
    root = store.run_dir(project,run)
    result = dict(run_id=run,status='NOT_FOUND',files=[])
    if trace['status'] in simulation.ACTIVE:
        return result|{'status':'ACTIVE'}
    manifest = store.read_manifest(project,run)
    registered = {row['path']:row for row in trace['artifacts']}
    attempt_path = manifest.get('solver_attempt_directory')
    if attempt_path:
        attempt = (registry.root/attempt_path).resolve()
        if not attempt.is_relative_to(root/'solver'):
            raise ValueError('检查点所属求解路径无效')
    elif 'native_lbm/solver/'+HEAD in registered:
        attempt = root/'native_lbm/solver'
    else:
        return result
    if not attempt.resolve().is_relative_to(root):
        raise ValueError('检查点所属求解路径无效')
    if not (attempt/HEAD).is_file():
        return result
    if (attempt/HEAD).is_symlink():
        return result|{'status':'INVALID_GENERATION'}
    head,files,error = committed_files(attempt)
    result.update(head_path=(attempt/HEAD).relative_to(root).as_posix())
    if error:
        return result|dict(status=error,metadata_words=len(head))
    step,mesh,config,source,ranks = head[:5]
    slot = head[5] if len(head)==6 else 'solver_checkpoint'
    result.update(next_step=int(step),ranks=int(ranks),generation=slot,
                  geometry_sha256=mesh,config_sha256=config,source_sha256=source)
    for file in files:
        relative=file.relative_to(root).as_posix()
        if file.is_symlink():
            return result|{'status':'INVALID_GENERATION'}
        sha=sha256_file(file)
        prior=registered.get(relative)
        result['files'].append(dict(path=relative,sha256=sha,registered=prior is not None))
        if prior and prior['sha256']!=sha:
            return result|{'status':'HASH_MISMATCH'}
    conditions_rel=(attempt/'conditions.json').relative_to(root).as_posix()
    summary_rel=(attempt/'summary.json').relative_to(root).as_posix()
    if summary_rel not in registered or conditions_rel not in registered:
        return result|{'status':'CONTEXT_UNVERIFIED'}
    _,cond_file=registry.artifact(run,registered[conditions_rel]['artifact_id'])
    _,summary_file=registry.artifact(run,registered[summary_rel]['artifact_id'])
    conditions=json.loads(cond_file.read_text(encoding='utf-8'))
    summary=json.loads(summary_file.read_text(encoding='utf-8'))
    numerics=conditions['numerics']
    if ((summary['mesh_sha256'],summary['conditions_sha256'],summary['solver_source_sha256'],
         summary['mpi_ranks'],summary['iterations'])!=(mesh,config,source,int(ranks),int(step))
            or conditions['workbench_config_sha256']!=config or conditions['geometry']['sha256']!=mesh
            or numerics['mpi_ranks']!=int(ranks)
            or (conditions.get('project_id'),conditions.get('run_id'))!=(project,run)):
        return result|{'status':'CONTEXT_MISMATCH'}
    paths=conditions['project_relative_paths']
    for key,expected in (('geometry',mesh),('labels',summary['labels_sha256'])):
        rel=paths[key]
        file=local_file(registry.root,rel)
        if not file.is_relative_to(root/'metadata/input_snapshot') or sha256_file(file)!=expected:
            return result|{'status':'CONTEXT_MISMATCH'}
    binary = manifest.get('solver_binary_sha256')
    result.update(solver_binary_sha256=binary,max_steps=numerics['max_steps'],
                  pressure_ramp_steps=max(1,numerics['max_steps']//5))
    if (binary!=simulation.STABLE_BINARY_SHA256
            or sha256_file(simulation.legacy.ROOT/SOLVER_RELATIVE)!=binary):
        return result|{'status':'SOLVER_MISMATCH'}
    if tokens(attempt,HEAD)!=head:
        return result|{'status':'ACTIVE'}
    return result|{'status':'METADATA_MATCH'}
