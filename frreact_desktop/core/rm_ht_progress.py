"""Read transient HT trial diagnostics without promoting them to results."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import re

from geochemistry.v250.step_clock import partition
from frreact_core.native_status import lock_held

REASONS = {'growth': '增步复核', 'feed_exchange': '换液复核', 'periodic': '定期复核',
           'reversal': '反应反向复核', 'rate_change': '反应速率变化复核',
           'priority': '重点矿物复核', 'local_followup': '局部细分后全域复核',
           'first_long_step': '首次长步复核', 'retry': '缩步重试', 'contact_revision': '接触规则变更复核'}


def _read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
        raise ValueError('Unexpected trial metadata')
    return path.read_bytes()


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _native(path, status, limit):
    raw = _read(path)
    record = json.loads(raw)
    at = datetime.fromisoformat(record['at'])
    if (record['schema'] != 'rm-ht-progress/1' or record['task'] != status['task']
            or record['parent'] != status['checkpoint']
            or any(not _seconds(record[k]) or record[k] != status[k] for k in ('accepted_s', 'trial_s'))
            or not datetime.fromisoformat(status['at']) <= at <= datetime.now(timezone.utc)):
        return
    nodes, i, done = record['nodes'], record['node'], record['completed']
    phase, reason, calls = record['phase'], record['reason'], record['calls']
    if (not all(type(x) is int and x >= 0 for x in (nodes, i, done, calls))
            or not 0 <= i < nodes <= limit or nodes & (nodes-1)
            or phase not in ('solving', 'checking', 'closing', 'refining')
            or (reason is not None and reason not in REASONS)
            or (done != i if phase == 'solving' else (i, done) != (nodes-1, nodes))):
        return
    attempts = record['attempts']
    if not isinstance(attempts, list) or len(attempts) > limit.bit_length():
        return
    finished = phase in ('closing', 'refining')
    expected = nodes if finished else nodes//2
    total = 0
    for row in reversed(attempts):
        if (not expected or type(row['nodes']) is not int or row['nodes'] != expected
                or type(row['calls']) is not int or row['calls'] < 0
                or (row['comparison'] is not None and not isinstance(row['comparison'], dict))):
            return
        expected //= 2
        total += row['calls']
    if total > calls or (finished and (not attempts or total != calls)):
        return
    # A malformed diagnostic must not break strict JSON output for other jobs.
    json.dumps(attempts, allow_nan=False)
    result = dict(source='solver', nodes=nodes, completed_nodes=done,
                  current_node=i+1 if phase == 'solving' else None, at=record['at'],
                  phase=phase, reason=reason, calls=calls, attempts=attempts,
                  pass_number=len(attempts) if finished else len(attempts)+1)
    if 'domains_done' in record or 'domains' in record:
        n, size = record['domains_done'], record['domains']
        if (phase != 'solving' or type(n) is not int or type(size) is not int
                or not 0 <= n <= size or not size):
            return
        result.update(domains_done=n, domains=size)
    if 'local_domains' in record:
        m=record['local_domains']
        if type(m) is not int or m<1 or m!=result.get('domains',m):
            return
        result['local_domains']=m
    if _read(path) == raw:
        return result


def _legacy(folder, status, key, limit, since):
    """A completed prefix determines one exact dyadic partition or none."""
    stamp = folder.stat()
    children = {d.name for d in folder.glob('node-*')}
    if (not 0 < len(children) <= limit or
            children != {f'node-{i}' for i in range(len(children))}):
        return
    clocks, counts = [], []
    for i in range(len(children)):
        node = folder / f'node-{i}'
        path = node / 'chemical.json'
        if node.is_symlink() or not node.is_dir() or (node / 'rejected.json').exists():
            return
        if i == len(children)-1 and not path.exists():
            break
        receipt = json.loads(_read(path))
        controls = receipt['controls']
        if (path.stat().st_mtime_ns < since or controls['parent'] != status['checkpoint']
                or controls['request'] != key or controls['scope'] != 'CT_PRODUCTION'
                or controls['engine'] != 'PhreeqcRM' or controls['accepted_s'] != 0
                or not _seconds(controls['chemical_s'])):
            return
        clocks.append(controls['chemical_s'])
        counts.append(receipt.get('amr_native_calls'))
    if not clocks:
        return
    start, end = status['accepted_s'], status['trial_s']
    matches = [n for n in (1 << i for i in range(limit.bit_length()))
               if n >= len(children) and partition(start, end, n)[1:1+len(clocks)] == tuple(clocks)]
    after = folder.stat()
    if (len(matches) != 1 or stamp.st_ino != after.st_ino or stamp.st_mtime_ns != after.st_mtime_ns):
        return
    solving = len(children) > len(clocks)
    result = dict(source='inferred', nodes=matches[0], completed_nodes=len(clocks),
                  current_node=len(children) if solving else None,
                  phase='solving' if solving else 'receipts')
    # Earlier passes have already been discarded. Do not extrapolate from
    # the node count: a retry may have begun at a finer resolution.
    if all(type(n) is int and n >= 0 for n in counts):
        result['pass_receipt_calls'] = sum(counts)
    return result


def read_trial(root, run, status=None):
    """Read only a running job's current, uncommitted operation. Fail closed on rotation."""
    try:
        if run['status'] != 'RUNNING':
            return
        key = run['identity_hash']
        if (not re.fullmatch('[0-9a-f]{64}', key) or root.name != key or root.is_symlink()
                or run['id'] != 'run_'+key[:16] or not lock_held(root / 'service.lock')):
            return
        state = root / 'status.json'
        snapshot = _read(state)
        record = json.loads(snapshot)
        if ((status is not None and record != status) or record['event'] != 'TRIAL'
                or record['task'] != run['id'] or record['accepted_s'] != run['accepted_s']
                or not _seconds(record['accepted_s']) or not _seconds(record['trial_s'])
                or record['accepted_s'] >= record['trial_s']):
            return
        rules = record['renewal_controller']
        limit = rules['max_nodes']
        if (type(limit) is not int or not 1 <= limit <= 64 or limit & (limit-1)
                or rules['version'] != record['step_policy'] or rules['sampling'] != 'equal_feed_parcels'):
            return
        parent = record['checkpoint']
        checkpoints = root / 'checkpoints'
        head = checkpoints / 'HEAD.json'
        before = _read(head)
        tip = json.loads(before)[0]
        if (not re.fullmatch('[0-9a-f]{32}', parent) or tip['id'] != parent
                or checkpoints.is_symlink() or (checkpoints / parent).is_symlink()):
            return
        blob = _read(checkpoints / parent / 'manifest.json')
        manifest = json.loads(blob)
        if (sha256(blob).hexdigest() != tip['sha256'] or manifest['id'] != parent
                or manifest['clock_s'] != record['accepted_s']
                or manifest['metadata']['model']['request'] != key):
            return
        path = root / 'internal-progress.json'
        if path.exists() or path.is_symlink():
            result = _native(path, record, limit)
        else:
            since = state.stat().st_mtime_ns
            folders = [d/'reaction' for d in root.glob('tmp*')
                       if not d.is_symlink() and not (d/'reaction').is_symlink()
                       and (d/'reaction').is_dir() and (d/'reaction').stat().st_mtime_ns >= since]
            if len(folders) != 1:
                return
            result = _legacy(folders[0], record, key, limit, since)
        if result and _read(head) == before and _read(state) == snapshot:
            return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError):
        return


def describe(progress):
    """Chinese fragments are translated by the desktop's live language catalog."""
    if not progress:
        return ''
    nodes, current = progress['nodes'], progress['current_node']
    label = (f"本轮已算 {progress['completed_nodes']}/{nodes}" if current is None else
             f"试算节点 {current}/{nodes}")
    if progress['source'] == 'inferred':
        label += '（推断）'
        if 'pass_receipt_calls' in progress:
            label += f" · 本轮已记录化学调用 {progress['pass_receipt_calls']}"
        return label
    parts = [label]
    if 'local_domains' in progress:
        parts.append(f"局部细分化学域 {progress['local_domains']}")
    if 'domains_done' in progress:
        parts.append(f"节点内已算化学域 {progress['domains_done']}/{progress['domains']}")
    if progress['phase'] != 'solving':
        parts.append({'checking': '正在复核', 'closing': '正在核算守恒',
                      'refining': '准备细分'}[progress['phase']])
    if progress.get('reason'):
        parts.append(REASONS[progress['reason']])
    parts.extend([f"试算轮次 {progress['pass_number']}", f"试算累计化学调用 {progress['calls']}"])
    return ' · '.join(parts)
