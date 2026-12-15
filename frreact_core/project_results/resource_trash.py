"""Recoverable resource visibility and explicit, dependency-checked purging."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from uuid import uuid4

from .store import NAME_RE, StoreError, _path_lock, _safe_name, _write_json, sha256_file, utc_now

SCHEMA = 'ctpro-resource-trash/1.0'
ACTIVE = {'CREATED', 'REGISTERED', 'QUEUED', 'QUEUED_WAITING_FOR_SLOT', 'RUNNING', 'CANCELLING'}
ARCHIVED = {'TRASHED', 'PREPARING_PURGE', 'PURGING', 'PURGE_FAILED', 'PURGED'}
MODES = {'trash', 'restore', 'permanent'}
PURGE_RETRY = {'PURGING', 'PURGE_FAILED'}


def _location(root):
    directory = root / '.v200-resources'
    if directory.resolve() != directory or (directory/'state.json').is_symlink():
        raise StoreError('资源管理目录或状态使用了符号链接')
    return directory


def _json(path, default):
    if path.is_symlink():
        raise StoreError(f'资源依赖使用了符号链接：{path.name}')
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return default


def _state(root):
    file = _location(root) / 'state.json'
    data = _json(file, {'schema': SCHEMA, 'entries': {}})
    if data.get('schema') != SCHEMA or not isinstance(data.get('entries'), dict):
        raise StoreError('回收站状态无法验证')
    return data


def _key(project, run=''):
    return project + '/' + run


def _covered(entry, resource):
    return entry[0] == resource[0] and (not entry[1] or entry[1] == resource[1])


def hidden(root, project, run=''):
    entries = _state(root)['entries']
    keys = (_key(project), _key(project, run)) if run else (_key(project),)
    return any(entries.get(key, {}).get('status') in ARCHIVED for key in keys)


def hidden_runs(root, project):
    return {row['run_id'] for row in _state(root)['entries'].values()
            if row['project_id'] == project and row.get('run_id') and row['status'] in ARCHIVED}


def guard(store):
    path = _location(store.root) / 'operation'
    if path.with_suffix('.lock').is_symlink():
        raise StoreError('资源操作锁必须位于正式项目存储')
    return _path_lock(path)


def _owned(store, obj):
    project, run = obj
    top = store.root / project
    if top.resolve() != top or not top.is_dir():
        raise StoreError('项目已不存在或并非原目录')
    if not run:
        from .project_entry import inspect
        info = inspect(store, project)
        header = top/('input/import_receipt.json' if info['has_input'] else 'project.json')
        return top, info['name'], sha256_file(header)
    path = top / 'results' / run
    manifest = path/'run_manifest.json'
    if path.resolve() != path or not path.is_dir() or manifest.is_symlink():
        raise StoreError('运行已不存在或并非原目录')
    record = _json(manifest, None)
    if not record or (record.get('project_id'), record.get('run_id')) != obj:
        raise StoreError('仅管理所属项目下具有匹配清单的登记运行')
    from .display_names import catalogue
    name = catalogue(store, project).get('runs', {}).get(run) or record.get('title') or run
    return path, name, sha256_file(manifest)


def _quarantine_path(store, row):
    project = _safe_name(row['project_id'], 'project ID')
    run = row['run_id']
    original = store.root/project
    if run:
        original = original/'results'/_safe_name(run, 'run ID')
    relative = PurePosixPath(row['quarantine'])
    if (len(relative.parts) != 3 or relative.parts[0] != 'purge'
            or not NAME_RE.fullmatch(relative.parts[1]) or not relative.parts[2].isdecimal()):
        raise StoreError('永久删除的隔离记录路径无效')
    saved = _location(store.root)/relative
    if (saved.resolve() != saved or original.resolve() != original
            or saved.is_symlink() or original.is_symlink()):
        raise StoreError('永久删除路径使用了别名')
    return original, saved


def _matches_quarantine(saved, entry):
    if not saved.is_dir():
        raise StoreError('隔离目录不存在或已被替换')
    info = saved.stat()
    if entry.get('quarantine_identity') != [info.st_dev, info.st_ino]:
        raise StoreError('隔离目录身份发生变化，请核查操作记录')


def _finish_purge(entries, entry):
    entry['status'] = 'PURGED'
    entry['updated_at'] = utc_now()
    entry.pop('error', None)
    if not entry['run_id']:
        for child in entries.values():
            if child['project_id'] == entry['project_id']:
                child['status'] = 'PURGED'


def _size(path):
    total = 0
    stat_hash = hashlib.sha256()
    for folder, directories, files in os.walk(path):
        directories.sort()
        for name in sorted(directories + files):
            item = Path(folder)/name
            if item.is_symlink():
                raise StoreError('对象包含符号链接，需核查实际数据归属')
            info = item.stat()
            if item.is_file():
                total += info.st_size
            elif not item.is_dir():
                raise StoreError('对象包含非常规文件，需核查实际数据归属')
            stat_hash.update(json.dumps([item.relative_to(path).as_posix(), info.st_ino, info.st_size,
                                         info.st_mtime_ns]).encode())
    return total, stat_hash.hexdigest()


def _resources(items):
    if not isinstance(items, list) or not 1 <= len(items) <= 100:
        raise ValueError('请选择 1 至 100 个对象')
    pairs = []
    for row in items:
        if not isinstance(row, dict) or set(row) != {'project_id', 'run_id'}:
            raise ValueError('资源身份需要项目 ID 和运行 ID')
        p, r = row['project_id'], row['run_id']
        if not isinstance(p, str) or p != _safe_name(p, 'project ID'):
            raise ValueError('无法识别项目 ID')
        if not isinstance(r, str) or (r and r != _safe_name(r, 'run ID')):
            raise ValueError('无法识别运行 ID')
        if (p, r) in pairs:
            raise ValueError('同一对象只能选择一次')
        pairs.append((p, r))
    if any((p, '') in pairs for p, r in pairs if r):
        raise ValueError('已选择整个项目时，请取消重复选择其下运行')
    return pairs


def _references(document, project, root):
    """Only structured run references and project-relative or owned absolute paths."""
    refs = set()
    ignored = {'project_path', 'output_directory', 'recorded_output_directory', 'destination',
               'archive_path', 'source_package_hash', 'scenario_id', 'project_id', 'title'}

    def walk(obj, owner, key=''):
        if isinstance(obj, dict):
            neighbour = obj.get('source_project_id', obj.get('project_id', owner))
            owner = neighbour if isinstance(neighbour, str) and NAME_RE.fullmatch(neighbour) else owner
            foreign = obj.get('source_project_id')
            if isinstance(foreign, str) and NAME_RE.fullmatch(foreign) and foreign != project:
                refs.add((foreign, ''))
            for field, value in obj.items():
                if field not in ignored:
                    if field.startswith(('results/', '/')):
                        walk(field, owner, 'path')
                    walk(value, owner, field)
        elif isinstance(obj, list):
            for value in obj:
                walk(value, owner, key)
        elif isinstance(obj, str):
            if key.endswith('run_id') and NAME_RE.fullmatch(obj):
                refs.add((owner, obj))
            elif obj.startswith('results/') or obj.startswith('/'):
                parts = PurePosixPath(obj).parts
                if '..' in parts:
                    return
                if parts and parts[0] == 'results' and len(parts) >= 3 and NAME_RE.fullmatch(parts[1]):
                    refs.add((owner, parts[1]))
                elif obj.startswith('/'):
                    try:
                        tail = Path(obj).relative_to(root).parts
                    except ValueError:
                        return
                    if len(tail) >= 2 and NAME_RE.fullmatch(tail[0]):
                        run = tail[2] if len(tail) >= 3 and tail[1] == 'results' and NAME_RE.fullmatch(tail[2]) else ''
                        refs.add((tail[0], run))

    walk(document, project)
    return refs


def _dependencies(store):
    for top in sorted(store.root.iterdir()):
        if not NAME_RE.fullmatch(top.name) or not top.is_dir() or top.is_symlink():
            continue
        project = top.name
        for manifest in sorted((top/'results').glob('*/run_manifest.json')):
            if manifest.resolve() != manifest:
                raise StoreError('检测到别名运行路径，无法确认删除影响')
            row = _json(manifest, None)
            if not isinstance(row, dict) or row.get('run_id') != manifest.parent.name:
                raise StoreError('登记运行身份不一致，无法确认删除影响')
            owner = (project, row['run_id'])
            legacy = row.get('project_id') is None
            if not legacy and row['project_id'] != project:
                raise StoreError('登记运行项目不一致，无法确认删除影响')
            payload = row if legacy else {
                k: row.get(k) for k in ('input_hashes', 'context', 'parameters', 'source_package', 'source_run_id', 'source_field_run_id')}
            refs = _references(payload, project, store.root)
            yield owner, 'legacy' if legacy else 'run', owner[1], refs
        config = top/'settings/geochemistry/v200'
        for file in [config/'scenario.json', *sorted((config/'revisions').glob('*.json'))]:
            if file.resolve() != file:
                raise StoreError('检测到别名情景路径，无法确认删除影响')
            data = _json(file, None)
            if data:
                yield (project, ''), 'scenario', file.relative_to(top).as_posix(), _references(
                    data.get('scenario', data), project, store.root)


def _jobs(store, project):
    journal = _json(store.root/'.v200-simulation/jobs.json', {'jobs': []})
    if not isinstance(journal.get('jobs'), list):
        raise StoreError('流动任务日志无法验证')
    for row in journal['jobs']:
        if row.get('project_id') == project:
            yield tuple((row.get(k) or '') for k in ('run_id', 'status', 'id')), 'flow'
    folder = store.root/project/'settings/geochemistry/v200/tasks'
    if folder.resolve() != folder:
        raise StoreError('全域任务路径使用了别名目录')
    for file in sorted(folder.glob('*.json')):
        row = _json(file, {})
        if row.get('project_id') != project:
            raise StoreError('全域任务归属无法核验')
        yield tuple((row.get(k) or '') for k in ('run_id', 'status', 'task_id')), 'chemistry'


def _blockers(store, obj, mode):
    project, run = obj
    blocked = []
    for (job_run, status, task), category in _jobs(store, project):
        if status in ACTIVE:
            blocked.append(dict(kind='active_job', project_id=project, task_id=task, run_id=job_run, status=status))
        elif mode == 'permanent' and category == 'flow' and (not run or job_run == run):
            # Terminal flow jobs must remain resolvable at journal replay.
            blocked.append(dict(kind='flow_journal', project_id=project, task_id=task, run_id=job_run, status=status))
    return blocked


def _describe(store, data, objects, mode):
    if mode not in MODES:
        raise ValueError('无法识别资源操作')
    stored = data['entries']
    rows = []
    for obj in objects:
        p, r = obj
        key = _key(*obj)
        prior = stored.get(key, {})
        try:
            if prior.get('status') in PURGE_RETRY:
                if mode != 'permanent':
                    raise StoreError('已进入永久删除阶段，请核查隔离目录后继续永久删除')
                original, path = _quarantine_path(store, prior)
                if original.exists():
                    raise StoreError('原位置已有对象，请核查隔离记录')
                _matches_quarantine(path, prior)
                name, fingerprint = prior['name'], prior['fingerprint']
            else:
                path, name, fingerprint = _owned(store, obj)
            if mode == 'restore' and (prior.get('status') != 'TRASHED' or prior['fingerprint'] != fingerprint):
                raise StoreError('回收记录与原对象身份不一致')
            if r and stored.get(_key(p), {}).get('status') in ARCHIVED and prior.get('status') not in PURGE_RETRY:
                raise StoreError('请先恢复整个项目')
            if mode == 'trash' and prior.get('status') in ARCHIVED:
                raise StoreError('所选对象已经在回收站')
            blockers = _blockers(store, obj, mode)
            if mode == 'permanent' and not r:
                blockers.extend(dict(kind='pending_child_purge', project_id=p, run_id=entry['run_id'])
                    for entry in stored.values() if entry['project_id'] == p and entry['run_id']
                    and entry['status'] in PURGE_RETRY)
            size, tree_revision = _size(path)
            rows.append(dict(project_id=p, run_id=r, name=name, fingerprint=fingerprint,
                bytes=size, tree_revision=tree_revision, prior_state=prior.get('status'), blockers=blockers, dependents=[],
                child_trash=sum(row.get('status') == 'TRASHED' and row['project_id'] == p and bool(row['run_id'])
                    for row in stored.values()) if not r else 0))
        except (StoreError, OSError) as error:
            rows.append(dict(project_id=p, run_id=r, blockers=[dict(kind='identity', detail=str(error))], dependents=[]))
    if mode == 'restore':
        return rows
    for owner, kind, label, refs in _dependencies(store):
        for obj, row in zip(objects, rows, strict=True):
            if mode == 'permanent' and kind == 'legacy' and obj == (owner[0], ''):
                row['blockers'].append(dict(kind='legacy_identity', project_id=owner[0], run_id=owner[1], reference=label))
            if any(_covered(obj, src) for src in refs) and (not _covered(obj, owner) or kind == 'scenario' and obj[1]):
                row['dependents'].append(dict(kind=kind, project_id=owner[0], run_id=owner[1], reference=label))
    if mode == 'permanent':
        admitted = {obj for obj, row in zip(objects, rows, strict=True) if not row['blockers']}
        while True:
            refused = set()
            for obj, row in zip(objects, rows, strict=True):
                if obj not in admitted:
                    continue
                for ref in row['dependents']:
                    owner = (ref['project_id'], ref['run_id'])
                    if not any(_covered(selected, owner) for selected in admitted):
                        row['blockers'].append(ref | {'kind': 'retained_' + ref['kind']})
                        refused.add(obj)
            if not refused:
                break
            admitted -= refused
    return rows


def _preview(store, data, pairs, mode):
    rows = _describe(store, data, pairs, mode)
    fingerprint = hashlib.sha256(json.dumps([mode, rows], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return dict(mode=mode, rows=rows, fingerprint=fingerprint)


def preview(store, items, mode):
    with guard(store):
        return _preview(store, _state(store.root), _resources(items), mode)


def list_trash(store):
    return [row for row in _state(store.root)['entries'].values() if row['status'] != 'PURGED']


def apply(store, items, mode, fingerprint):
    pairs = _resources(items)
    with guard(store):
        data = _state(store.root)
        previewed = _preview(store, data, pairs, mode)
        if previewed['fingerprint'] != fingerprint:
            raise StoreError('对象或其依赖已改变，请重新预览')
        path = _location(store.root)/'state.json'
        entries = data['entries']
        results = []
        ready = []
        retry = []
        for obj, row in zip(pairs, previewed['rows'], strict=True):
            if row['blockers']:
                results.append(row | {'status': 'BLOCKED'})
                continue
            key = _key(*obj)
            if mode == 'permanent' and row['prior_state'] in PURGE_RETRY:
                retry.append((row, key))
                continue
            ready.append((obj, row, key))
            if mode == 'restore':
                del entries[key]
            else:
                entries[key] = dict(project_id=obj[0], run_id=obj[1], name=row['name'],
                    bytes=row['bytes'], fingerprint=row['fingerprint'], updated_at=utc_now(),
                    status='TRASHED' if mode=='trash' else 'PREPARING_PURGE')
        if mode != 'permanent':
            _write_json(path, data)
            results.extend(row | {'status': 'TRASHED' if mode=='trash' else 'RESTORED'}
                           for _, row, _ in ready)
        else:
            results.extend(_purge(store, path, data, ready))
            for row, key in retry:
                entry = entries[key]
                original, saved = _quarantine_path(store, entry)
                if original.exists():
                    raise StoreError('原位置已有对象，请核查隔离记录')
                _matches_quarantine(saved, entry)
                results.append(_delete_quarantine(store, path, data, saved, row, key))
        return {'results': results}


def _purge(store, state_path, data, ready):
    if not ready:
        return
    if not shutil.rmtree.avoids_symlink_attacks:
        raise StoreError('此文件系统的删除器不提供符号链接保护')
    directory = _location(store.root)/'purge'
    if directory.resolve() != directory:
        raise StoreError('永久删除暂存路径不得为别名')
    directory.mkdir(exist_ok=True)
    batch = directory/uuid4().hex
    batch.mkdir()
    moved = []
    entries = data['entries']
    for i, (_, row, key) in enumerate(ready):
        entries[key].update(quarantine=(batch/str(i)).relative_to(_location(store.root)).as_posix(),
                            pre_purge_status=row['prior_state'])
    _write_json(state_path, data)
    try:
        for i, (obj, row, key) in enumerate(ready):
            path, _, _ = _owned(store, obj)
            dest = batch/str(i)
            path.rename(dest)
            moved.append((path, dest, row, key))
    except (OSError, StoreError) as error:
        for path, dest, _, _ in reversed(moved):
            dest.rename(path)
        for _, _, key in ready:
            _rollback_entry(entries, key)
        _write_json(state_path, data)
        for _, row, _ in ready:
            yield row | {'status': 'FAILED', 'error': str(error)}
        return
    for _, saved, _, key in moved:
        info = saved.stat()
        entries[key].update(status='PURGING', quarantine_identity=[info.st_dev, info.st_ino])
    _write_json(state_path, data)
    for _, dest, row, key in moved:
        yield _delete_quarantine(store, state_path, data, dest, row, key)


def _delete_quarantine(store, state_path, data, saved, row, key):
    if not shutil.rmtree.avoids_symlink_attacks:
        raise StoreError('此文件系统的删除器不提供符号链接保护')
    entry = data['entries'][key]
    _matches_quarantine(saved, entry)
    entry.update(status='PURGING', updated_at=utc_now())
    _write_json(state_path, data)
    before = shutil.disk_usage(store.root).free
    try:
        shutil.rmtree(saved)
    except OSError as error:
        entry.update(status='PURGE_FAILED', error=str(error), updated_at=utc_now())
        result = row | {'status': 'PURGE_FAILED', 'error': str(error)}
    else:
        _finish_purge(data['entries'], entry)
        result = row | {'status': 'DELETED', 'observed_free_change_bytes': shutil.disk_usage(store.root).free - before}
    _write_json(state_path, data)
    try:
        saved.parent.rmdir()
    except OSError:
        pass
    return result


def _rollback_entry(entries, key):
    row = entries[key]
    if row.pop('pre_purge_status', 'TRASHED') is None:
        del entries[key]
        return
    row['status'] = 'TRASHED'
    row.pop('quarantine', None)
    row.pop('quarantine_identity', None)


def recover_prepared(store):
    """Reconcile interrupted moves and surface pending erasures for explicit review."""
    with guard(store):
        data = _state(store.root)
        recovered = False
        for key, row in tuple(data['entries'].items()):
            if row['status'] not in {'PREPARING_PURGE', 'PURGING'}:
                continue
            if row['status'] == 'PREPARING_PURGE':
                original, saved = _quarantine_path(store, row)
                if saved.exists() and not original.exists():
                    saved.rename(original)
                elif saved.exists() or not original.exists():
                    raise StoreError('待恢复对象的原位置存在冲突，请人工核查')
                _rollback_entry(data['entries'], key)
            else:
                try:
                    original, saved = _quarantine_path(store, row)
                    if original.exists():
                        raise StoreError('原位置已有对象，请核查隔离记录')
                    if saved.exists():
                        _matches_quarantine(saved, row)
                        row.update(status='PURGE_FAILED', error='上次删除中断，核对隔离记录后可继续永久删除')
                    else:
                        _finish_purge(data['entries'], row)
                except (OSError, StoreError) as error:
                    row.update(status='PURGE_FAILED', error=str(error))
            row['updated_at'] = utc_now()
            recovered = True
        if recovered:
            _write_json(_location(store.root)/'state.json', data)


def ensure_write_target(store, payload):
    """A retained archived source resolves for read-only provenance."""
    project = payload.get('project_id') or (payload.get('scenario') or {}).get('project_id')
    if not project:
        return
    if hidden(store.root, project):
        raise StoreError('当前项目在回收站，请先恢复')
    for source_project, run in _references(payload, project, store.root):
        if run and hidden(store.root, source_project, run):
            raise StoreError(f'输入 {run} 在回收站，请先恢复')


def catalogue(store, scope, project=None):
    if scope == 'trash':
        return list_trash(store)
    if scope == 'projects':
        from .project_entry import folders
        rows = []
        for row in folders(store)['folders']:
            try:
                path, label, _ = _owned(store, (row['project_id'], ''))
                rows.append({'project_id': row['project_id'], 'run_id': '', 'name': label,
                             'modified_at': path.stat().st_mtime})
            except (OSError, StoreError) as error:
                rows.append({'project_id': row['project_id'], 'run_id': '', 'name': row['name'],
                             'unavailable_reason': str(error)})
        return rows
    if scope not in ('runs', 'roi', 'analysis'):
        raise ValueError('请选择一个资源范围')
    if hidden(store.root, project):
        raise StoreError('请先恢复项目')
    from .display_names import catalogue as names
    from geochemistry.v200.structure import ROI_SCENARIOS
    labels = names(store, project).get('runs', {})
    rows = []
    for run in store.list_runs(project, verify_dependencies=False):
        if run.get('legacy'):
            continue
        is_roi = run.get('scenario_id') in ROI_SCENARIOS
        if (scope == 'roi' and not is_roi) or (scope == 'analysis' and run.get('scenario_id') != 'imported_structure_baseline'):
            continue
        rid = run['run_id']
        rows.append(dict(project_id=project, run_id=rid, kind='roi' if is_roi else run.get('run_type'),
                         name=labels.get(rid) or run.get('title') or rid, status=run.get('status'),
                         created_at=run.get('creation_time')))
    return rows
