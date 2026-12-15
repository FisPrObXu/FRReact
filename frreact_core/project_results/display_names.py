"""Mutable labels for project resources with immutable storage identities."""
from pathlib import Path
import unicodedata

from .store import _path_lock, _read_json, _write_json

SIDE_CAR = Path('settings/resource_display_names.json')


def clean(value):
    if not isinstance(value, str):
        raise ValueError('请输入名称')
    value = value.strip()
    if not 1 <= len(value) <= 120 or any(unicodedata.category(c) in ('Cc', 'Cs') for c in value):
        raise ValueError('名称须为 1 至 120 个字符，且不能含控制字符')
    return value


def _path(store, project):
    root = store.project_dir(project)
    sidecar = root / SIDE_CAR
    if sidecar.resolve() != sidecar:
        raise ValueError('名称元数据不得使用符号链接')
    return sidecar


def catalogue(store, project):
    return _read_json(_path(store, project), {})


def rename(store, project, kind, identifier, name, expected):
    from . import project_entry

    value = clean(name)
    sidecar = _path(store, project)
    with _path_lock(sidecar):
        names = catalogue(store, project)
        if kind == 'project':
            if identifier != project:
                raise ValueError('项目名称操作的所有者不一致')
            current = project_entry.inspect(store, project)['name']
            peers = (r['name'] for r in project_entry.folders(store)['folders'] if r['project_id'] != project)
            changes = names
        elif kind == 'run':
            run = store.read_manifest(project, identifier)
            if (run.get('project_id'), run.get('run_id')) != (project, identifier):
                raise ValueError('运行名称操作的所有者不一致')
            changes = names.setdefault('runs', {})
            current = changes.get(identifier) or run.get('title') or identifier
            peers = (changes.get(r['run_id']) or r.get('title') or r['run_id']
                     for r in store.list_runs(project, verify_dependencies=False)
                     if r.get('run_id') and r['run_id'] != identifier)
        else:
            raise ValueError('不支持所选对象类型')
        if current != expected:
            raise ValueError('名称已被其他页面修改，请重新打开重命名面板')
        occupied = {p.casefold() for p in peers}
        if kind == 'project':
            changes['project'] = value
        else:
            changes[identifier] = value
        _write_json(sidecar, names)
    suggestion = None
    if value.casefold() in occupied:
        for index in range(2, len(occupied) + 3):
            candidate = f'{value[:110]}（{index}）'
            if candidate.casefold() not in occupied:
                suggestion = candidate
                break
    return dict(project_id=project, kind=kind, id=identifier, name=value, suggested_name=suggestion)
