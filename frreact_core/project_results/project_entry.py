"""Project folder entry points for the candidate workbench."""
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256

from .store import NAME_RE, StoreError, _path_lock, _read_json, _write_json, utc_now
from .workflow import WorkflowRegistry
from . import display_names, resource_trash

SCHEMA = 'ctpro-simulation-project/1.0'
SCENARIO = Path('settings/geochemistry/v200/scenario.json')


def inspect(store, project_id):
    folder = store.project_dir(project_id)
    if folder != store.root / project_id:
        raise StoreError('项目文件夹使用了别名或符号链接，请选择原始项目')
    receipt = (folder / 'input/import_receipt.json').resolve()
    if not receipt.is_relative_to(folder):
        raise StoreError('项目输入清单路径越界')
    header = folder / 'project.json'
    if header.is_symlink():
        raise StoreError('项目入口不得为符号链接')
    if header.is_file():
        data = _read_json(header)
        if not isinstance(data, dict) or data.get('schema_version') != SCHEMA:
            raise StoreError('所选文件夹的 project.json 格式无法识别')
        if data.get('project_id', project_id) != project_id:
            raise StoreError('项目 ID 与所选文件夹不一致，请核查目录来源')
    else:
        if not receipt.is_file():
            raise StoreError('所选文件夹缺少项目入口 project.json')
        try:
            registered = WorkflowRegistry(store,project_id)
            if registered.receipt.get('project_id',project_id)!=project_id:
                raise ValueError('导入回执与原位置的项目 ID 不一致')
        except (ValueError,KeyError,TypeError,OSError) as error:
            raise StoreError('缺少项目入口，旧版导入回执也无法核验') from error
        data = {'name':project_id}
    head = (folder / SCENARIO).resolve()
    if not head.is_relative_to(folder):
        raise StoreError('项目保存路径越界')
    saved = _read_json(head, {})
    return dict(project_id=project_id, name=display_names.catalogue(store, project_id).get('project') or data.get('name') or project_id,
                project_path=str(folder), has_input=receipt.is_file(),
                saved_at=saved.get('saved_at'),
                input_status='IMPORTED' if receipt.is_file() else
                ('EMPTY' if data.get('import_status') == 'EMPTY' else 'MISSING_RECEIPT'))


def folders(store):
    rows = []
    if store.root.is_dir():
        for folder in sorted(store.root.iterdir()):
            if not NAME_RE.fullmatch(folder.name) or not folder.is_dir():
                continue
            if store.software_version == '2.0-candidate' and resource_trash.hidden(store.root, folder.name):
                continue
            try:
                rows.append(inspect(store, folder.name))
            except (StoreError, ValueError, OSError) as error:
                rows.append(dict(project_id=folder.name, name=folder.name, project_path=str(folder),
                                 unavailable_reason=str(error)))
    return dict(projects_root=str(store.root), folders=rows)


def create(store, name):
    if not isinstance(name, str):
        raise ValueError('请输入项目名称')
    name = name.strip()
    if (not 1 <= len(name) <= 120 or name in ('.', '..')
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)):
        raise ValueError('项目名称需要 1 至 120 个字符，请去掉路径符号')
    project_id = name if NAME_RE.fullmatch(name) else "project-" + sha256(name.encode()).hexdigest()[:24]
    store.root.mkdir(parents=True, exist_ok=True)
    folder = store.root / project_id
    with _path_lock(store.root / '.v200-import'):
        if folder.exists() or folder.is_symlink() or resource_trash.hidden(store.root, project_id) or any(
                row['name'].casefold() == name.casefold() for row in folders(store)['folders']):
            raise ValueError('同名项目已存在，请打开已有项目或换一个名称')
        with TemporaryDirectory(prefix='.new-project-', dir=store.root) as scratch:
            stage = Path(scratch) / project_id
            (stage / 'results').mkdir(parents=True)
            (stage / 'settings').mkdir()
            _write_json(stage / 'project.json', dict(
                schema_version=SCHEMA, project_id=project_id, name=name, path=str(folder),
                parent=str(store.root), created_at=utc_now(), import_status='EMPTY',
                assignment_status='EMPTY', software_version=store.software_version))
            stage.rename(folder)
    return inspect(store, project_id)
