"""Snapshot and restore only the desktop paths listed below."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile

ROOT=Path(__file__).resolve().parents[2]
BACKUPS=ROOT/'var/backups'
PATHS=['frreact_desktop/'+name for name in (
    'README.md','__init__.py','__main__.py','core','io','launcher','paths.py','requirements-desktop.txt','tools','ui'
)]+['docs','tests/desktop','README.md','bin/frreact']
if (ROOT/'verification/METHODS.json').is_file():
    PATHS.append('verification')


def selected(name):
    return any(name==prefix or name.startswith(prefix+'/') for prefix in PATHS)


def local(path):
    if path.resolve()!=path:
        raise ValueError('路径含符号链接 '+str(path))
    return path


def backup(label='frreact-desktop'):
    path=BACKUPS/(label+'-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.tar.gz')
    def include(entry):
        if '__pycache__' in Path(entry.name).parts or entry.name.endswith('.pyc'):
            return None
        if not (entry.isfile() or entry.isdir()):
            raise ValueError('备份中含非常规文件 '+entry.name)
        return entry
    with TemporaryDirectory(dir=BACKUPS) as work:
        temp=Path(work)/path.name
        with tarfile.open(temp,'w:gz',dereference=False) as bundle:
            for name in PATHS:
                bundle.add(local(ROOT/name),arcname=name,filter=include)
        temp.rename(path)
    return path


def restore(archive):
    with TemporaryDirectory(dir=ROOT) as temp:
        incoming=Path(temp)/'unpacked'
        previous=Path(temp)/'old'
        with tarfile.open(archive,'r:gz') as bundle:
            names=set()
            for entry in bundle:
                name=entry.name
                if (not selected(name) or name in names or '..' in Path(name).parts
                        or str(Path(name))!=name or not (entry.isfile() or entry.isdir())):
                    raise ValueError('非桌面备份或包含意外文件 '+name)
                names.add(name)
            if not set(PATHS)<=names:
                raise ValueError('桌面备份缺少必需目录或文件')
            bundle.extractall(incoming,filter='data')
        for name in PATHS:
            old=local(ROOT/name)
            new=local(incoming/name)
            if not old.exists() or old.is_dir()!=new.is_dir():
                raise ValueError('当前安装与备份的目录结构不同 '+name)
        # Prepare and validate before replacing any live path. Preserve a durable
        # pre-restore snapshot even if the final swap fails.
        safety=backup('pre-rollback')
        print('当前桌面已备份到',safety,flush=True)
        moved=[]
        try:
            for name in PATHS:
                (previous/name).parent.mkdir(exist_ok=True,parents=True)
                (ROOT/name).rename(previous/name)
                moved.append(name)
                (incoming/name).rename(ROOT/name)
        except BaseException:
            for name in reversed(moved):
                if (ROOT/name).exists():
                    (ROOT/name).rename(incoming/name)
                (previous/name).rename(ROOT/name)
            raise
    print('已恢复桌面和文档',archive)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('backup','list','rollback'))
    parser.add_argument('archive',nargs='?',type=Path)
    parser.add_argument('--yes',action='store_true')
    args=parser.parse_args()
    local(BACKUPS).mkdir(parents=True,exist_ok=True)
    if args.command=='backup':
        print(backup())
    elif args.command=='list':
        print('\n'.join(str(p) for p in sorted(BACKUPS.glob('*.tar.gz'),reverse=True)) or '无备份')
    elif not args.archive or not args.yes:
        parser.error('恢复前请指定本工具创建的备份路径和 --yes')
    else:
        restore(args.archive)
