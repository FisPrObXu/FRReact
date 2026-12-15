#!/usr/bin/env python3
"""Configure a local FRReact installation, verify its components and start the workbench."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == 'release' and (HERE.parent/'frreact_core').is_dir() else HERE
FLOW = ROOT/'frreact_core'
DATABASE = 'cfb1dbe03bc2744e622ee9544be628d051beda4f0de8a218afeddd62ad781aee'
UPSTREAM = '4d165c23c8e1c7223d7d74b82fd1a812431da4ab28ffbd6d4481cd868f9c8623'
PRECISION = '0f602cc4eea6e89fa5505997ef73bc4683d11a3ad23b937560ec8fcc5550b326'
PY_MODULES = ('numpy','scipy','matplotlib','PIL','pandas','mpi4py','yaml','pyvista','vtkmodules')
SETTINGS = Path(os.environ.get('FRREACT_SETTINGS') or
    Path(os.environ.get('XDG_CONFIG_HOME') or Path.home()/'.config')/'frreact/environment.json').expanduser()
KEYS = {'python':'FRREACT_PYTHON','petsc':'FRREACT_PETSC_PYTHON','runtime':'FRREACT_V25_REGISTERED_RUNTIME',
        'database':'FRREACT_THERMODDEM_DB','projects':'CTPRO_PROJECTS_ROOT'}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf8') as f:
        tmp=Path(f.name)
        try:
            json.dump(value,f,indent=2,ensure_ascii=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp,path)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield


def profile():
    return json.loads(SETTINGS.read_text()) if SETTINGS.is_file() else {}


def choices(*groups):
    seen=set()
    for group in groups:
        for value in group:
            if not value:
                continue
            path=Path(value).expanduser().absolute()
            # Keep the venv executable path. Its symlink target may be the system interpreter.
            if path not in seen:
                seen.add(path)
                yield path


def supported_python(path, imports, runtime=None):
    if not path or not path.is_file() or not os.access(path,os.X_OK):
        return False
    env=os.environ | {'MPI4PY_RC_INITIALIZE':'false','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    if 'petsc4py.PETSc' in imports:
        libraries=sorted(path.parent.parent.glob('lib/python*/site-packages/petsc/lib'))
        env['LD_LIBRARY_PATH']=os.pathsep.join(filter(None,[env.get('LD_LIBRARY_PATH'),*map(str,libraries)]))
    if runtime:
        env['PYTHONPATH']=os.pathsep.join(filter(None,[str(runtime),env.get('PYTHONPATH')]))
    script='import sys; assert sys.version_info >= (3,11); import '+','.join(imports)
    if 'phreeqcrm' in imports:
        script+='; assert hasattr(phreeqcrm,"PhreeqcRM")'
    if 'petsc4py.PETSc' in imports:
        script+='; assert petsc4py.PETSc.Sys.getVersion()[0]==3'
    try:
        return subprocess.run([str(path),'-B','-c',script],env=env,capture_output=True,timeout=45).returncode==0
    except (OSError,subprocess.TimeoutExpired):
        return False


def missing_libraries(options):
    """Use one probe per interpreter and report the closest usable environment."""
    probe="""import importlib,json,sys
missing=[]
for name in sys.argv[1:]:
    try: importlib.import_module(name)
    except (ImportError,OSError): missing.append(name)
print(json.dumps(missing))
"""
    missing=list(PY_MODULES)
    for exe in options:
        if not exe.is_file() or not os.access(exe,os.X_OK):continue
        try:
            p=subprocess.run([str(exe),'-B','-c',probe,*PY_MODULES],capture_output=True,timeout=40,
                env=os.environ|{'MPI4PY_RC_INITIALIZE':'false','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
            if p.returncode==0 and len(value:=json.loads(p.stdout))<len(missing):
                missing=value
            if not missing:break
        except (ValueError,OSError,subprocess.TimeoutExpired):
            continue
    names={'PIL':'Pillow','yaml':'PyYAML','vtkmodules':'VTK'}
    return ', '.join(names.get(k,k) for k in missing) or '与所选 Python 匹配的原生 PhreeqcRM 扩展'


def python_options(saved, override, env):
    preferred = override or env
    if preferred:
        return list(choices([preferred]))
    local=[HERE/'.environment/bin/python',ROOT/'var/runtime/analysis/venv/bin/python',
           ROOT/'var/runtime/petsc/venv/bin/python']
    interpreters=[Path(prefix)/'bin/python' for prefix in (os.environ.get('VIRTUAL_ENV'),os.environ.get('CONDA_PREFIX')) if prefix]
    interpreters += [Path(x)/'python3' for x in os.get_exec_path()]
    return list(choices([saved],local,interpreters,[sys.executable, '/usr/bin/python3']))


def valid_runtime(path):
    manifest=path/'runtime_manifest.json'
    if not manifest.is_file():
        return False
    try:
        m=json.loads(manifest.read_text())
        names={'__init__.py','phreeqcrm.py','yamlphreeqcrm.py',m['extension']}
        return (m.get('schema')=='ctpro-rc3-phreeqcrm-runtime/1' and m.get('upstream_sha256')==UPSTREAM
                and m.get('patch_sha256')==PRECISION and m['extension'].startswith('_phreeqcrm.')
                and set(m['files'])==names and all(Path(n).name==n and digest(path/'phreeqcrm'/n)==m['files'][n] for n in names))
    except (ValueError,KeyError,TypeError,OSError):
        return False


def verify_installation():
    p=HERE/'MANIFEST.json'
    if not p.is_file():
        if HERE!=ROOT and (FLOW/'gui/v250_workbench.py').is_file():
            return
        raise ValueError('安装内容不完整。请重新解压当前安装包。')
    document=json.loads(p.read_bytes())
    members=document.get('files',{})
    if not members or document['version']!=(HERE/'VERSION').read_text().strip():
        raise ValueError('安装内容版本不一致。请重新解压当前安装包。')
    for name,expected in members.items():
        file=(HERE/name).resolve()
        if not file.is_relative_to(HERE) or not file.is_file() or digest(file)!=expected:
            raise ValueError('安装文件缺失或改变。请重新解压当前安装包。')


def register_database(source):
    assets=FLOW/'geochemistry/runtime_assets'
    registry=assets/'database_registry.json'
    with lock(assets/'.database.lock'):
        target=assets/'databases/thermoddem_v1_10'/DATABASE/source.name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.is_file() or digest(target)!=DATABASE:
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
                temp=Path(f.name)
            try:
                shutil.copyfile(source,temp)
                if digest(temp)!=DATABASE:
                    raise ValueError('数据库复制失败，请重新选择原文件。')
                os.replace(temp,target)
            finally:
                temp.unlink(missing_ok=True)
        doc=json.loads(registry.read_bytes()) if registry.exists() else {'schema':'ctpro-runtime-database-registry/1.0','databases':[]}
        rows=doc['databases']
        if not any(r['database_id']=='thermoddem_v1_10' and r.get('sha256')==DATABASE and r.get('filename')==target.name for r in rows):
            doc['databases']=[r for r in rows if r['database_id']!='thermoddem_v1_10']+[{
                'database_id':'thermoddem_v1_10','display_name':'Thermoddem V1.10','short_label':'Thermoddem V1.10',
                'filename':target.name,'purpose':'Production geochemical database','purpose_zh':'生产热力学数据库',
                'sha256':DATABASE,'source_sha256':DATABASE}]
            doc['version']=(HERE/'VERSION').read_text().strip()
            save_json(registry,doc)
    return target


def choose_file():
    if os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'):
        try:
            import tkinter as tk
            from tkinter import filedialog
            window=tk.Tk()
            window.withdraw()
            try:
                return filedialog.askopenfilename(title='选择 Thermoddem V1.10 数据库',filetypes=[('PHREEQC database','*.dat'),('All files','*')])
            finally:
                window.destroy()
        except (ImportError,RuntimeError):
            pass
        except Exception as error:
            if error.__class__.__name__!='TclError':
                raise
    return input('Thermoddem V1.10 数据库文件的位置：').strip().strip('"') if sys.stdin.isatty() else ''


def env_value(name):
    return os.environ.get(name) or os.environ.get(name.replace('FRREACT_','FRLBM_',1))


def configure(args):
    verify_installation()
    old=profile()
    py=python_options(old.get('python'),args.python,env_value(KEYS['python']))
    petsc=python_options(old.get('petsc'),args.petsc_python,env_value(KEYS['petsc']))
    explicit=args.runtime or env_value(KEYS['runtime'])
    runtime_candidates=[explicit] if explicit else [old.get('runtime'),HERE/'.environment/runtime',ROOT/'var/runtime/native-build/v192rc3/phreeqcrm_runtime']
    for p in py:
        runtime_candidates.extend([p.parent.parent/'share/frreact/runtime'] if not explicit else [])
    runtime=next((p for p in choices(runtime_candidates) if valid_runtime(p)),None)
    python=next((p for p in py if supported_python(p,PY_MODULES+(('phreeqcrm',) if runtime else ()),runtime)),None)
    # Import the native extensions, with MPI startup disabled during discovery.
    petsc_python=next((p for p in petsc if supported_python(p,('mpi4py.MPI','petsc4py.PETSc'))),None)
    missing=[]
    if not python:missing.append('Python 3.11+ 环境需准备 '+missing_libraries(py))
    if not runtime:missing.append('支持原生检查点的 PhreeqcRM 0.0.20')
    if not petsc_python:missing.append('PETSc 3.x、petsc4py 和 mpi4py')
    if not (shutil.which('mpiexec') or shutil.which('mpirun')):missing.append('MPI 启动器（Open MPI 或 MPICH）')
    if missing:
        raise ValueError('缺少或不兼容的组件：'+ '、'.join(missing)+'。运行 ./install.sh --prepare 准备依赖。')
    supplied=args.database or env_value(KEYS['database'])
    candidates=[supplied] if supplied else [old.get('database'),*(FLOW/'geochemistry/runtime_assets/databases/thermoddem_v1_10').glob('*/*.dat'),
                                        *HERE.glob('*Thermoddem*.dat')]
    database=next((p for p in choices(candidates) if p.is_file() and digest(p)==DATABASE),None)
    if database is None:
        if supplied:
            raise ValueError('数据库版本不兼容或文件无法打开，请选择支持的 Thermoddem V1.10（15 Dec 2020）文件。')
        filename=choose_file()
        if not filename:
            raise ValueError('请选择 Thermoddem V1.10 数据库。也可运行 ./install.sh --database "数据库文件路径"。')
        database=Path(filename).expanduser().resolve()
        if not database.is_file() or digest(database)!=DATABASE:
            raise ValueError('数据库版本不兼容，请选择支持的 Thermoddem V1.10（15 Dec 2020）文件。')
    register_database(database)
    projects=Path(args.projects or os.environ.get('CTPRO_PROJECTS_ROOT') or old.get('projects') or ROOT/'research/projects').expanduser().resolve()
    projects.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile(dir=projects):
        pass
    settings=dict(python=str(python),petsc=str(petsc_python),runtime=str(runtime),database=str(database),projects=str(projects))
    with lock(SETTINGS.with_suffix('.lock')):
        save_json(SETTINGS,settings)
    return settings


def launch(settings,args):
    environment={**os.environ,**{key:settings[k] for k,key in KEYS.items()},'FRREACT_ENV_LOADED':'1'}
    backup=Path(settings['projects']).parent/'project_backups'
    environment['FRREACT_READ_ROOTS']=os.pathsep.join(filter(None,(str(ROOT),str(backup),environment.get('FRREACT_READ_ROOTS'))))
    entry=str(ROOT/'bin/frreact')
    os.execve(entry,[entry,*args],environment)


def main():
    parser=argparse.ArgumentParser(description='首次配置及启动 FRReact')
    for arg in ('database','projects','python','petsc-python','runtime','port'):
        parser.add_argument('--'+arg)
    parser.add_argument('--check',action='store_true',help='检查并保存可用环境后退出')
    parser.add_argument('--prepare',action='store_true',help='准备本地可安装的依赖')
    parser.add_argument('--saved-launch',action='store_true',help=argparse.SUPPRESS)
    args,remaining=parser.parse_known_args()
    if args.saved_launch:
        settings=profile()
        settings.update({k:v for k,n in KEYS.items() if (v:=env_value(n))})
        launch(settings,(['--port',args.port] if args.port else [])+remaining)
    if remaining:
        parser.error('无法识别的选项：'+' '.join(remaining))
    if sys.version_info<(3,11):
        parser.exit(2,'请使用 Linux/WSL 的 Python 3.11 或更高版本（在 3.12 验证）。\n')
    if args.prepare:
        from prepare_environment import prepare
        prepare(HERE,ROOT)
    settings=configure(args)
    if args.check:
        print('环境可用，设置已保存。可再次运行 ./install.sh 打开工作台。')
    else:
        port=args.port or os.environ.get('FRREACT_PORT','8968')
        print(f'请在浏览器打开 http://127.0.0.1:{port}/',flush=True)
        launch(settings,['--port',port])


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,subprocess.CalledProcessError) as error:
        sys.exit(str(error))
