"""Create a signed, immutable intake request. Never update an imported revision."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from ..paths import RUNTIME_HOME, VAR_DIR
from .geological_model import preparation

FIELDS = {"hole":"钻孔", "interval":"孔段", "depth":"深度及单位", "lithology":"岩性",
          "observation_stage":"观测节点", "validation_use":"样品与化验的对应关系"}
SOURCES = {"mineralogy":"矿物原表", "whole_rock":"全岩原表"}
STUDY = RUNTIME_HOME/"var/optional/registered"
INTAKE = STUDY/"specimens/intake"
RUNNER = RUNTIME_HOME/"frreact_desktop/tools/submit_geohistory.py"
PYTHON = RUNTIME_HOME/"var/runtime/analysis/venv/bin/python"


def digest(blob):
    return sha256(blob).hexdigest()


def encode(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def store(path,blob):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    temp = Path(stream.name)
    try:
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def draft_path(spec):
    return VAR_DIR/"geohistory"/(digest(encode(spec))+".json")


def reviewed(spec):
    base = preparation(spec)
    sample = base['sample']
    if not sample or sample in ('.','..') or Path(sample).name!=sample:
        raise ValueError('无效的样品编号')
    checked = STUDY/'specimens'/sample/'desktop-spec.json'
    if not checked.is_file() or json.loads(checked.read_bytes())!=spec:
        raise ValueError('所选模型与已核对的地史版本不一致')
    if base.get('synthetic') or base.get('a0',{}).get('path'):
        raise ValueError('仅接受待建初态的真实样品')
    return base


def assemble(spec, values, *, freeze=False):
    base = reviewed(spec)
    record = deepcopy(base)
    for key,title in FIELDS.items():
        value = values.get(key,"").strip()
        if value.lower() in ("","unknown","tbd","待定","待核","待补"):
            raise ValueError("请补充"+title)
        record[key] = value
    if record["observation_stage"] not in ("G","W","N"):
        raise ValueError("请选择 G、W 或 N 观测节点")
    rows = values.get("rows",[])
    for row in rows:
        if row.get("source") not in SOURCES:
            raise ValueError("核对化验来源")
    record.setdefault('observation_rows',[]).extend(rows)
    for key,title in SOURCES.items():
        p = Path(values.get(key,'')).expanduser()
        if not p.is_file():
            raise ValueError("请选择"+title)
        p = p.resolve()
        blob = p.read_bytes()
        if not blob:
            raise ValueError(title+"为空")
        identity = digest(blob)
        if freeze:
            dst = INTAKE/'evidence'/identity/p.name
            if not dst.exists():
                store(dst,blob)
            if digest(dst.read_bytes())!=identity:
                raise ValueError(title+"留存副本校验失败")
            p = dst.relative_to(RUNTIME_HOME)
        record['sources'][key] = dict(path=str(p),sha256=identity)
    return record


def request(spec,values):
    record = assemble(spec,values,freeze=True)
    blob = encode(dict(spec=spec,record=record))
    folder = INTAKE/digest(blob)
    path = folder/'request.json'
    if not path.exists():
        store(path,blob)
    if path.read_bytes()!=blob:
        raise ValueError('提交凭据校验失败')
    return path


def command(action,path):
    if not PYTHON.is_file() or not RUNNER.is_file():
        raise ValueError("未找到本机地史运行环境")
    return [str(PYTHON),'-B',str(RUNNER),action,str(path)]


def unit(spec):
    return 'frreact-gwn-'+digest(encode(spec))[:20]


def submit(spec,path):
    """The reviewed form and a CT experiment share one specimen reservation."""
    import fcntl
    pointer = draft_path(spec).with_suffix('.submitted')
    pointer.parent.mkdir(parents=True, exist_ok=True)
    with pointer.with_suffix('.lock').open("a+b") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        previous = last_status(spec)
        if previous.get("state") == "已撤销" and pointer.read_text().strip() == path.parent.name:
            raise ValueError("该请求已撤销，请使用新的模型修订")
        if previous and previous["state"] not in ("提交失败", "已撤销"):
            if pointer.read_text().strip() == path.parent.name:
                return
            raise ValueError("该样品已有提交 · " + previous["state"])
        if path != INTAKE / digest(path.read_bytes()) / 'request.json':
            raise ValueError("提交文件校验失败")
        status = path.parent / "status.json"
        if status.is_file():
            with NamedTemporaryFile(dir=path.parent, prefix="previous-status-", suffix=".json",
                                    delete=False) as backup:
                backup.write(status.read_bytes())
        store(status, encode({"state": "等待准备服务", "starting": True}))
        try:
            _launch(spec,path)
        except subprocess.TimeoutExpired:
            # An uncertain handoff must not enable a second, competing request.
            store(pointer,path.parent.name.encode())
            raise
        except (OSError, ValueError) as exc:
            store(status, encode({"state":"提交失败", "error":str(exc)}))
            raise
        store(pointer,path.parent.name.encode())


def _launch(spec,path):
    cmd = ['systemd-run','--user','--collect','--service-type=exec','--unit='+unit(spec),
           '--working-directory='+str(RUNTIME_HOME),*command('submit',path)]
    job = subprocess.run(cmd,capture_output=True,text=True,timeout=20)
    if job.returncode:
        raise ValueError(job.stderr.strip() or '未能创建地史任务')


def read_status(folder):
    """An interrupted preparation does not hold the OS lock after reboot."""
    import fcntl
    import time
    file = folder / "status.json"
    state = json.loads(file.read_bytes())
    if state.get("starting") and time.time() - file.stat().st_mtime < 120:
        return state
    if not (state.get("starting") or state.get("guarded")):
        return state
    if state["state"] in ("提交失败", "已提交正式队列"):
        return state
    guard = folder / "service.lock"
    if guard.is_file():
        with guard.open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return state
            state = json.loads(file.read_bytes())
            if state["state"] in ("提交失败", "已提交正式队列"):
                return state
    return dict(state="提交失败", error="准备服务已退出，可用原输入重新提交")


def last_status(spec):
    pointer=draft_path(spec).with_suffix('.submitted')
    if not pointer.is_file():
        return {}
    key=pointer.read_text().strip()
    if len(key)!=64 or any(v not in '0123456789abcdef' for v in key):
        raise ValueError("准备请求标识不完整")
    folder=INTAKE/key
    if not (folder/'status.json').exists():
        return {"state":"等待准备服务"}
    status = read_status(folder)
    data = json.loads((folder/'request.json').read_bytes())
    if data.get("request"):
        status["experiment"] = data["request"]["title"]
    return status
