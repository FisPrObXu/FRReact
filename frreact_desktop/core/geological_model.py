"""Join a selected revision to its own source records, without writing a revision."""
import json
from hashlib import sha256
from pathlib import Path

from ..paths import RUNTIME_HOME
from .accepted_fields import verified_package


def checked_record(ref):
    path = RUNTIME_HOME / Path(ref["path"])
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError(f"文件校验不符 {path.name}")
    return json.loads(raw)


def is_preparation(spec):
    return bool(spec.get("pre_equilibrium") and spec.get("comparison_input") and spec.get("stages"))


def registration_view(spec,run):
    """Join a desktop-origin history to its verified companion registration."""
    if 'a0' in spec:
        return spec
    params=json.loads(run['params_json'])
    source=checked_record(params['input'])
    parent=Path(params['physical_plan']['package']).parent
    record=json.loads((parent/'sample.json').read_bytes())
    origin=record['desktop_origin']
    if not (origin['run_id']==run['id'] and origin['project_id']==run['project_id']
            and origin['identity']==source['identity']==run['identity_hash']
            and origin['model_revision_id']==source['model_revision_id']==run['model_revision_id']
            and origin['input_sha256']==params['input']['sha256'] and source['model']==spec
            and record['phases']==[m['name'] for m in spec['minerals']]
            and Path(record['a0']['path']).resolve()==(parent/'a0.json').resolve()
            and all(spec['solutions'][r['id']]['source']==r and
                    r['raw_sha256']==params['physical_plan']['fluid_identity'][k]['raw_sha256']
                    for k,r in record['fluids'].items())):
        raise ValueError('桌面修订、配方与地史登记不符')
    return record


def preparation(spec):
    record = checked_record(spec["comparison_input"])
    feeds = record["fluids"]
    stages = spec["stages"]
    if (len(stages) != 3 or any(
            row["fluid"] != feeds[key]["id"]
            or row["prepared_solution_sha256"] != feeds[key]["raw_sha256"]
            or row["temperature_C"] != feeds[key]["temperature_C"]
            or spec["pressure_Pa"] != feeds[key]["pressure_Pa"]
            or row["duration_s"] <= 0 for key, row in zip("GWN", stages))):
        raise ValueError("流体阶段与配方登记不一致")
    return record


def registered_model(spec, run):
    params = json.loads(run["params_json"])
    plan, live = params["physical_plan"], params["live"]
    a0 = checked_record(spec["a0"])
    if not (a0["checkpoint"] == live["a0"] == plan["parent"]["checkpoint"]
            and a0["sample"] == spec["sample"] == live["sample"]
            and a0["package_sha256"] == plan["package_sha256"]
            and a0["database_sha256"] == live["database_sha256"] == run["database_sha256"]
            and a0["label_mapping"] == live["label_mapping"]):
        raise ValueError("样品、初态或数据库与计算登记不一致")
    package = verified_package(plan)
    model = json.loads((package["path"] / "model.json").read_bytes())
    if not (package["database_sha256"] == run["database_sha256"]
            and package["database_id"] == run["database_id"]
            and model["grid"]["mineral_order"] == spec["phases"]
            and set(a0["minerals"]) == set(spec["phases"])):
        raise ValueError("模型包的矿相或数据库与登记不一致")
    return params, a0, model
