"""Bind an archived CT experiment to the reviewed specimen and the native run contract.

This module runs in the native interpreter. All files used after a queue wait are
content-addressed. Neither the catalog nor the current editor is an A0 input.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import re

from frreact_desktop.core import authoring, geo_request as geo
from frreact_desktop.core.model_inputs import review_model_inputs

SCHEMA = "frreact.native-ct-request/1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def address(key):
    require(re.fullmatch("[0-9a-f]{64}", key), "无效的输入摘要")
    return geo.INTAKE / key / "request.json"


def freeze(path, blob, write):
    if write and not path.exists():
        geo.store(path, blob)
    require(path.read_bytes() == blob, "归档校验失败 · " + path.name)
    return {"path": str(path.relative_to(geo.RUNTIME_HOME) if path.is_relative_to(geo.RUNTIME_HOME) else path),
            "sha256": geo.digest(blob)}


def physical(ct):
    return {k: v for k, v in ct.items() if k not in ("field_set_id", "sample_id")}


def provenance(model):
    matches = []
    for path in geo.INTAKE.glob("*/request.json"):
        data = json.loads(path.read_bytes())
        if "schema" not in data and physical(data["spec"]["ct_source"]) == physical(model["ct_source"]):
            matches.append(path.parent.name)
    require(matches, "此 CT 和 ROI 还没有核对过的样品来源与观测资料")
    require(len(matches) == 1, "该 CT 对应多份观测记录，请先核对来源")
    return matches[0]


def materials(cfg, init, model, apertures):
    """Keep the reviewed precipitation sites. A wetted dense grain may supply
    its own finite stock but does not create an extra precipitation site."""
    from transport_runtime.mineral_checks import review_classes

    site = init["interface_class"]
    mapping = init["class_map"]
    limited = set(cfg["class_model"]["capacity_limited_precipitation"])
    require({m["label"] for m in model["materials"]} == set(mapping), "CT 材料分区与登记不符")
    for item in model["materials"]:
        code = item["label"]
        slot = mapping[code]
        row = cfg["classes"][slot]
        material = row["material"]
        if slot == site:
            kind, state = "fill", "reopened"
        elif slot in ("2", "3"):
            kind, state = "rock", "retained"
        elif material["initial_state"] == "existing_pore":
            kind, state = "pore", "observed_void"
        else:
            kind, state = "dense", "retained"
        require((item["material_kind"], item["initial_state"]) == (kind, state)
                and item["hydraulic_domain"] in ("可达", "不可达")
                and set(item["restricted_precipitation_phases"]) == (limited if slot == site else set())
                and item["throat_fraction"] == apertures.get(code, 0),
                f"CT {code} 区初态或沉淀位置与核对过的空间权限不符")
        accessible = item["hydraulic_domain"] == "可达"
        require(accessible or kind == "dense", f"CT {code} 区需要可达的反应水")
        fractions = item["solid_mineral_fractions"]
        if kind == "dense":
            require(not any(slot in v for v in cfg["class_model"]["precipitation"].values()),
                    "致密区沉淀位置需要另行核对")
            phases = [p for p in cfg["chemistry"]["mineral_order"] if fractions.get(p, 0) > 0]
            material.update(reactive_phases=phases if accessible else [], volume_phases=phases if accessible else [])
        material.update(name=item["name"], accessible=accessible,
                        permeability_exponent=item["permeability_exponent"])
        row.update(K_m2=item["permeability_m2"], solid_volume_fractions=fractions, role=item["name"])
        if state == "reopened":
            require(item["porosity"] == 1 and material["removed_fraction"] == 1,
                    "完全去充填后孔隙率须为 1")
        else:
            row["phi"] = item["porosity"]
    from frreact_desktop.core.material_rules import apply_rules
    apply_rules(cfg, mapping, model)
    audit = review_classes(cfg, site)
    require([m["name"] for m in model["minerals"]] == list(audit["phases"]), "矿相轴与当前队列不符")
    for mineral in model["minerals"]:
        phase = audit["phases"][mineral["name"]]
        require(mineral["finite"] is True and mineral["permission"] == "equilibrium"
                and (mineral.get("database_phase") or mineral["name"]) == phase["native"]
                and math.isclose(mineral["molar_volume_m3_mol"], phase["molar_volume_cm3_mol"] * 1e-6,
                                 rel_tol=1e-14), "矿相参数与原生数据库不符 · " + mineral["name"])
    return audit


