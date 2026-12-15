"""Spatial reaction permissions shared by CT authoring and native compilation."""
from copy import deepcopy
from math import isfinite


def from_native(config, key):
    """Preserve the actual masks, priority and weight, including empty masks."""
    row = config["classes"][key]["material"]
    sites = config["class_model"]["precipitation"]
    return {p: dict(dissolve=p in row["reactive_phases"], volume=p in row["volume_phases"],
                    site=deepcopy(sites.get(p, {}).get(key)))
            for p in config["chemistry"]["mineral_order"]}


def check_rules(row, minerals):
    label = row["label"]
    access = row.get("hydraulic_domain")  # historical key for chemical accessibility
    if access not in ("可达", "不可达") or type(row.get("flow_enabled", True)) is not bool:
        raise ValueError(f"区 {label} 请核对导流和化学接触")
    if "phase_rules" not in row:
        return  # previous revisions retain the original native rules
    rules = row["phase_rules"]
    if not isinstance(rules, dict) or set(rules) != set(minerals):
        raise ValueError(f"区 {label} 矿相清单已变化，请核对分区反应权限")
    for phase, rule in rules.items():
        error = f"区 {label} · {phase} 请核对反应权限、优先级和权重"
        if (not isinstance(rule, dict) or set(rule) != {"dissolve", "volume", "site"}
                or any(type(rule[k]) is not bool for k in ("dissolve", "volume"))):
            raise ValueError(error)
        site = rule["site"]
        if site is not None and (not isinstance(site, dict) or set(site) != {"priority", "weight"}
                or type(site["priority"]) is not int or not 0 <= site["priority"] < 2**31
                or type(site["weight"]) not in (float, int) or not isfinite(site["weight"])
                or site["weight"] <= 0):
            raise ValueError(error)
        if phase in row.get("restricted_precipitation_phases", ()) and (
                not site or not rule["volume"] or access != "可达"):
            raise ValueError(f"区 {label} · {phase} 限域沉淀需要化学接触、沉淀位置和孔容反馈")


def apply_rules(config, mapping, model):
    """Translate *original CT* labels to native slots. Never infer access from K."""
    minerals = {m["name"]: m for m in model["minerals"]}
    sites = config["class_model"]["precipitation"]
    limited = {p: r["label"] for r in model["materials"] for p in r["restricted_precipitation_phases"]}
    for row in model["materials"]:
        check_rules(row, minerals)
        label = row["label"]
        slot = mapping[label]
        entry = config["classes"][slot]
        mat = entry["material"]
        entry["K_m2"] = row["permeability_m2"] if row.get("flow_enabled", True) else 0.
        if "phase_rules" not in row:
            continue
        mat["accessible"] = row["hydraulic_domain"] == "可达"
        mat["reactive_phases"], mat["volume_phases"] = [], []
        for phase, mineral in minerals.items():
            rule = row["phase_rules"][phase]
            mode = mineral["permission"]
            site = rule["site"] if (limited.get(phase, label) == label
                    and mode in ("equilibrium", "precipitate_only") and mat["accessible"]) else None
            dissolve = rule["dissolve"] and mode in ("equilibrium", "dissolve_only") and mat["accessible"]
            if site and not dissolve and row["solid_mineral_fractions"].get(phase, 0):
                # The current native owner has one reactive stock per phase and class.
                raise ValueError(f"区 {label} · {phase} 已有库存，当前原生算子不支持在同区只沉淀而保护旧库存")
            sites.setdefault(phase, {}).pop(slot, None)
            if site:
                sites[phase][slot] = deepcopy(site)
            if dissolve or site:
                mat["reactive_phases"].append(phase)
            if rule["volume"] and mat["accessible"]:
                mat["volume_phases"].append(phase)
