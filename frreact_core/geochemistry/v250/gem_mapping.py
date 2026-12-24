"""Resolve named mineral mappings against the bound DCH. No chemical solver calls."""
from .gem_amounts import phase_species
from .gem_system import fingerprint, require

ROLES = {
    "equilibrium": "有限库存，可溶可沉淀",
    "dissolve_only": "仅溶解现有库存",
    "precipitate_only": "仅沉淀",
    "isolated": "隔离库存",
    "diagnostic": "仅诊断",
}


def solid_targets(binding):
    return {(row["phase"], row["species"]): row for row in phase_species(binding)
            if row["phase_class"] == "s"}


def mineral_names(spec):
    names = [mineral["name"] for mineral in spec.get("minerals", [])]
    require(all(isinstance(name, str) and name.strip() == name and name for name in names)
            and len(names) == len(set(names)), "模型矿物名称重复或为空")
    return names


def resolve(binding, names, assignment):
    """Rebuild indices and formulae from DCH. Never trust a caller's species index."""
    require(isinstance(names, list) and all(isinstance(k,str) and k and k.strip()==k for k in names)
            and len(set(names)) == len(names), "模型矿物清单无效")
    if assignment is None:
        assignment = dict(system_sha256=binding["sha256"], entries={})
    require(isinstance(assignment, dict) and set(assignment) == {"system_sha256", "entries"}
            and assignment["system_sha256"] == binding["sha256"], "矿物映射与当前体系不一致")
    entries = assignment["entries"]
    require(isinstance(entries,dict) and set(entries) <= set(names),
            "矿物清单已变动，请重新核对映射")
    targets = solid_targets(binding)
    mapped, used = [], set()
    for name in names:
        if name not in entries:
            continue
        choice = entries[name]
        require(isinstance(choice,dict) and set(choice) == {"phase","species","role","basis"}
                and all(isinstance(v,str) and v.strip() for v in choice.values())
                and choice["role"] in ROLES, f"{name} 映射需要固相、端元、反应权限与依据")
        pair = choice["phase"], choice["species"]
        require(pair in targets, f"{name} 的目标不是当前体系中的固相端元")
        require(pair not in used, f"{name} 与另一矿物重复占用同一端元")
        used.add(pair)
        dc = targets[pair]
        mapped.append(dict(mineral=name, **choice, dc_index=dc["index"],
                           phase_index=dc["phase_index"], coefficients=dc["coefficients"],
                           kg_per_mol=dc["kg_per_mol"]))
    data = dict(schema="frreact.gem-phase-map/1", system_sha256=binding["sha256"],
                names=names, mapped=mapped, unresolved=[k for k in names if k not in entries])
    return dict(data, sha256=fingerprint(data))


def validate(binding, record):
    """Compare the entire regenerated mapping, including unmapped names and units."""
    require(isinstance(record,dict) and isinstance(record.get("mapped"),list), "缺少矿物映射表")
    entries = {r["mineral"]: {k:r[k] for k in ("phase","species","role","basis")}
               for r in record["mapped"]}
    expected = resolve(binding, record["names"],
                       dict(system_sha256=record["system_sha256"],entries=entries))
    require(fingerprint(expected) == fingerprint(record), "端元次序、权限、化学计量或映射摘要不符")
    return expected
