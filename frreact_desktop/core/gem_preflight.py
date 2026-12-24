"""Input provenance for CT previews, regeneration and the dispatch gate.

The immutable source template is evaluated at each requested T/P point. Its
thermodynamic values can differ from the current table. The signed precursor
ledger is also consumed after the solve, so check it before dispatch.
"""
from copy import deepcopy
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

def verified_supcrtbl_source(plan):
    """Resolve a registered canonical template of the SUPCRTBL generator only.

    The registry checks the supplied file digest, canonical JSON bytes, database
    identity and species schema.  It does not require membership in a fixed
    two-digest list, so a genuinely rebuilt canonical expansion is accepted.
    """
    from .gem_source_registry import read_supcrtbl_table
    ref = plan["inputs"]["source"]
    path = Path(ref["path"])
    try:
        path = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError(f"SUPCRTBL 标准表文件缺失 {path.name}") from exc
    if not path.is_relative_to(Path(__file__).resolve().parents[2]) or not path.is_file():
        raise ValueError("SUPCRTBL 标准表必须位于本工程内")
    read_supcrtbl_table(dict(ref, path=str(path)), plan_table=plan["table"])
    return path


def verify_ct_source(plan):
    """Validate a CT plan's thermodynamic source at its own registered scope.

    Legacy native plans keep their exact SUPCRTBL/project-contained checks.
    Generic CT plans resolve the actual canonical source through the registry,
    including any digest-bound sidecar capability registration, and require
    the saved model identity, branch, fingerprint, capability and window to
    match that source exactly.
    """
    from . import gem_source_registry as registry
    model = plan.get("model") or {}
    table = plan.get("table")
    ref = (plan.get("inputs") or {}).get("source")
    if not isinstance(table, dict) or not isinstance(ref, dict):
        raise ValueError("CT 原生体系缺少标准表或来源引用")
    from geochemistry.v250.gem_design import generic_model
    generic = generic_model(model)
    if not generic:
        path = verified_supcrtbl_source(plan)
        # Preserve legacy plans without source metadata, while still refusing
        # inconsistent saved metadata if such a field exists.
        if model.get("source_id") not in (None, "gems:supcrtbl"):
            raise ValueError("CT 建模仅支持已登记 CT 投影编译能力的数据源")
        if model.get("source_branch") is not None:
            raise ValueError("SUPCRTBL 来源分支不一致")
        if "source_fingerprint" in model:
            from .gem_source_registry import validate_supcrtbl_table
            table_file = validate_supcrtbl_table(path, plan_table=table)
            template_digest = sha256(Path(path).read_bytes()).hexdigest()
            if model.get("source_fingerprint") not in (None, table_file["sha256"], template_digest):
                raise ValueError("数据源指纹与标准态模板不一致")
            caps = model.get("source_capabilities")
            if not isinstance(caps, dict) or not (caps.get("capabilities") or caps.get("schema")):
                raise ValueError("数据源能力未登记")
        return str(path)
    resolved = registry.resolve_ct_source(ref, plan_table=table, require_supported=True)
    source_table = resolved["table"]
    for key in ("database", "version", "sha256"):
        if table.get(key) != source_table.get(key):
            raise ValueError(f"当前温压表与已登记数据源的 {key} 不一致")
    if model.get("source_id") != resolved["source_id"]:
        raise ValueError("原生体系来源标识与当前登记数据源不一致")
    if model.get("source_name") != resolved["source_name"]:
        raise ValueError("原生体系来源名称与当前登记数据源不一致")
    if "source_branch" not in model or model.get("source_branch") != resolved["branch"]:
        raise ValueError("原生体系来源分支与当前登记数据源不一致")
    if model.get("source_fingerprint") != resolved["fingerprint"] or             resolved["fingerprint"] != resolved["sha256"]:
        raise ValueError("原生体系来源指纹与当前模板或能力登记不符")
    if model.get("source_capabilities") != resolved["capabilities"]:
        raise ValueError("原生体系能力登记已变更或模型已过期，请重新生成原生输入")
    t_k, p_pa = table.get("T_K"), table.get("P_Pa")
    if (not registry.within_tp(resolved["capabilities"], t_k - 273.15, p_pa)
            if isinstance(t_k, (int, float)) and not isinstance(t_k, bool)
            and isinstance(p_pa, (int, float)) and not isinstance(p_pa, bool)
            else True):
        raise ValueError("标准表温压点超出该数据源已登记 CT 编译窗口")
    return resolved["path"]


def verified_ct_source(plan):
    """Return the verified plan source; generic plans keep full metadata.

    Legacy SUPCRTBL plans return the verified template path (historical
    contract).  Generic registered-source plans return the resolved source
    record so callers can bind the selected/UI identity without re-guessing.
    """
    path = verify_ct_source(plan)
    model = plan.get("model") or {}
    from geochemistry.v250.gem_design import generic_model
    if not generic_model(model):
        return path
    from . import gem_source_registry as registry
    ref = (plan.get("inputs") or {}).get("source") or {}
    return registry.resolve_ct_source(
        ref, plan_table=plan.get("table"), require_supported=True)


def _read(ref):
    path = Path(ref["path"])
    data = path.read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"文件摘要不符 {path.name}")
    obj = json.loads(data)
    if not isinstance(obj, dict):
        raise ValueError(f"记录格式无效 {path.name}")
    return obj


def _changes(left, right):
    return sorted(k for k in left.keys() | right.keys() if left.get(k, 0) != right.get(k, 0))


def _source(plan, bound_species=()):
    table = plan["table"]
    verify_ct_source(plan)
    source = _read(plan["inputs"]["source"])
    for k in ("database", "sha256", "version"):
        if not source.get(k) or source[k] != table.get(k):
            raise ValueError(f"原始标准表与当前库的 {k} 不符")
    # A filtered selection may omit zero-stock phases and the source can
    # offer additional candidates. The template holds short native labels.
    phases = set(plan["model"]["phases"])
    labels = set(bound_species)
    aqueous = {r["key"] for r in table["species"]
               if r["state"] == "Aqueous" and r["label"] in labels}
    required = phases | aqueous

    def index(rows):
        result = {}
        for row in rows:
            key = row["key"]
            if key in required:
                expected = "Solid" if key in phases else "Aqueous"
                if key in result or row["state"] != expected:
                    raise ValueError(f"物种键重复或相类错误 {key}")
                result[key] = row
        return result

    original, current = index(source["species"]), index(table["species"])
    missing = required - (original.keys() & current.keys())
    if missing:
        raise ValueError("原始标准表或当前温压表缺相或物种 " + "、".join(sorted(missing)))
    fields = ("label", "atoms", "charge", "mass_kg_mol", "model")
    for k in sorted(required):
        if any(original[k][f] != current[k][f] for f in fields):
            raise ValueError(f"原始标准表与当前温压表的物种身份不一致 {k}")


def _check_reference(plan, rock):
    initial = plan["initial"]
    if rock["sample"] != plan["model"]["sample"] or rock["sample"] != initial["sample"]:
        raise ValueError("原岩账的样品身份不匹配")
    for name, old, new in (
        ("隔离", rock["pools"]["isolated"]["original_mol"], initial["held_isolated_mol"]),
        ("可达遗漏", rock["omitted_mol"], initial["omitted_accessible_mol"]),
    ):
        if old != new:
            names = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
            raise ValueError(f"{name}库存不符 " + "、".join(names) + "，须单独审核转池")
    if rock["dry_kg"] != initial["dry_kg"]:
        raise ValueError("原岩干质量不符")
    if rock["old_active_m3"] != plan["reference_solid_m3"]:
        raise ValueError("原始固体参考体积不符")
    if rock.get("stock_transfer") != initial.get("stock_transfer"):
        raise ValueError("跨池转移凭据不符，不能视为外加物料")


def _ledger(plan, rock):
    from frreact_core.geochemistry.v250.gem_ledger import inventory
    _check_reference(plan, rock)
    changed = _changes(rock["mapped_mol"], plan["initial_mol"])
    if changed:
        raise ValueError("活性库存不符 " + "、".join(changed))
    # Use the exact same contract as the trajectory reducer, including zero
    # stock additions and the inherited pools on the original dry basis.
    inventory(plan, rock, plan["initial_mol"])


def input_issues(spec):
    plan = spec.get("gem_ct")
    if not plan or plan.get("schema") != "frreact.gem-ct/1":
        return []
    sample = (plan.get("model") or {}).get("sample", "CT")
    issues = []
    for key, label, action in (
        ("source", "热力学源", "在数据源与端元页重新生成可重建的原生包"),
        ("rock", "原岩账", "在材料页核对原岩、遗漏和隔离库存并派生新账"),
    ):
        try:
            if key == "source":
                template = (spec.get("gem_system") or {}).get("system") or {}
                _source(plan, template.get("species") or [])
            else:
                rock = _read(plan["inputs"]["rock"])
                _ledger(plan, rock)
                minerals = {m["name"]: m["inventory_mol"] for m in spec["minerals"]}
                if minerals != plan["initial_mol"]:
                    raise ValueError("材料库存已编辑，请重新生成")
        except (ValueError, KeyError, TypeError, OSError, AttributeError, ArithmeticError) as exc:
            issues.append(dict(kind="ct_" + key + "_mismatch", level="error",
                               scope="gem_ct.inputs." + key, items=[sample, key],
                               message=f"样品 {sample} {label}校验失败（gem_ct.inputs.{key}）：{exc}。请{action}"))
    from geochemistry.v250 import gem_design as gd
    if gd.generic_model(plan.get("model") or {}):
        try:
            gd.validate_generic_model(plan)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            issues.append(dict(kind="ct_model_mismatch", level="error",
                               scope="gem_ct.model", items=[sample, "model"],
                               message=f"样品 {sample} 原生流体与孔喉相绑定校验失败（gem_ct.model）：{exc}。"
                                       "请在模型编辑器重新生成原生输入"))
    return issues


def edited_rock(plan, rock):
    """Return an independent ledger for an explicit edit of accessible solids.

    Preserve CT reference volume, original precursor pools and all unmodelled
    matter. The mass difference is a declared recipe adjustment, never a
    transfer of isolated or omitted stock.
    """
    _check_reference(plan, rock)
    amounts = plan["initial_mol"]
    old = rock["mapped_mol"]
    changed = _changes(old, amounts)
    if not changed:
        return None
    if plan["initial"].get("stock_transfer"):
        raise ValueError("原岩转池需独立物料及体积凭据，不能当作外加库存")
    if not set(changed) <= amounts.keys():
        raise ValueError("不能移除有库存的相，请先显式修改库存")
    if not all(isfinite(v) and v >= 0 for v in amounts.values()):
        raise ValueError("原岩库存必须非负且有限")
    rows = {r["key"]: r for r in plan["table"]["species"] if r["state"]=="Solid"}
    delta = {k:amounts[k]-old.get(k,0.) for k in changed}
    mass = fsum(n*rows[k]["mass_kg_mol"] for k,n in delta.items())
    dry = rock["dry_kg"] + mass
    if not isfinite(dry) or dry <= 0:
        raise ValueError("修订后的原岩干质量无效")
    vm = fsum(n*rows[k]["V_m3_mol"] for k,n in amounts.items())
    elements = {e for k,n in amounts.items() if n for e in rows[k]["atoms"]}
    atoms = {e:fsum(n*rows[k]["atoms"].get(e,0.) for k,n in amounts.items())
             for e in sorted(elements)}
    solvent = rock["solvent_kg"]
    change = dict(kind="explicit_accessible_inventory_edit", parent=deepcopy(plan["inputs"]["rock"]),
                  delta_mol=delta, delta_dry_kg=mass, reference_solid_m3=rock["old_active_m3"],
                  temperature_K=plan["table"]["T_K"], pressure_Pa=plan["table"]["P_Pa"])
    return dict(rock, mapped_mol=dict(amounts), mapped_atoms_mol=atoms, dry_kg=dry,
                WR=solvent/dry, new_active_m3=vm, delta_active_pct=100*(vm/rock["old_active_m3"]-1),
                contact_mol_per_kgw={k:n/solvent for k,n in amounts.items()},
                inventory_edit=change)


def bind_edited_rock(plan, directory):
    """Called only by explicit desktop regeneration, never by validation."""
    from .geo_request import encode, store
    _source(plan)
    rock = _read(plan["inputs"]["rock"])
    new = edited_rock(plan, rock)
    if new is None:
        _ledger(plan, rock)
        return
    updated = dict(plan["initial"], dry_kg=new["dry_kg"])
    active = dict(plan, initial=updated)
    _ledger(active, new)
    data = encode(new)
    digest = sha256(data).hexdigest()
    path = Path(directory) / ("rock-" + digest + ".json")
    ref = dict(path=str(path), sha256=digest)
    if not path.exists():
        store(path, data)
    _ledger(active, _read(ref))
    plan["inputs"]["rock"] = ref
    plan["initial"] = updated
