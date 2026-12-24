"""Persistable closed-cell MINES recipes and self-contained evidence bundles.

This is a deliberately narrow connection for the verified single-cell compiler
in :mod:`gem_mines_native`.  It does not grant the MINES source a generic CT
projection/grid capability and never writes formal revisions, requests, A0 or
production results.
"""
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import uuid

from . import gem_mines_native as native
from .gem_mines import inspect_mines
from . import modeling_workspace

SCHEMA = "frreact.mines-cell-workflow/1"
GEMBASE_WORKFLOW_SCHEMA = "frreact.gembase-cell-workflow/1"
GEMBASE_BCC_SCHEMA = "frreact.gembase-cell-bcc/1"
BUNDLE_SCHEMA = "frreact.mines-cell-bundle/1"
MAX_RECIPE_BYTES = 1_000_000
SUMS_RE = re.compile(r"^([0-9a-f]{64})  ([A-Za-z0-9._/-]+)$")


class _DuplicateKey(ValueError):
    pass


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(f"配方 JSON 含重复字段 {key}")
        out[key] = value
    return out


def _file_digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_regular(path, *, limit=MAX_RECIPE_BYTES):
    path = Path(path)
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"文件不存在 {path}") from exc
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"拒绝链接或非普通文件 {path}")
    if info.st_size > limit:
        raise ValueError(f"文件超出范围 {path.name}")
    return path.read_bytes()


def recipe_digest(recipe):
    """Canonical digest independent of indentation/order in the input file."""
    text = json.dumps(recipe, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    return sha256(text.encode("utf-8")).hexdigest()


def _inspect_recipe_source(recipe, source_dir):
    if native._is_gembase(recipe):
        from . import gem_gembase as gembase
        return gembase.inspect_source(
            source_dir, recipe.get("source_id"), recipe.get("branch"))
    branch = recipe.get("branch")
    if branch not in ("withoutss", "withss"):
        raise ValueError("请选择配方相分支 withoutss 或 withss")
    return inspect_mines(source_dir, branch)


def check_recipe(recipe, source_dir, *, runtime=None):
    """Validate a recipe against the read-only source and (optionally) runtime."""
    if not isinstance(recipe, dict):
        raise ValueError("配方须为对象")
    if recipe.get("schema") not in (native.SCHEMA, native.GEMBASE_SCHEMA):
        raise ValueError("配方 schema 不符")
    source = _inspect_recipe_source(recipe, source_dir)
    runtime_info = native.runtime_manifest(runtime or native.RUNTIME)
    native.validate_recipe(recipe, source)
    return source, runtime_info


def write_recipe(path, recipe, source_dir, *, overwrite=False, runtime=None):
    """Validate then atomically save a canonical recipe without implicit overwrite."""
    source, runtime_info = check_recipe(recipe, source_dir, runtime=runtime)
    target = Path(path).expanduser()
    modeling_workspace._assert_not_protected(target)
    target = target.resolve()
    if not overwrite and (target.exists() or target.is_symlink()):
        raise ValueError(f"配方文件已存在，拒绝覆盖 {target.name}")
    if target.exists() and (target.is_symlink() or not target.is_file()):
        raise ValueError(f"拒绝链接或非普通文件 {target.name}")
    data = (json.dumps(recipe, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")
    if len(data) > MAX_RECIPE_BYTES:
        raise ValueError("配方文件过大")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if not overwrite:
            # Link/exclusive creation keeps a concurrent writer from losing data.
            try:
                os.link(tmp, target)
            except FileExistsError as exc:
                raise ValueError(f"配方文件已存在，拒绝覆盖 {target.name}") from exc
            except OSError:
                if target.exists():
                    raise ValueError(f"配方文件已存在，拒绝覆盖 {target.name}")
                os.replace(tmp, target)
            else:
                tmp.unlink()
        else:
            os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    out = dict(
        schema=BUNDLE_SCHEMA, path=str(target), sha256=_file_digest(target),
        recipe_sha256=recipe_digest(recipe), branch=recipe["branch"],
        source_fingerprint=source["fingerprint"],
        runtime_manifest_sha256=runtime_info["manifest_sha256"],
    )
    if source.get("source_kind") == "gemsdb":
        out.update(source_kind="gemsdb", source_id=source["source_id"])
    return out


def read_recipe(path, source_dir, *, runtime=None):
    """Read and validate a saved recipe, rejecting links, duplicate keys and drift."""
    raw = _read_regular(path)
    try:
        text = raw.decode("utf-8")
        recipe = json.loads(text, object_pairs_hook=_pairs)
    except _DuplicateKey:
        raise
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"配方 JSON 无效: {exc}") from exc
    source, runtime_info = check_recipe(recipe, source_dir, runtime=runtime)
    canonical = (json.dumps(recipe, ensure_ascii=False, sort_keys=True, indent=2,
                            allow_nan=False) + "\n").encode("utf-8")
    out = dict(
        schema=BUNDLE_SCHEMA, path=str(Path(path).resolve()),
        sha256=_file_digest(path), recipe_sha256=recipe_digest(recipe),
        branch=recipe["branch"], source_fingerprint=source["fingerprint"],
        runtime_manifest_sha256=runtime_info["manifest_sha256"],
        canonical=canonical == raw, recipe=recipe,
    )
    if source.get("source_kind") == "gemsdb":
        out.update(source_kind="gemsdb", source_id=source["source_id"])
    return out


def bcc_summary(recipe, receipt):
    """Bulk-composition/closure ledger derived only from the native receipt."""
    gemsdb = native._is_gembase(recipe)
    label = "GEMBASE" if gemsdb else "MINES"
    expected_receipt = (native.GEMBASE_RECEIPT_SCHEMA if gemsdb
                        else native.RECEIPT_SCHEMA)
    if not isinstance(receipt, dict) or receipt.get("schema") != expected_receipt:
        raise ValueError(f"{label} 原生回执无效")
    if receipt.get("recipe_sha256") != native.fingerprint(recipe):
        raise ValueError(f"{label} 回执与配方摘要不符")
    summary = receipt.get("summary") or {}
    readback = receipt.get("readback") or {}
    checks = receipt.get("checks") or {}
    expected_phases = native.expected_phases(recipe)
    gas_code = recipe["aqueous"]["gas"]
    expected_solutions = 1 + (0 if gas_code == "-" else 1)
    if list(summary.get("phases") or []) != expected_phases:
        raise ValueError(f"{label} 回执相表与配方不一致")
    if sorted(summary.get("components") or []) != sorted(recipe["elements"]):
        raise ValueError(f"{label} 回执独立组分与配方不一致")
    if summary.get("solutions") != expected_solutions:
        raise ValueError(
            f"{label} 回执溶液数 {summary.get('solutions')} 与配方期望 {expected_solutions} 不一致")
    amounts = readback.get("phases") or {}
    missing = [name for name in expected_phases if name not in amounts]
    if missing:
        raise ValueError(f"{label} 回执缺相量: " + "、".join(missing))
    required_checks = ("ic_exact", "aqueous_unique_model", "gas_model_verified",
                       "independent_gas_readback", "activity_contract",
                       "liquid_single_phase", "mass_and_charge_balance",
                       "cold_solve_consistent", "source_unchanged")
    closure_checks = {name: checks.get(name) is True for name in required_checks}
    gas_state_ok = bool((checks.get("gas_disabled") is True) == (gas_code == "-"))
    closure_checks["gas_state_matches_recipe"] = gas_state_ok
    if gas_code != "-":
        amount = readback.get("gas_phase_amount_mol")
        composition = readback.get("gas_composition")
        closure_checks["gas_readback_present"] = bool(
            isinstance(amount, (int, float)) and math.isfinite(amount) and amount > 0
            and isinstance(composition, dict) and composition
            and all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
                    for v in composition.values())
            and sum(composition.values()) > 0
            and isinstance(readback.get("gas_fugacity_bar"), dict)
            and readback.get("gas_fugacity_bar"))
    residual = readback.get("mass_balance_residual")
    closure_ok = (all(closure_checks.values())
                  and isinstance(residual, (int, float)) and abs(residual) < 1e-9)
    activity = receipt.get("activity") or {}
    native_activity = activity.get("native") or {}
    gas = receipt.get("gas")
    out = dict(
        schema=(GEMBASE_BCC_SCHEMA if gemsdb else "frreact.mines-cell-bcc/1"),
        basis="closed batch single cell; recipe inputs + native cold readback",
        components=list(recipe["elements"]),
        temperature_C=recipe["temperature_C"],
        pressure_Pa=recipe["pressure_Pa"],
        bulk_inputs=deepcopy(recipe["compositions"]),
        phase_amounts=[dict(name=name, amount=amounts[name]) for name in expected_phases],
        pH=readback.get("pH"), Eh=readback.get("Eh"), IS=readback.get("IS"),
        Gs=readback.get("Gs"),
        mass_balance_residual=residual,
        checks=closure_checks,
        closure_ok=bool(closure_ok),
        aqueous_model=(native_activity.get("code") if isinstance(native_activity, dict) else None),
        aqueous_sMod=(native_activity.get("sMod") if isinstance(native_activity, dict) else None),
        gas_code=gas_code,
        gas_enabled=(gas_code != "-"),
        gas_phase_amount_mol=readback.get("gas_phase_amount_mol"),
        gas_fugacity_bar=deepcopy(readback.get("gas_fugacity_bar")),
        gas_readback=deepcopy(gas) if isinstance(gas, dict) else None,
        solve_status=(readback.get("resolve") or {}).get("status"),
        note=("闭合单格只核对本配方投料、原生元素/电荷闭合和冷读回一致性；"
              "不代表开放体系、分区网格或地史适用性"),
    )
    if gemsdb:
        out.update(source_kind="gemsdb", source_id=recipe.get("source_id"),
                   source_profile=(receipt.get("source") or {}).get("profile"))
    return out


def bundle_summary(recipe, receipt):
    bcc = bcc_summary(recipe, receipt)
    return dict(
        schema=(GEMBASE_WORKFLOW_SCHEMA if native._is_gembase(recipe) else SCHEMA),
        recipe_sha256=receipt["recipe_sha256"],
        source=deepcopy(receipt["source"]),
        runtime=deepcopy(receipt["runtime"]),
        project_key=receipt["project_key"],
        system_key=receipt["system_key"],
        checks=deepcopy(receipt["checks"]),
        phase_types=deepcopy(receipt.get("phase_types")),
        activity=deepcopy(receipt.get("activity")),
        gas=deepcopy(receipt.get("gas")),
        numeric_check=deepcopy(receipt.get("numeric_check")),
        readback=deepcopy(receipt["readback"]),
        summary=deepcopy(receipt["summary"]),
        bcc=bcc,
        entry=receipt["entry"],
        export_dir=receipt["export_dir"],
    )


def _write_manifest(directory):
    directory = Path(directory)
    manifest = directory / "SHA256SUMS"
    rows = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"证据目录含链接 {path}")
        if path.is_file() and path != manifest:
            rows.append(f"{_file_digest(path)}  {path.relative_to(directory).as_posix()}")
    manifest.write_text("\n".join(rows) + "\n")
    return len(rows)


def verify_bundle(directory):
    """Verify a workflow bundle's manifest and listed files."""
    directory = Path(directory)
    sums = directory / "SHA256SUMS"
    if sums.is_symlink() or not sums.is_file():
        raise ValueError("证据目录缺少 SHA256SUMS")
    seen = set()
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        match = SUMS_RE.match(line)
        if match is None:
            raise ValueError("SHA256SUMS 格式错误")
        expected, rel = match.groups()
        parts = Path(rel).parts
        if rel in seen or ".." in parts or Path(rel).is_absolute() or "\\" in rel:
            raise ValueError("SHA256SUMS 路径非法")
        seen.add(rel)
        path = directory / rel
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"证据文件缺失或为链接 {rel}")
        if _file_digest(path) != expected:
            raise ValueError(f"证据文件摘要不符 {rel}")
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"证据目录含链接 {path}")
        if path.is_file() and path != sums:
            rel = path.relative_to(directory).as_posix()
            if rel not in seen:
                raise ValueError(f"证据目录含未登记文件 {rel}")
    return dict(directory=str(directory), files=len(seen),
                manifest_sha256=_file_digest(sums))


def run_cell(recipe, source_dir, work_dir, *, runtime=None):
    """Compile one closed cell in a new isolated dir and seal its evidence."""
    if not isinstance(recipe, dict):
        raise ValueError("配方须为对象")
    if recipe.get("schema") not in (native.SCHEMA, native.GEMBASE_SCHEMA):
        raise ValueError("配方 schema 不符")
    runtime_info = native.runtime_manifest(runtime or native.RUNTIME)
    source = _inspect_recipe_source(recipe, source_dir)
    native.validate_recipe(recipe, source)
    work = Path(work_dir).absolute()
    if work.exists() or work.is_symlink():
        raise ValueError("隔离工作目录已存在，拒绝覆盖")
    if ".." in work.parts:
        raise ValueError("工作目录不能含上级路径")
    modeling_workspace._assert_not_protected(work)
    receipt = native.compile_cell(recipe, source_dir, work, runtime=runtime or native.RUNTIME)
    if receipt.get("recipe_sha256") != recipe_digest(recipe):
        raise ValueError("原生回执配方摘要与输入不符")
    bcc = bcc_summary(recipe, receipt)
    if not bcc["closure_ok"]:
        raise ValueError(("GEMBASE" if native._is_gembase(recipe) else "MINES") +
                         " 单格闭合核对未通过")
    input_path = work / "input.json"
    input_data = (json.dumps(recipe, ensure_ascii=False, sort_keys=True, indent=2,
                             allow_nan=False) + "\n").encode("utf-8")
    with input_path.open("xb") as stream:
        stream.write(input_data)
    summary = bundle_summary(recipe, receipt)
    summary["input"] = dict(path=str(input_path.relative_to(work)), sha256=_file_digest(input_path),
                            recipe_sha256=recipe_digest(recipe))
    (work / "workflow.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    files = _write_manifest(work)
    summary["manifest"] = dict(path=str(work / "SHA256SUMS"), files=files,
                               sha256=_file_digest(work / "SHA256SUMS"))
    return summary


def run_recipe_file(recipe_path, source_dir, work_dir, *, runtime=None):
    loaded = read_recipe(recipe_path, source_dir, runtime=runtime)
    return run_cell(loaded["recipe"], source_dir, work_dir, runtime=runtime)


def describe(summary):
    """Compact human-readable summary for UI/report logs."""
    if not isinstance(summary, dict):
        return ""
    checks = summary.get("checks") or {}
    bcc = summary.get("bcc") or {}
    readback = summary.get("readback") or {}
    source = summary.get("source") or {}
    activity = (summary.get("activity") or {}).get("native") or {}
    gas = summary.get("gas")
    required = list((bcc.get("checks") or {}).keys()) or list(checks.keys())
    failed = [k for k in required
              if (bcc.get("checks") or {}).get(k) is False]
    if not failed:
        failed = [k for k, v in checks.items() if v is False]
    gas_text = ("气相关闭"
                if not bcc.get("gas_enabled") else
                ("气相 " + str(bcc.get("gas_code")) +
                 f" · 气相量 {bcc.get('gas_phase_amount_mol')} mol" +
                 f" · 逸度 {bcc.get('gas_fugacity_bar')} bar"))
    label = "GEMBASE" if source.get("source_kind") == "gemsdb" else "MINES"
    lines = [
        f"{label} 闭合单格 · 分支 {source.get('branch')} · 源指纹 {str(source.get('fingerprint'))[:16]}",
        f"{summary.get('project_key')} / {summary.get('system_key')}",
        f"T {readback.get('temperature_C'):g} °C · P {readback.get('pressure_Pa')/1e6:g} MPa",
        f"水相 {bcc.get('aqueous_model') or readback.get('activity_code')} "
        f"sMod {bcc.get('aqueous_sMod')} · {gas_text}",
        f"pH {readback.get('pH'):.9g} · IS {readback.get('IS'):.9g} · Eh {readback.get('Eh'):.9g}",
        f"Gs {readback.get('Gs'):.12g} J/mol · 质量/电荷残差 {readback.get('mass_balance_residual'):.3e}",
        "闭合检查  " + ("全部通过" if bcc.get("closure_ok") and not failed
                        else "存在失败 " + "、".join(failed)),
        "产物 " + str(summary.get("export_dir")),
    ]
    return "\n".join(lines)


EXAMPLE_RECIPE = {
    "schema": native.SCHEMA,
    "project": {"code": "FRMines", "name": "example"},
    "system": "cell1",
    "branch": "withoutss",
    "temperature_C": 25.0,
    "pressure_Pa": 100000.0,
    "elements": ["C", "Ca", "Cl", "F", "H", "Na", "O", "Si", "Zz"],
    "aqueous": {"phase": "aq_gen", "code": "H",
                "params": [0.03, 3.72, 1, 1, 1], "gas": "-"},
    "phases": ["Calcite", "Fluorite", "Quartz"],
    "compositions": [
        {"name": "Aqua", "unit": "g", "amount": 1000.0},
        {"name": "NaCl", "unit": "mol", "amount": 0.1},
        {"name": "CaCl2", "unit": "mol", "amount": 0.01},
        {"name": "NaHCO3", "unit": "mol", "amount": 0.01},
        {"name": "Min_Quartz", "unit": "g", "amount": 2.0},
        {"name": "Min_Fluorite", "unit": "g", "amount": 0.5},
    ],
    "title": "structural example",
    "comment": "structure example only; not a geological setting",
}


def example_recipe(source_dir, branch="withoutss", *, runtime=None):
    """Return a validated structural example for the selected source branch.

    The values mirror the isolated compiler verification fixture.  They are an
    operator starting point only and are never a scientific or project input.
    """
    recipe = deepcopy(EXAMPLE_RECIPE)
    recipe["branch"] = branch
    recipe["project"]["name"] = "example"
    recipe["title"] = "structural example"
    recipe["comment"] = "structure example only; not a geological setting"
    check_recipe(recipe, source_dir, runtime=runtime)
    return recipe
