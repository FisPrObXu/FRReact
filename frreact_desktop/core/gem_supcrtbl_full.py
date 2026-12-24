"""Closed-cell compiler for explicitly compiled SUPCRTBL raw subsets.

This complements the frozen legacy ``gems:supcrtbl`` shared-recipe path.  It
accepts a new digest-registered template generated from raw SUPCRTBL records
(including elements outside the legacy 19-element template) and never mutates
the legacy archive or distribution database.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from geochemistry.v250 import gem_decisions, gem_models, gem_system
from geochemistry.v250.gem_decisions import activity_contract
from geochemistry.v250.gem_node import GemNode
from geochemistry.v250 import gem_design as gd
import numpy as np

from . import gem_closed_cells as cells
from . import gem_source_registry as registry
from . import modeling_workspace
from .gem_mines_workflow import recipe_digest

SCHEMA = "frreact.supcrtbl-subset-cell/1"
RECIPE_SCHEMA = "frreact.supcrtbl-subset-recipe/1"
COMPILER = "frreact.gem_supcrtbl_full"
ROOT = Path(__file__).resolve().parents[2]


def _write_new(path, data):
    cells._write_new(path, data)


def _point(source_path, capabilities, celsius, pascal):
    closed = capabilities["capabilities"]["closed_cell"]
    t0, t1 = closed["temperature_window_C"]
    p0, p1 = closed["pressure_window_Pa"]
    if not (t0 <= float(celsius) <= t1 and p0 <= float(pascal) <= p1):
        raise ValueError("温压点超出该子集已登记单格窗口 %g–%g °C，%g–%g MPa"
                         % (t0, t1, p0 / 1e6, p1 / 1e6))
    env = ROOT / "var/development/GEM-R1/third-party/rkt/env/lib"
    run = subprocess.run(
        [sys.executable, "-B", str(Path(gd.__file__).with_name("standard_state.py")),
         str(celsius), str(pascal), "--window",
         repr(t0), repr(t1), repr(p0), repr(p1)],
        input=Path(source_path).read_bytes(),
        env=dict(os.environ, LD_LIBRARY_PATH=str(env),
                 PYTHONPATH=str(env / "python3.12/site-packages")),
        capture_output=True)
    if run.returncode:
        raise ValueError("标准态子进程失败：" + run.stderr.decode()[-800:])
    return json.loads(run.stdout)


def _formula_rows(table):
    return {r["key"]: r for r in table["species"]}


def build_bulk(table, recipe):
    """Convert explicit aqueous-species and solid moles to valid input totals."""
    rows = _formula_rows(table)
    coef = {"mol": 1.0, "mmol": 1e-3, "umol": 1e-6, "µmol": 1e-6}
    totals = {}
    oxygen_expected = 0.0
    net_charge = 0.0

    def add(name, amount, aqueous):
        nonlocal oxygen_expected, net_charge
        if name not in rows:
            raise ValueError("配方引用了子集外记录 " + name)
        row = rows[name]
        net_charge += row["charge"]*amount
        want = "Aqueous" if aqueous else "Solid"
        if row.get("state") != want:
            raise ValueError("配方记录相态不符 " + name)
        for element, count in row["atoms"].items():
            if element == "O":
                oxygen_expected += count * amount
            else:
                totals[element] = totals.get(element, 0.0) + count * amount

    water = float(recipe.get("water_mol", 0.0))
    if not math.isfinite(water) or water <= 0:
        raise ValueError("水量须为正有限数")
    add("H2O(aq)", water, True)
    for item in recipe.get("solutes") or []:
        amount = float(item.get("mol")) * coef.get(item.get("unit", "mol"), 1.0)
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("溶质投料须为正有限数 " + str(item.get("name")))
        add(item["name"], amount, True)
    phases, rock_records = [], []
    for item in recipe.get("rock") or []:
        amount = float(item.get("mol")) * coef.get(item.get("unit", "mol"), 1.0)
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("矿物投料须为正有限数 " + str(item.get("name")))
        add(item["name"], amount, False)
        phases.append(item["name"])
        rock_records.append(dict(name=item["name"], mol=amount))
    if len(set(phases)) != len(phases):
        raise ValueError("矿物相重复")
    # Zero-stock candidate phases are separate from positive rock dosing: they
    # enter the equilibrium phase set without contributing any totals.
    candidates = []
    for name in recipe.get("candidates") or []:
        if not isinstance(name, str):
            raise ValueError("候选相键须为文本 " + repr(name))
        if name in phases or name in candidates:
            raise ValueError("候选相与投料或候选重复 " + name)
        if name not in rows:
            raise ValueError("配方引用了子集外记录 " + name)
        row = rows[name]
        if row.get("state") != "Solid":
            raise ValueError("候选相须为固相 " + name)
        missing_el = sorted(set(row["atoms"]) - {"O"} - set(totals))
        if missing_el:
            raise ValueError("候选相 %s 的元素缺组分输入 %s" % (name, "、".join(missing_el)))
        phases.append(name)
        candidates.append(name)
    totals = {k: v for k, v in totals.items() if v > 0}
    valence = table["valence"]
    missing = sorted(set(totals) - set(valence))
    if missing:
        raise ValueError("缺少固定价态定义 " + "、".join(missing))
    from geochemistry.v250.gem_aqueous import oxygen
    if table.get('balance_basis'):
        if abs(net_charge)>1.e-12:
            raise ValueError('有限氧化还原配方必须电中性')
        totals['O'] = oxygen_expected
        oxy_from_valence = None
    else:
        oxy_from_valence = oxygen(valence, totals)
    if oxy_from_valence is not None and not math.isclose(oxy_from_valence, oxygen_expected, rel_tol=1e-8, abs_tol=1e-9):
        raise ValueError("配方氧量 %.12g 与固定价态闭合值 %.12g 不一致"
                         % (oxygen_expected, oxy_from_valence))
    return dict(totals={k: totals[k] for k in sorted(totals)},
                components=sorted(totals) + ["Zz"], phases=phases,
                rock=rock_records, candidates=candidates, water_mol=water,
                oxygen_expected=oxygen_expected,
                oxygen_from_valence=oxy_from_valence)


def _activity(recipe):
    code = recipe.get("code") or recipe.get("aqueous_model") or "H"
    params = recipe.get("params")
    if params is None:
        params = recipe.get("aqueous_params")
    if params is None:
        params = list(gem_models.AQUEOUS.get(code, {}).get("default_params") or [])
    try:
        vals, _warn = gem_models.validate_aqueous_params(code, list(params))
        background = recipe.get("background")
        if background is None:
            background = recipe.get("aqueous_background", "NaCl")
        mode = recipe.get("mode") or recipe.get("aqueous_mode") or "SIA"
        expected = activity_contract(background, mode, code=code, params=vals)
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("活度配置无效：" + str(exc)) from exc
    eff = expected["effective"]
    if eff.get("code") not in ("D", "H", "1"):
        raise ValueError("仅支持 D/H/1 水相模型")
    gas = recipe.get("gas_eos") or recipe.get("gas") or "-"
    if gas != "-":
        raise ValueError("该 SUPCRTBL 子集未登记独立气相生成能力；请关闭独立气相")
    return expected


def validate_recipe(recipe, table):
    if not isinstance(recipe, dict) or recipe.get("schema") != RECIPE_SCHEMA:
        raise ValueError("请提供 frreact.supcrtbl-subset-recipe/1 配方")
    expected = _activity(recipe)
    bulk = build_bulk(table, recipe)
    return bulk, expected


def _native_table(table):
    """Keep database keys intact. GEMS3K DC labels have 15 usable bytes."""
    from . import gem_library as library
    rows = []
    used = {"water"}
    for row in table["species"]:
        label = row.get("label")
        if row["state"] == "Solid":
            key = row["key"]
            native = library.native_phase_label(key)
            if label not in (None, key, native):
                raise ValueError("原生短名与数据库键映射不一致 %s: %s" % (key, label))
            label = native
            row = dict(row, label=label)
        elif not isinstance(label, str) or not label:
            raise ValueError("水相记录缺少原生名 " + str(row.get("key")))
        if label in used:
            raise ValueError(f"原生记录短名冲突 {label}")
        used.add(label)
        rows.append(row)
    return dict(table, species=rows)


def _phase_keys(table, phases):
    selected = set(phases)
    reverse = {"water": "water"}
    for row in table["species"]:
        if row["state"] == "Solid" and row["key"] in selected:
            reverse[row["label"]] = row["key"]
    if len(reverse) != len(phases) + 1:
        raise ValueError("子集相表缺项或重复")
    return reverse


def run_subset_cell(recipe, source, work_dir):
    """Run one isolated closed cell from a registered SUPCRTBL raw subset."""
    source = Path(source).expanduser()
    resolved = registry.resolve_ct_source({"path": str(source)}, require_supported=False)
    caps = resolved["capabilities"]
    closed = caps.get("capabilities", {}).get("closed_cell") or {}
    if not closed.get("supported"):
        raise ValueError("该来源未登记闭合单格生成能力")
    if closed.get("compiler") != COMPILER:
        raise ValueError("该来源闭合单格实现未登记：" + str(closed.get("compiler")))
    window = registry.tp_window(caps)
    if window is not None and not resolved['table'].get('balance_basis'):
        raise ValueError("内部错误：子集来源不应声明 CT 能力窗口")
    if not isinstance(recipe, dict) or recipe.get("schema") != RECIPE_SCHEMA:
        raise ValueError("请提供 frreact.supcrtbl-subset-recipe/1 配方")
    t = float(recipe.get("temperature_C"))
    p = float(recipe.get("pressure_Pa"))
    if not math.isfinite(t) or not math.isfinite(p):
        raise ValueError("温压点须为有限数")
    expected_activity = _activity(recipe)
    eff = expected_activity["effective"]
    table = _point(resolved["path"], caps, t, p)
    if (abs(table.get("T_K", 0) - (t + 273.15)) > 1e-7
            or abs(table.get("P_Pa", 0) - p) > 1e-4):
        raise ValueError("标准点温压与配方不符")
    if (table.get("database") != resolved["table"]["database"]
            or table.get("version") != resolved["table"]["version"]
            or table.get("sha256") != resolved["table"]["sha256"]):
        raise ValueError("标准点库身份不符")
    bulk, expected2 = validate_recipe(recipe, table)
    if expected2["effective"] != eff:
        raise ValueError("活度合同不一致")
    phases = bulk["phases"]
    table = _native_table(table)
    phase_keys = _phase_keys(table, phases)
    phase_records = cells._selected_phase_records(table, phases)
    work = Path(work_dir).absolute()
    if ".." in work.parts or work.exists() or work.is_symlink():
        raise ValueError("隔离工作目录须不存在且不含上级路径")
    modeling_workspace._assert_not_protected(work)
    work.mkdir(parents=True)
    digest_before = sha256(Path(resolved["path"]).read_bytes()).hexdigest()
    if digest_before != resolved["sha256"]:
        raise ValueError("子集来源模板摘要不符")
    _write_new(work / "recipe.json", cells._canonical_bytes(recipe))
    input_doc = dict(
        schema="frreact.supcrtbl-subset-input/1",
        recipe_sha256=recipe_digest(recipe),
        source=dict(path=str(Path(resolved["path"]).resolve()),
                    template_sha256=digest_before,
                    source_id=resolved["source_id"], branch=resolved["branch"],
                    database=table["database"], version=table["version"],
                    database_sha256=table["sha256"],
                    raw_path=table.get("database_file", {}).get("path")),
        temperature_C=t, pressure_Pa=p,
        totals=bulk["totals"], components=bulk["components"], phases=phases,
        candidates=bulk["candidates"],
        water_mol=bulk["water_mol"], oxygen_expected=bulk["oxygen_expected"],
        oxygen_from_valence=bulk["oxygen_from_valence"],
        phase_records=phase_records,
        activity=dict(code=eff.get("code"), params=list(eff.get("params") or []),
                      background=eff.get("background"), mode=eff.get("mode"),
                      gas="-"))
    _write_new(work / "input.json", cells._canonical_bytes(input_doc))
    package = gd.assemble(work / "system", table, bulk["totals"], phases,
                          background=eff.get("background"), mode=eff.get("mode"),
                          code=eff.get("code"), params=eff.get("params"))
    binding = package["binding"]
    if (binding.get("system", {}).get("components") != bulk["components"]
            or binding.get("system", {}).get("phases") != list(phase_keys)
            or binding.get("system", {}).get("solutions") != 1
            or binding.get("mode") != eff.get("mode")):
        raise ValueError("原生体系组分/相表/模式与配方不符")
    native_activity, dch = cells._check_activity(binding, expected_activity)
    native_contract = activity_contract(eff.get("background"), eff.get("mode"),
                                        code=eff.get("code"), params=eff.get("params"))
    if native_contract.get("effective", {}).get("native_key") != {
            "D": "AQELIA/aq_gen/Davies", "H": "AQELIA/aq_gen/EDH_H",
            "1": "AQELIA/aq_gen/DH_LL"}.get(eff.get("code")):
        raise ValueError("活度合同未绑定所请求水相模型")
    with GemNode(binding) as node:
        trial = node.dump()
        identity = deepcopy(node.identity)
        if any(abs(value) > 1e-12 for value in trial["xPH"]):
            raise ValueError("初始体系不是冷启动状态")
        solved, meta = node.solve(trial)
    _write_new(work / "equilibrium.json", cells._canonical_bytes(solved))
    with GemNode(binding) as node:
        node.load(solved)
        readback = node.dump()
    ph_diff = abs(readback["pH"] - solved["pH"])
    is_diff = abs(readback["IS"] - solved["IS"])
    gs_diff = abs(readback["Gs"] - solved["Gs"])
    xph_diff = max(abs(a - b) for a, b in zip(readback["xPH"], solved["xPH"]))
    cold_load_ok = (ph_diff < 1e-9 and is_diff < 1e-12
                    and gs_diff <= 1e-6 * max(1.0, abs(solved["Gs"]))
                    and xph_diff < 1e-12)
    if not cold_load_ok:
        raise ValueError("冷读回与求解状态不一致")
    with GemNode(binding) as node:
        solved2, meta2 = node.solve(trial)
    cold_solve_ok = (abs(solved2["pH"] - solved["pH"]) < 1e-4
                     and abs(solved2["IS"] - solved["IS"]) < 1e-6 * max(1.0, abs(solved["IS"]))
                     and abs(solved2["Gs"] - solved["Gs"])
                     <= 1e-4 * max(1.0, abs(solved["Gs"])))
    if not cold_solve_ok:
        raise ValueError("冷启动再求解未收敛到同一状态")
    residual, scale = cells._balance_residual(dch, readback)
    phases_amounts = {phase_keys[k]: v for k, v in
                      cells._phase_amounts(binding["system"], readback).items()}
    if set(phases_amounts) != set(["water"] + phases):
        raise ValueError("相量清单与配方不符")
    if (phases_amounts.get("water", 0.0) <= 0.0
            or readback["xPA"][0] <= 0.0
            or readback["vPS"][0] <= 0.0
            or readback["mPS"][0] <= 0.0):
        raise ValueError("冷读回水相量或体积无效")
    for name in phases:
        if phases_amounts.get(name, -1.0) < -1e-12:
            raise ValueError(f"冷读回相量为负 {name}")
    if table.get('balance_basis'):
        audit = gd.Audit(binding, trial, table)
        audit.check(trial, readback, 1.)
        audit.check(trial, solved2, 1.)
    initial_solid = {row["name"]: row["mol"] for row in bulk["rock"]}
    initial_solid.update({name: 0.0 for name in bulk["candidates"]})
    reaction = {}
    for name in phases:
        before = initial_solid.get(name, 0.0)
        after = phases_amounts[name]
        net = after - before
        reaction[name] = dict(
            initial_mol=before, final_mol=after, net_mol=net,
            direction=("precipitated" if net > 1e-12
                       else "dissolved" if net < -1e-12 else "unchanged"))
    checks = dict(
        source_registered=True, source_unchanged=digest_before == resolved["sha256"],
        point_in_window=True, phase_records_match=True,
        activity_contract=True, liquid_single_phase=True, gas_disabled=True,
        mass_and_charge_balance=residual <= 1e-8 * scale,
        cold_load_consistent=cold_load_ok, cold_solve_consistent=cold_solve_ok)
    readback_doc = dict(
        pH=readback["pH"], IS=readback["IS"], Gs=readback["Gs"],
        Eh=readback.get("Eh"), phases=phases_amounts,
        temperature_C=readback.get("TK", t + 273.15) - 273.15,
        pressure_Pa=readback.get("P", p),
        water_mol=readback["xPA"][0], mass_balance_residual=residual,
        mass_balance_scale=scale,
        resolve=dict(status="converged", iterations=meta.get("iterations")),
        cold_load_diff=dict(pH=ph_diff, IS=is_diff, Gs=gs_diff,
                            xPH=xph_diff),
        cold_solve_diff=dict(
            pH=abs(solved2["pH"] - solved["pH"]),
            IS=abs(solved2["IS"] - solved["IS"]),
            Gs=abs(solved2["Gs"] - solved["Gs"])))
    if table.get('balance_basis'):
        readback_doc['redox'] = audit.redox_state(readback)
    receipt = dict(
        schema=SCHEMA, recipe_sha256=input_doc["recipe_sha256"],
        source=input_doc["source"], temperature_C=t, pressure_Pa=p,
        totals=bulk["totals"], components=bulk["components"], phases=phases,
        candidates=bulk["candidates"], reaction=reaction,
        activity=input_doc["activity"], checks=checks,
        readback=readback_doc, identity=identity,
        bulk=dict(water_mol=bulk["water_mol"], rock=bulk["rock"],
                  candidates=bulk["candidates"],
                  oxygen_expected=bulk["oxygen_expected"],
                  oxygen_from_valence=bulk["oxygen_from_valence"]),
        binding=binding)
    _write_new(work / "receipt.json", cells._canonical_bytes(receipt))
    closure_ok = (all(checks.values())
                  and isinstance(residual, (int, float)) and abs(residual) <= 1e-9)
    summary = dict(
        schema=SCHEMA, source=input_doc["source"],
        temperature_C=t, pressure_Pa=p, totals=bulk["totals"],
        components=bulk["components"], phases=["water"] + phases,
        candidates=bulk["candidates"], reaction=reaction,
        phase_records=phase_records,
        activity=input_doc["activity"], checks=checks,
        closure_ok=bool(closure_ok),
        readback=dict(pH=readback["pH"], IS=readback["IS"], Gs=readback["Gs"],
                      phases=phases_amounts,
                      water_mol=readback["xPA"][0],
                      temperature_C=readback.get("TK", t + 273.15) - 273.15,
                      pressure_Pa=readback.get("P", p),
                      mass_balance_residual=residual,
                      mass_balance_scale=scale),
        recipe_sha256=input_doc["recipe_sha256"],
        inputs=dict(totals=bulk["totals"], components=bulk["components"],
                    water_mol=bulk["water_mol"]),
        summary=dict(components=bulk["components"], phases=list(binding["system"]["phases"]),
                     species=list(binding["system"]["species"]),
                     solutions=binding["system"]["solutions"],
                     activity=native_activity, system_sha256=binding.get("sha256")),
        entry=binding["entry"], export_dir=str(Path(binding["entry"]).parent),
        binding_sha256=binding.get("sha256"), identity=identity,
        point=dict(T_K=table["T_K"], P_Pa=table["P_Pa"], denW=table["denW"],
                   epsW=table["epsW"], species_count=len(table["species"])))
    if 'redox' in readback_doc:
        summary['readback']['redox'] = readback_doc['redox']
    _write_new(work / "summary.json", cells._canonical_bytes(summary))
    _manifest(work)
    verify_evidence(work)
    return summary


def _manifest(directory):
    root = Path(directory)
    entries = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(path.relative_to(root))
        if rel == "manifest.json":
            continue
        entries.append(dict(path=rel, sha256=sha256(path.read_bytes()).hexdigest(),
                            bytes=path.stat().st_size))
    doc = dict(schema="frreact.supcrtbl-subset-manifest/1", files=entries)
    _write_new(root / "manifest.json", cells._canonical_bytes(doc))
    return doc


def verify_evidence(directory):
    """Verify manifest, native binding, activity contract and cold readback."""
    root = Path(directory)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("证据清单缺失")
    doc = json.loads(manifest_path.read_text())
    if doc.get("schema") != "frreact.supcrtbl-subset-manifest/1":
        raise ValueError("证据清单格式不符")
    listed = {row["path"]: row for row in doc["files"]}
    actual = {str(p.relative_to(root)) for p in root.rglob("*")
              if p.is_file() and p.name != "manifest.json"}
    if set(listed) != actual:
        raise ValueError("证据文件集合与清单不一致")
    for rel, row in listed.items():
        data = (root / rel).read_bytes()
        if sha256(data).hexdigest() != row["sha256"] or len(data) != row["bytes"]:
            raise ValueError("证据文件摘要不符 " + rel)
    receipt = json.loads((root / "receipt.json").read_text())
    if receipt.get("schema") != SCHEMA:
        raise ValueError("回执 schema 不符")
    summary = json.loads((root / "summary.json").read_text())
    if summary.get("schema") != SCHEMA or not summary.get("closure_ok"):
        raise ValueError("单格闭合检查未通过")
    if not all(receipt.get("checks", {}).values()) or receipt["checks"] != summary.get("checks"):
        raise ValueError("单格闭合分项检查不一致")
    recipe = json.loads((root / "recipe.json").read_text())
    if recipe.get("schema") != RECIPE_SCHEMA or recipe_digest(recipe) != receipt.get("recipe_sha256"):
        raise ValueError("单格配方摘要不符")
    if receipt.get("recipe_sha256") != summary.get("recipe_sha256"):
        raise ValueError("单格回执与汇总配方摘要不符")
    source = receipt.get("source") or {}
    source_path = Path(str(source.get("path") or ""))
    if (not source_path.is_file()
            or sha256(source_path.read_bytes()).hexdigest() != source.get("template_sha256")):
        raise ValueError("子集模板缺失或摘要不符")
    resolved = registry.resolve_ct_source({"path": str(source_path)},
                                          require_supported=False)
    if (resolved["source_id"] != source.get("source_id")
            or resolved["branch"] != source.get("branch")
            or resolved["table"].get("database") != source.get("database")
            or resolved["table"].get("version") != source.get("version")
            or resolved["table"].get("sha256") != source.get("database_sha256")):
        raise ValueError("子集来源登记已变化")
    if summary.get("source") != source:
        raise ValueError("汇总来源与回执不符")
    raw_path = Path(str(source.get("raw_path") or ""))
    if raw_path.is_file():
        if sha256(raw_path.read_bytes()).hexdigest() != source.get("database_sha256"):
            raise ValueError("子集原始记录库摘要不符")
    binding = receipt.get("binding") or {}
    if binding.get("sha256") != summary.get("binding_sha256"):
        raise ValueError("原生体系摘要与汇总不符")
    system, _payload = gem_system.verified(binding)
    bulk = build_bulk(resolved["table"], recipe)
    phases = bulk["phases"]
    candidates = bulk["candidates"]
    if receipt.get("candidates", []) != candidates:
        raise ValueError("子集候选相清单与配方不符")
    if summary.get("candidates", []) != candidates:
        raise ValueError("子集汇总候选相与配方不符")
    if ("reaction" in receipt or "reaction" in summary) and (
            receipt.get("reaction") != summary.get("reaction")):
        raise ValueError("子集回执与汇总反应清单不符")
    table = _native_table(resolved["table"])
    phase_keys = _phase_keys(table, phases)
    pairs = [(r["key"], r["label"]) for r in cells._selected_phase_records(table, phases)]
    if (receipt.get("phases") != phases or summary.get("phases") != ["water"] + phases
            or pairs != [(r.get("key"), r.get("label")) for r in summary.get("phase_records", [])]):
        raise ValueError("子集相名与原库记录不符")
    if (system.get("components") != receipt.get("components")
            or system.get("phases") != list(phase_keys)
            or system.get("solutions") != 1):
        raise ValueError("原生体系组分或相表与回执不符")
    eff = receipt.get("activity") or {}
    expected = activity_contract(eff.get("background"), eff.get("mode"),
                                 code=eff.get("code"), params=list(eff.get("params") or []))
    _activity_native, dch = cells._check_activity(binding, expected)
    equilibrium = json.loads((root / "equilibrium.json").read_text())
    with GemNode(binding) as node:
        node.load(equilibrium)
        readback = node.dump()
    stored = receipt.get("readback") or {}
    if (abs(readback["pH"] - stored.get("pH", float("nan"))) > 1e-9
            or abs(readback["IS"] - stored.get("IS", float("nan"))) > 1e-12
            or abs(readback["Gs"] - stored.get("Gs", float("nan")))
            > 1e-6 * max(1.0, abs(stored.get("Gs", 0.0)))):
        raise ValueError("子集证据冷读回与回执不符")
    residual, _scale = cells._balance_residual(dch, readback)
    if abs(residual - stored.get("mass_balance_residual", float("nan"))) > 1e-12:
        raise ValueError("子集证据质量/电荷残差不符")
    phase_amounts = {phase_keys[k]: v for k, v in cells._phase_amounts(system, readback).items()}
    if set(phase_amounts) != set(stored.get("phases") or {}):
        raise ValueError("子集证据相量集合不符")
    for name, value in stored["phases"].items():
        if abs(phase_amounts[name] - value) > 1e-12:
            raise ValueError(f"子集证据相量不符 {name}")
    if set(summary.get("readback", {}).get("phases") or {}) != set(phase_amounts):
        raise ValueError("子集汇总相量集合不符")
    return dict(ok=True, receipt=receipt, summary=summary,
                manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                residual=residual)


def describe(summary):
    """Compact human-readable report for a SUPCRTBL raw-subset cell."""
    checks = summary.get("checks") or {}
    rb = summary.get("readback") or {}
    source = summary.get("source") or {}
    return "\n".join([
        "SUPCRTBL 原始子集闭合单格 · 数据库 " + str(source.get("database")),
        "模板摘要 " + str(source.get("template_sha256"))[:16] + " · 库摘要 " +
        str(source.get("database_sha256"))[:16],
        f"元素/组分 {summary.get('components')}",
        f"T {summary.get('temperature_C'):g} °C · P {summary.get('pressure_Pa')/1e6:g} MPa",
        f"pH {rb.get('pH'):.9g} · IS {rb.get('IS'):.9g} · Gs {rb.get('Gs'):.12g} J/mol",
        f"相量 {json.dumps(rb.get('phases'), ensure_ascii=False, sort_keys=True)}",
        f"质量/电荷残差 {rb.get('mass_balance_residual'):.3e}",
        "闭合检查  " + ("全部通过" if all(checks.values()) and summary.get("closure_ok")
                        else "存在失败 " + "、".join(k for k, v in checks.items() if not v)),
        "原生体系 " + str(summary.get("entry")),
    ])
