"""Compile and cold-read a closed MINES single-cell equilibrium with GEMSGUI tools.

The source database is strictly read-only. Every run stages one phase branch,
one generated aqueous phase (explicit validated D/H/1 parameters), an optional
generated independent gas/fluid phase (off/I/P/7), replays an explicit bulk
recipe in an isolated project, exports native DCH/IPM/DBR and verifies the
result through FRReact's independent GEMS3K reader and solver.  Non-zero gas
BIPs and parameter overrides that differ from the native DMc readback are
rejected explicitly rather than silently ignored.
"""
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from geochemistry.v250 import gem_models
from geochemistry.v250 import gem_system
from geochemistry.v250.gem_decisions import (activity_contract, native_ipm_activity,
                                             native_ipm_gas)
from geochemistry.v250.gem_node import GemNode
from geochemistry.v250.gem_system import fingerprint, require

from .gem_mines import _read_files, inspect_mines

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "var/runtime/chemistry/gemsgui"
GEMS3K_LIB = ROOT / "var/runtime/chemistry/gems3k/lib"
SCHEMA = "frreact.mines-cell/1"
RECEIPT_SCHEMA = "frreact.mines-cell-receipt/1"
GEMBASE_SCHEMA = "frreact.gembase-cell/1"
GEMBASE_RECEIPT_SCHEMA = "frreact.gembase-cell-receipt/1"
# GEMS3K 5.4.1 ActivityConsistencyCheck() / pa_AqActivityPrimal use a fixed
# 0.01 log10 tolerance between solver dual-potential activities/pH and
# primal molality*gamma values; below it the native DBR pH is not replaced.
NATIVE_ACTIVITY_LOG10_TOL = 1e-2
NATIVE_PH_BASIS = (
    "GEMS3K 5.4.1 ActivityConsistencyCheck()/pa_AqActivityPrimal log10 "
    "threshold 0.01; native DBR pH is dual-potential, independent pH is "
    "-log10(m_H*gamma_H) from cold-read species amounts")
ACTIVITY = dict(code="H", params=[0.03, 3.72, 1, 1, 1], gas="-")
UNITS = {
    "mol": "M", "mmol": "h", "umol": "Y", "µmol": "Y",
    "kg": "G", "g": "g", "mg": "y",
}
PROJECT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,9}$")
SYSTEM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,11}$")
SUMS_RE = re.compile(r"^([0-9a-f]{64})  ([A-Za-z0-9._/-]+)$")
RECIPE_KEYS = {"schema", "project", "system", "branch", "temperature_C",
               "pressure_Pa", "elements", "aqueous", "gas_parameters", "phases",
               "compositions", "title", "comment"}


def _digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runtime_manifest(runtime=RUNTIME):
    """Verify the complete isolated console tool bundle before executing it."""
    runtime = Path(runtime).resolve()
    sums = runtime / "SHA256SUMS"
    require(sums.is_file() and not sums.is_symlink(), "缺少 GEMSGUI 运行库摘要清单")
    entries = {}
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        match = SUMS_RE.match(line)
        require(match is not None, "GEMSGUI 摘要清单格式错误")
        rel = match.group(2)
        require(rel not in entries and ".." not in Path(rel).parts and
                not Path(rel).is_absolute() and "\\" not in rel, "GEMSGUI 清单路径非法")
        entries[rel] = match.group(1)
    required = {
        "bin/check-db", "bin/gems-project", "bin/gems3k-export",
        "lib/libGEMS3K.so", "Resources/gemsgui-config.json",
        "patches/0001-m_param-optima-guard.patch",
        "patches/0002-service_new-headless-aq.patch",
        "patches/0003-m_phase2-ideal-fluid-class.patch",
    }
    require(required <= entries.keys(), "GEMSGUI 摘要清单缺少必要文件")
    for rel, expected in entries.items():
        path = runtime / rel
        require(path.is_file() and not path.is_symlink(), f"GEMSGUI 运行库文件缺失或为链接 {rel}")
        require(_digest(path) == expected, f"GEMSGUI 文件摘要不符 {rel}")
    for area in ("bin", "lib", "Resources", "patches"):
        root = runtime / area
        require(root.is_dir() and not root.is_symlink(), f"GEMSGUI 缺少目录 {area}")
        for item in root.rglob("*"):
            require(not item.is_symlink(), f"GEMSGUI 运行库含链接 {item}")
            if item.is_file():
                rel = item.relative_to(runtime).as_posix()
                require(rel in entries, f"GEMSGUI 运行库有未登记文件 {rel}")
    for name in ("check-db", "gems-project", "gems3k-export"):
        require(os.access(runtime / "bin" / name, os.X_OK), f"GEMSGUI 工具不可执行 {name}")
    require(_digest(runtime / "lib/libGEMS3K.so") == _digest(GEMS3K_LIB / "libGEMS3K.so"),
            "GEMSGUI 与生产 GEMS3K 库版本不一致")
    try:
        provenance = json.loads((runtime / "PROVENANCE.json").read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"GEMSGUI 来源记录无效: {exc}") from exc
    require(provenance.get("version") == "3.14.0" and
            isinstance(provenance.get("component"), str) and
            provenance["component"].startswith("GEMSGUI console tools") and
            provenance.get("gems3k", {}).get("library_sha256") ==
            _digest(GEMS3K_LIB / "libGEMS3K.so"),
            "GEMSGUI 版本、组件或 GEMS3K 摘要不符")
    return dict(directory=str(runtime), manifest_sha256=_digest(sums),
                version=provenance["version"], entries=len(entries))


def _env(runtime, recipe):
    activity = recipe["aqueous"]
    ld = [str(runtime / "lib"), str(GEMS3K_LIB)]
    if os.environ.get("LD_LIBRARY_PATH"):
        ld.append(os.environ["LD_LIBRARY_PATH"])
    return dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(ld),
                QT_QPA_PLATFORM="offscreen",
                GEMS_PROJECT_AQ_CODE=activity["code"],
                GEMS_PROJECT_AQ_PARAMS=",".join(repr(float(x)) for x in activity["params"]),
                GEMS_PROJECT_GAS_CODE=activity["gas"])


def expected_phases(recipe):
    """Return native phase names in generated order for a validated recipe."""
    out = [recipe["aqueous"]["phase"]]
    gas = recipe["aqueous"].get("gas", "-")
    if gas != "-":
        out.append(gem_models.GAS[gas]["phase_name"])
    out.extend(recipe.get("phases") or [])
    return out


def _num(value, label):
    require(type(value) in (int, float) and math.isfinite(value), f"{label} 必须有限")
    value = float(value)
    text = str(int(value)) if value.is_integer() else f"{value:.10g}"
    require(len(text) < 8 and "e" not in text.lower() and ":" not in text,
            f"{label} 超出原生键字段范围")
    return text


def packed_key(recipe):
    project = recipe["project"]["code"]
    system = recipe["system"]
    t = float(recipe["temperature_C"])
    p_bar = float(recipe["pressure_Pa"]) / 1e5
    ts, ps = _num(t, "温度"), _num(p_bar, "压力 bar")
    fields = (project, "G", system, "0", "0", ps, ts, "0")
    widths = (10, 3, 12, 5, 8, 8, 8, 4)
    packed = "".join(f"{field:<{width}}" for field, width in zip(fields, widths))
    require(len(packed) == 58, "SysEq 键宽度不符")
    colon = ":".join([project, "G", system, "0", "0", ps, ts, "0"]) + ":"
    return packed, colon


def _is_gembase(recipe):
    return isinstance(recipe, dict) and recipe.get("schema") == GEMBASE_SCHEMA


def validate_recipe(recipe, source_info):
    gemsdb = isinstance(source_info, dict) and source_info.get("source_kind") == "gemsdb"
    label = "GEMBASE" if gemsdb else "MINES"
    expected_schema = GEMBASE_SCHEMA if gemsdb else SCHEMA
    require(isinstance(recipe, dict) and recipe.get("schema") == expected_schema,
            f"{label} 配方 schema 不符")
    allowed_keys = RECIPE_KEYS | ({"source_id"} if gemsdb else set())
    require(set(recipe) <= allowed_keys, f"{label} 配方含未识别字段")
    if gemsdb:
        require(recipe.get("source_id") == source_info.get("source_id"),
                "GEMBASE 配方来源 ID 与只读来源审计不符")
    branch = recipe.get("branch")
    if not gemsdb:
        require(branch in ("withoutss", "withss"), "请选择配方相分支 withoutss 或 withss")
    require(branch == source_info.get("branch"), "配方分支与只读来源审计分支不符")
    project = recipe.get("project")
    require(isinstance(project, dict) and set(project) == {"code", "name"}
            and isinstance(project.get("code"), str) and PROJECT_RE.match(project["code"])
            and isinstance(project.get("name"), str) and PROJECT_RE.match(project["name"]),
            f"{label} 工程代码或名称无效")
    require(isinstance(recipe.get("system"), str) and SYSTEM_RE.match(recipe["system"]),
            f"{label} 体系名称无效")
    for key in ("temperature_C", "pressure_Pa"):
        value = recipe.get(key)
        require(type(value) in (int, float) and math.isfinite(value), f"{key} 无效")
    require(recipe["pressure_Pa"] > 0, "压力必须为正")
    elements = recipe.get("elements")
    require(isinstance(elements, list) and elements and all(
        isinstance(x, str) and x for x in elements), "elements 须为非空列表")
    require(len(set(elements)) == len(elements), "elements 有重复")
    missing = [x for x in elements if x not in source_info["ic_symbols"]]
    require(not missing, f"{label} 所选分支缺独立组分: " + "、".join(missing))
    require({"H", "O", "Zz"} <= set(elements), "闭式水溶液体系必须显式列出 H、O 与电荷组分 Zz")
    activity = recipe.get("aqueous")
    require(isinstance(activity, dict) and
            set(activity) == {"phase", "code", "params", "gas"},
            "缺少显式水相生成配置")
    require(activity.get("phase") == "aq_gen", "生成水相相名必须为 aq_gen")
    code = activity.get("code")
    require(code in gem_models.AQUEOUS,
            f"不支持的生成水相模型 {code!r}；仅支持 {tuple(gem_models.AQUEOUS)}")
    gas_code = activity.get("gas")
    require(gas_code in gem_models.GAS,
            f"不支持的气相/流体模型 {gas_code!r}；仅支持 {tuple(gem_models.GAS)}")
    if gemsdb and gas_code != "-":
        raise ValueError("该 GEMBASE 来源未登记独立气相/流体 EOS 编译能力；仅支持 gas=-")
    params = activity.get("params")
    require(isinstance(params, list) and len(params) == 5
            and all(type(x) in (int, float) and math.isfinite(x) for x in params),
            "水相活度参数必须为 5 项有限数值")
    vals, _warnings = gem_models.validate_aqueous_params(code, params)
    require(all(abs(float(x) - y) < 1e-12 for x, y in zip(params, vals)),
            "水相活度参数校验失败")
    contract = activity_contract(None, None, code=code, params=vals)
    require(contract["effective"]["code"] == code, "水相活度合同与配方不符")
    if "gas_parameters" in recipe:
        if gemsdb:
            raise ValueError("该 GEMBASE 来源仅支持 gas=-，不能携带 gas_parameters")
        rec = recipe["gas_parameters"]
        require(isinstance(rec, dict), "gas_parameters 须为参数集对象")
        gem_models.validate_parameter_set(rec)
        require(rec.get("kind") == "gas_eos"
                and rec.get("payload", {}).get("model") == gas_code,
                "gas_parameters 模型代码与 aqueous.gas 不符")
        gem_models.native_write_check(rec, native_gas_species=None)
    phases = recipe.get("phases")
    require(isinstance(phases, list) and all(isinstance(x, str) and x for x in phases),
            "phases 须为相名列表")
    require(len(set(phases)) == len(phases) and not (set(phases) & {
        "aq_gen", "gas_gen", "fluid_gen", "Fluid"}),
        "phases 重复或含流体/生成相")
    by_name = {}
    solid_stages = ("s", "c") if gemsdb else ("s",)
    for item in source_info["phases"]:
        key = item["key"].split(":")
        if (len(key) == 5 and key[0] == "s" and key[3] in solid_stages
                and len(item["references"]) == 1):
            by_name.setdefault(key[2], []).append(item)
    for name in phases:
        hits = by_name.get(name, [])
        if len(hits) != 1:
            if any(x["key"].split(":")[2] == name for x in source_info["phases"]):
                raise ValueError(f"所选相 {name} 不是单端元纯固相或名称不唯一，暂不支持固溶体/流体")
            raise ValueError(f"{label} 所选分支未找到纯固相 {name}")
    rows = recipe.get("compositions")
    require(isinstance(rows, list) and rows, "缺少 Compos 配方")
    names = [r.get("name") for r in rows if isinstance(r, dict)]
    require(len(names) == len(rows) and all(isinstance(x, str) and x for x in names)
            and len(set(names)) == len(names), "Compos 配方项缺失或重名")
    compositions = source_info.get("compos_totals", {})
    for row in rows:
        require(set(row) == {"name", "unit", "amount"}, "Compos 配方字段不符")
        require(row.get("unit") in UNITS, f"不支持的配方单位 {row.get('unit')!r}")
        require(type(row.get("amount")) in (int, float) and math.isfinite(row["amount"])
                and row["amount"] > 0, f"配方用量无效 {row['name']}")
        matches = [key for key in compositions if key.split(":", 1)[0] == row["name"]]
        require(len(matches) == 1, f"{label} {branch} 配方项不存在或名称不唯一 {row['name']}")
        key = matches[0]
        amounts = compositions[key]
        require(amounts is not None, source_info.get("compos_errors", {}).get(key, f"无法读取配方项 {key}"))
        missing = sorted(symbol for symbol, value in amounts.items() if value and symbol not in elements)
        require(not missing, f"{label} {branch} 配方项 {key} 需要选择独立组分 " + "、".join(missing))
    for key in ("title", "comment"):
        value = recipe.get(key, "")
        require(isinstance(value, str) and len(value.encode()) < 64
                and "\n" not in value and "\r" not in value, f"{key} 无效")
    return True


def _unwrap(value):
    if isinstance(value, list):
        require(len(value) == 1, "原生键包装长度异常")
        value = value[0]
    require(isinstance(value, str), "原生键字段类型异常")
    return value


def _stage_source(source_dir, info, work, runtime):
    if info.get("source_kind") == "gemsdb":
        from . import gem_gembase as gembase
        raw = gembase._read_files(source_dir, gembase.PROFILES[info["source_id"]])
        selected = dict(raw)
    else:
        branch = info["branch"]
        raw = _read_files(source_dir, branch=branch)
        selected = {name: data for name, data in raw.items()
                    if not name.startswith("phase.") or f".phases.{branch}." in name}
    expected = {}
    for name, row in info["files"].items():
        require(name.endswith(".ndx"), "只读文件清单键异常")
        stem = name[:-4]
        expected[name] = row["index_sha256"]
        expected[stem + ".pdb"] = row["pdb_sha256"]
    require(sorted(selected) == sorted(expected), "所选分支文件清单与只读审计不符")
    for name, data in selected.items():
        require(sha256(data).hexdigest() == expected[name], f"暂存期间源文件变化 {name}")
    resources = work / "app/Resources"
    dbdir = resources / "DB.default"
    dbdir.mkdir(parents=True)
    support = runtime / "Resources"
    for item in sorted(support.rglob("*")):
        require(not item.is_symlink(), "运行库 Resources 含链接")
        rel = item.relative_to(support)
        target = resources / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, target)
    for name, data in selected.items():
        with (dbdir / name).open("xb") as stream:
            stream.write(data)
    (work / "user/projects").mkdir(parents=True)
    return sorted(selected)


def _run(args, *, work, runtime, recipe, log, timeout=180):
    path = work / "logs" / (log + ".log")
    path.parent.mkdir(exist_ok=True)
    # GEMSGUI writes ~/Library/Gems3/log even with -u. Confine those files
    # to the same per-run work directory as the database and exported project.
    with tempfile.TemporaryDirectory(dir=work, prefix="gem-home-") as home:
        env = _env(runtime, recipe)
        env["HOME"] = home
        proc = subprocess.run([str(x) for x in args], cwd=str(work),
                              env=env, capture_output=True, text=True,
                              timeout=timeout)
        output = (proc.stdout or "") + (proc.stderr or "")
        ipm = Path(home) / "Library/Gems3/log/ipmlog.txt"
        if ipm.is_file() and ipm.stat().st_size:
            output += "\nIPM log\n" + ipm.read_text(errors="replace")
    path.write_text("COMMAND: " + " ".join(str(x) for x in args) + "\n" +
                    f"EXIT: {proc.returncode}\n" + output)
    require(proc.returncode == 0,
            f"原生工具失败 {Path(args[0]).name} ({proc.returncode}): {output[-800:]}")
    return output


def _load_records(path):
    data = json.loads(Path(path).read_bytes())
    require(isinstance(data, list) and data and all(
        isinstance(x, dict) and isinstance(x.get("key"), list)
        and isinstance(x.get("dod"), dict) for x in data), f"原生导出格式无效 {Path(path).name}")
    return data


def _key_tuple(key):
    return tuple(_unwrap(x).strip() for x in key)


def _pad(fields, widths):
    require(len(fields) == len(widths) and all(
        isinstance(x, str) and x and len(x.encode()) <= w for x, w in zip(fields, widths)),
        "原生记录键宽度不符")
    return "".join(f"{x:<{w}}" for x, w in zip(fields, widths))


def _make_replay(recipe, project, phase_records, compos_records, dump, packed):
    keys = {_key_tuple(x["key"]): x for x in phase_records}
    ic_keys = []
    for raw in project["dod"]["ICvp"]:
        text = _unwrap(raw)
        require(len(text.encode()) == 32, "原生 IC 键宽度不符")
        ic_keys.append(text)
    activity = recipe["aqueous"]
    aq_info = gem_models.AQUEOUS[activity["code"]]
    gas_code = activity["gas"]
    wanted = [dict(typ="a", name=activity["phase"], role="aqueous",
                   stage="aq", engine=aq_info["generator_key"],
                   allowed=("a",), label="水相")]
    if gas_code != "-":
        ginfo = gem_models.GAS[gas_code]
        wanted.append(dict(typ=ginfo["phase_code"][0],
                           name=ginfo["phase_name"], role="gas",
                           stage="gm", engine=ginfo["generator_key"],
                           allowed=("f", "g"), label="气相/流体相"))
    solid_stages = ("s", "c") if _is_gembase(recipe) else ("s",)
    wanted.extend(dict(typ="s", name=name, role="solid", stage=solid_stages,
                       engine=None, allowed=("s",), label="固相")
                  for name in recipe["phases"])
    processed = set()
    chosen = {}
    for item in wanted:
        typ, name = item["typ"], item["name"]
        matches = [k for k in keys if k[0] == typ and k[2] == name]
        require(len(matches) == 1,
                f"原生项目找不到唯一{item['label']}记录 {name}")
        k = matches[0]
        stage_ok = (k[3] in item["stage"] if isinstance(item["stage"], tuple)
                    else k[3] == item["stage"])
        require(stage_ok,
                f"{name} 相记录类型/模型不符: {k[3]!r} != {item['stage']!r}")
        if item["engine"] is not None:
            require(k[4] == item["engine"],
                    f"{name} 引擎标识 {k[4]!r} 与模型合同 {item['engine']!r} 不符")
        if item["role"] == "solid":
            require(k[3] in solid_stages, f"{name} 不满足纯固相约束")
        rec = keys[k]
        pdc = rec["dod"].get("pDC_v_")
        require(isinstance(pdc, list) and pdc, f"相 {name} 缺少物种引用")
        if item["role"] == "solid":
            require(len(pdc) == 1, f"固相 {name} 含多个端元，固溶体尚未支持")
        if k in processed:
            raise ValueError(f"相 {name} 被重复选择")
        processed.add(k)
        chosen[name] = (k, item)
    require(len(processed) == len(wanted), "所选相重名或类型冲突")
    on = ["IComp|" + x for x in ic_keys]
    formula = dump.get("dcs")
    require(isinstance(formula, dict) and formula, "原生导出缺少物种化学计量")
    selected_dcs = set()
    for item in wanted:
        k, meta = chosen[item["name"]]
        rec = keys[k]
        ph_key = _pad(k, (4, 8, 16, 4, 16))
        on.append("Phase|" + ph_key)
        for raw in rec["dod"]["pDC_v_"]:
            text = _unwrap(raw)
            require(len(text.encode()) == 32, "原生相物种键宽度不符")
            dc28 = text[:28]
            require(dc28 in formula, f"物种 {text!r} 不在原生化学计量清单中")
            if meta["role"] == "aqueous":
                require(dc28.startswith("a"), f"水相 {item['name']} 含非水溶液物种 {dc28!r}")
            elif meta["role"] == "gas":
                require(dc28.startswith(("f", "g")),
                        f"气相 {item['name']} 含非挥发物种 {dc28!r}")
            else:
                require(not dc28.startswith(("f", "g", "a")),
                        f"固相 {item['name']} 含自由流体或水溶液物种 {dc28!r}")
            require(dc28 not in selected_dcs, "物种被重复选中")
            selected_dcs.add(dc28)
            on.append("DComp|" + dc28)
    require(len(on) == len(set(on)), "原生切换清单有重复项")
    rows = []
    for row in recipe["compositions"]:
        matches = [x for x in compos_records if _key_tuple(x["key"])[0] == row["name"]]
        require(len(matches) == 1, f"Compos 记录不唯一或不存在 {row['name']}")
        k = _key_tuple(matches[0]["key"])
        full = _pad(k, (16, 4, 28))
        rows.append(dict(page="Compos", name=full, val=float(row["amount"]),
                         unit=UNITS[row["unit"]], nObj=0, nIdx=0))
    eq = dict(key=packed, on=on, rows=rows,
              title=recipe.get("title", "FRReact MINES closed cell"),
              comment=recipe.get("comment", "MINES native single cell"))
    return dict(dcs=formula, equilibria=[eq])

def _parse_tsv(path, expected_phases):
    text = Path(path).read_text()
    lines = [line for line in text.splitlines() if line.strip()]
    require(len(lines) == 2 and lines[0].startswith("key\tstatus\t"), "原生 replay 输出行数异常")
    parts = lines[1].split("\t")
    require(len(parts) == 10, "原生 replay 输出列数异常")
    keys = ["key", "status", "skipped", "pH", "Eh", "IS", "G", "ITG", "seconds", "phases"]
    row = dict(zip(keys, parts))
    require(row["status"] == "ok" and row["skipped"] == "0", f"原生平衡失败: {row['status']}")
    for name in ("pH", "Eh", "IS", "G", "seconds"):
        row[name] = float(row[name])
        require(math.isfinite(row[name]), f"原生结果 {name} 非有限")
    row["ITG"] = int(row["ITG"])
    amounts = {}
    for item in row["phases"].split(";"):
        if not item:
            continue
        prefix, raw = item.rsplit("=", 1)
        short = prefix.split()[-1]
        require(short in expected_phases and short not in amounts, "原生相量含未请求相或重复相")
        amounts[short] = float(raw)
        require(math.isfinite(amounts[short]) and amounts[short] >= 0, "原生相量非法")
    require("aq_gen" in amounts and amounts["aq_gen"] > 0, "原生水相量为零或缺失")
    row["phase_amounts"] = amounts
    return row


def _saved_key_matches(saved, packed, colon):
    if saved == packed or saved == colon:
        return True
    if isinstance(saved, str) and ":" in saved:
        return [x.strip() for x in saved.rstrip(":").split(":")] == \
               [x.strip() for x in colon.rstrip(":").split(":")]
    return False


def _extract_gas_readback(summary, dch, ipm):
    """Read generated gas/fluid phase species and DMc rows from native IPM."""
    ginfo = native_ipm_gas(ipm)
    if ginfo is None:
        return None, None, None
    idx = ginfo["phase_index"]
    counts = dch["nDCinPH"]
    start_sp = sum(counts[:idx])
    nsp = counts[idx]
    species = [summary["species"][j] for j in range(start_sp, start_sp + nsp)]
    col = ginfo["dmc_columns"]
    if ginfo["code"] == "I":
        require(col == 0, "理想气相 IPM 不应包含 DMc 列")
        return ginfo, {nm: None for nm in species}, species
    require(col == 7, f"立方气相 DMc 列数 {col} 不为 7")
    lsmdc = ipm.get("LsMdc") or []
    require(len(lsmdc) >= idx * 3 + 1, "原生 IPM 缺少 LsMdc 气相段")
    start = sum((lsmdc[q * 3] if len(lsmdc) > q * 3 else 0) * counts[q]
                for q in range(idx))
    dmc = ipm.get("DMc") or []
    rows = list(dmc[start:start + col * nsp])
    require(len(rows) == col * nsp,
            f"原生 IPM DMc 段长度 {len(rows)} 与气相物种数 {nsp} 不符")
    sp_map = {nm: rows[i * col:(i + 1) * col] for i, nm in enumerate(species)}
    return ginfo, sp_map, species


def _check_export(entry, recipe, expected_phases, replay, source_label):
    summary, payload = gem_system.inspect_system(entry)
    require(abs(summary["temperature_C"][0] - recipe["temperature_C"]) < 1e-7,
            "原生导出温度与配方不符")
    require(abs(summary["pressure_Pa"][0] - recipe["pressure_Pa"]) <= 1e-4,
            "原生导出压力与配方不符")
    require(set(summary["components"]) == set(recipe["elements"]),
            "原生导出独立组分与配方不符")
    gas_code = recipe["aqueous"]["gas"]
    expected_solutions = 1 + (1 if gas_code != "-" else 0)
    require(summary["solutions"] == expected_solutions
            and summary["phase_index"]
            and all(p in expected_phases for p in summary["phases"])
            and set(summary["phases"]) == set(expected_phases)
            and len(summary["phases"]) == len(expected_phases)
            and summary["phases"][0] == recipe["aqueous"]["phase"],
            "原生导出相表/溶液相数与请求不符")
    dch = gem_system.parse(payload["dch"], "dch")[1]
    ipm = gem_system.parse(payload["ipm"], "ipm")[1]
    ccph = list(dch["ccPH"])
    gas_types = [x for x in ccph[1:] if x in ("g", "f")]
    if gas_code == "-":
        phases_ok = (len(ccph) == len(expected_phases) and ccph[0] == "a"
                     and ccph.count("a") == 1 and not gas_types
                     and all(x == "s" for x in ccph[1:]))
    else:
        phases_ok = (len(ccph) == len(expected_phases) and ccph[0] == "a"
                     and ccph.count("a") == 1 and len(gas_types) == 1
                     and all(x in ("a", "s", "g", "f") for x in ccph))
    require(phases_ok, "MINES 导出相类型不是单水相+可选气相+纯固相")
    require(dch["Psat"][0] < dch["Pval"][0] and dch["denW"][0] > 0 and dch["epsW"][0] > 1,
            "MINES 导出不满足液相水物性范围")
    eff = activity_contract(None, None, code=recipe["aqueous"]["code"],
                            params=recipe["aqueous"]["params"])["effective"]
    activity = native_ipm_activity(ipm)
    require(activity["code"] == eff["code"]
            and activity["background"] == eff["background"],
            f"原生 IPM 活度模型/背景 {activity['code']}/{activity['background']} "
            f"与配方 {eff['code']}/{eff['background']} 不符")
    values = list(activity["PMc"][:5])
    require(len(values) == 5 and all(abs(a - b) < 1e-4
            for a, b in zip(values, eff["params"])),
            f"原生 IPM 参数与 {eff['code']} 合同不符 {values} 期望 {eff['params']}")
    gas_detail = None
    numeric_report = None
    if gas_code == "-":
        require(native_ipm_gas(ipm) is None, "配方关闭气相但原生 IPM 出现气相相段")
        require(all(x not in ("f", "g") for x in dch["ccPH"]),
                "配方关闭气相但 DCH 含自由流体相")
    else:
        ginfo, sp_map, gspecies = _extract_gas_readback(summary, dch, ipm)
        require(ginfo is not None and ginfo["code"] == gas_code,
                f"原生 IPM 气相模型 {None if ginfo is None else ginfo['code']} "
                f"与配方 {gas_code} 不符")
        gmodel = gem_models.GAS[gas_code]
        require(ginfo["LsMod"] == list(gmodel["LsMod"]),
                f"原生 IPM 气相 LsMod {ginfo['LsMod']} 与 {gas_code} 不符")
        require(ginfo["dmc_columns"] == (0 if gas_code == "I" else 7),
                f"原生气相 DMc 列数 {ginfo['dmc_columns']} 与模型 {gas_code} 不符")
        gphase = gmodel["phase_name"]
        require(summary["phases"][ginfo["phase_index"]] == gphase,
                f"原生导出声明的气相相名与 {gphase} 不符")
        require(dch["ccPH"][ginfo["phase_index"]] == gmodel["phase_code"][0],
                f"原生 DCH 气相相类型 {dch['ccPH'][ginfo['phase_index']]!r} "
                f"与模型 {gas_code} 不符")
        if gas_code == "I":
            nat_rec = gem_models.make_parameter_set(
                "gas_eos", "I", name="MINES native ideal gas readback",
                species_params={nm: None for nm in gspecies},
                source="native IPM gas phase readback",
                database="MINES DB19.1.default", mixing_rule="ideal")
            native_species = {}
        else:
            nat_rec = gem_models.make_parameter_set(
                "gas_eos", gas_code,
                name=f"MINES native {gas_code} DMc readback",
                species_params=sp_map,
                source="native IPM DMc readback (database DComp CPg columns)",
                database="MINES DB19.1.default", mixing_rule="van_der_waals")
            native_species = sp_map
        requested_rec = recipe.get("gas_parameters")
        if requested_rec is not None:
            require(requested_rec.get("payload", {}).get("model") == gas_code,
                    "gas_parameters 模型与配方气相代码不符")
            write_check = gem_models.native_write_check(
                requested_rec, native_gas_species=native_species, tolerance=1e-4)
            gas_params = requested_rec
            params_origin = "recipe_requested_equals_native_readback"
        else:
            write_check = gem_models.native_write_check(
                nat_rec, native_gas_species=native_species, tolerance=1e-4)
            gas_params = nat_rec
            params_origin = "native_database_DMc_readback"
        gas_detail = dict(
            code=gas_code, name=gmodel["name"], phase=gphase,
            phase_index=ginfo["phase_index"], species=list(gspecies),
            dmc=(None if gas_code == "I" else {k: list(v) for k, v in sp_map.items()}),
            parameter_set=gas_params, parameters_origin=params_origin,
            write_check=write_check,
        )
    target_phases = {name: typ for name, typ in zip(summary["phases"], dch["ccPH"])}
    binding = gem_system.register(entry, source_label, "AIA")
    with GemNode(binding) as node:
        before = node.dump()
        require(abs(before["pH"] - replay["pH"]) <= NATIVE_ACTIVITY_LOG10_TOL and
                abs(before["IS"] - replay["IS"]) < 1e-6 * max(1., abs(replay["IS"])),
                "冷读回结果与原生 replay 不一致")
        require(abs(before["TK"] - (recipe["temperature_C"] + 273.15)) < 1e-7 and
                abs(before["P"] - recipe["pressure_Pa"]) <= 1e-4,
                "冷读回温压与配方不符")
        require(abs(before["Gs"] - replay["G"]) <= 1e-3 * max(1., abs(before["Gs"])),
                "冷读回吉布斯能与原生 replay 不一致")
        ni, nd = dch["nIC"], dch["nDC"]
        require(len(before["bIC"]) == ni and len(before["xDC"]) == nd,
                "冷读回组分/物种长度不符")
        A = dch["A"]
        require(len(A) == ni * nd, "原生 DCH 化学计量矩阵长度不符")
        residual = max(abs(sum(A[j*ni + i] * before["xDC"][j] for j in range(nd)) -
                           before["bIC"][i]) for i in range(ni))
        scale = max(1., max(abs(x) for x in before["bIC"]))
        require(residual <= 1e-8 * scale, f"冷读回元素/电荷守恒残差过大 {residual:g}")
        for x in list(before["xPH"]) + list(before["xDC"]):
            require(math.isfinite(x) and x >= 0., "冷读回存在负相量或负物种量")
        require(before["mPS"][0] > 0 and before["xPA"][0] > 0 and before["vPS"][0] > 0,
                "冷读回水相量无效")
        if gas_detail is not None:
            gas_idx = gas_detail["phase_index"]
            gas_amount = before["xPH"][gas_idx]
            gas_detail["phase_amount_mol"] = gas_amount
            gas_x = []
            gstart = sum(dch["nDCinPH"][:gas_idx])
            for nm in gas_detail["species"]:
                j = summary["species"].index(nm, gstart)
                gas_x.append(before["xDC"][j] if j >= gstart else 0.0)
            total_x = sum(gas_x)
            require(math.isfinite(gas_amount) and gas_amount > 0
                    and math.isfinite(total_x) and total_x > 0,
                    f"独立气相消失：原生相量 {gas_amount!r} mol、组成和 {total_x!r}；"
                    "不能把零气相作为独立气相有效算例")
            gas_detail["composition"] = {
                nm: v / total_x for nm, v in zip(gas_detail["species"], gas_x)}
        for p in range(1, len(summary["phases"])):
            species_mass = sum(before["xDC"][j] for j in range(nd)
                               if summary["phase_index"][j] == p)
            require(abs(species_mass - before["xPH"][p]) <= 1e-8 * max(1., before["xPH"][p]),
                    "冷读回第 %d 相与物种量不一致" % p)
        numeric_report = gem_models.native_check_from_system(
            summary, payload, before, phase_index=0,
            gas_index=(gas_detail["phase_index"] if gas_detail else None),
            model_code=eff["code"], gas_code=(gas_code if gas_detail else None))
        require(numeric_report["model"] == eff["code"]
                and numeric_report["sMod_native"] == eff["sMod"],
                "原生水相 sMod 与模型决策不符")
        require(numeric_report["pH_abs_diff"] is None
                or numeric_report["pH_abs_diff"] <= NATIVE_ACTIVITY_LOG10_TOL,
                "独立水相 pH 求值与原生读回不符")
        if (numeric_report["pH_abs_diff"] is not None
                and numeric_report["pH_abs_diff"] > 1e-5):
            numeric_report["pH_gap_note"] = NATIVE_PH_BASIS
        require(numeric_report["ionic_strength_abs_diff"] <= 1e-8 * max(
            1.0, abs(numeric_report["ionic_strength_native"] or 0.0)),
            "独立水相离子强度求值与原生读回不符")
        require(numeric_report["gamma_max_abs_diff"] <= 1e-5,
                "独立水相活度系数求值与原生读回不符")
        if numeric_report["water_activity_abs_diff"] is not None:
            require(numeric_report["water_activity_abs_diff"] <= 1e-6,
                    "独立水相水活度求值与原生读回不符")
        if gas_detail is not None:
            gr = numeric_report["gas"]
            gm = gem_models.GAS[gas_code]
            require(gr["model"] == gas_code
                    and gr["sMod_native"] == gm["sMod"]
                    and gr["LsMod_native"] == list(gm["LsMod"]),
                    "独立气相模型元数据与原生读回不符")
            require(gr["gamma_max_abs_diff"] <= 1e-5,
                    "独立气相 gamma 求值与原生读回不符")
            pparc_diff = max(abs(a - b) for a, b in zip(
                gr["pparc_native_bar"] or [], gr["pparc_eval_bar"] or []))
            require(pparc_diff <= 1e-4 * max(1.0, max(
                [abs(v) for v in (gr["pparc_native_bar"] or [0.0])] or [0.0])),
                f"独立气相 Pparc 求值与原生读回不符 {pparc_diff:g}")
            if gr.get("fDQF_native") is not None:
                fdqf_diff = max(abs(a - b) for a, b in zip(
                    gr["fDQF_native"], gr["fDQF_eval"]))
                require(fdqf_diff <= 1e-5,
                        f"独立气相 fDQF 求值与原生读回不符 {fdqf_diff:g}")
            gas_detail["native_readback"] = {
                k: gr.get(k) for k in (
                    "phase", "species", "x", "gamma_native", "gamma_eval",
                    "pparc_native_bar", "pparc_eval_bar", "fDQF_native",
                    "fDQF_eval", "fugacity_bar", "phi", "Z", "molar_volume_cm3",
                    "native_pparc_is_placeholder", "warnings")}
            gas_detail["fugacity_bar"] = {
                nm: val for nm, val in zip(gr["species"], gr["fugacity_bar"])}
        result, meta = node.solve(before)
        require(abs(result["pH"] - before["pH"]) <= NATIVE_ACTIVITY_LOG10_TOL and
                abs(result["IS"] - before["IS"]) < 1e-6 * max(1., abs(before["IS"])),
                "冷启动单格再求解未收敛到同一状态")
    detail = dict(
        phase_types=list(dch["ccPH"]),
        requested_activity=(activity_contract(
            None, None, code=recipe["aqueous"]["code"],
            params=recipe["aqueous"]["params"])),
        native_activity=activity,
        gas=gas_detail,
        numeric_check=dict(
            model=numeric_report["model"],
            sMod_native=numeric_report["sMod_native"],
            LsMod_native=numeric_report["LsMod_native"],
            PMc=numeric_report["PMc"],
            ionic_strength_native=numeric_report["ionic_strength_native"],
            ionic_strength_eval=numeric_report["ionic_strength_eval"],
            ionic_strength_abs_diff=numeric_report["ionic_strength_abs_diff"],
            pH_native=numeric_report["pH_native"],
            pH_eval=numeric_report["pH_eval"],
            pH_abs_diff=numeric_report["pH_abs_diff"],
            pH_tolerance=NATIVE_ACTIVITY_LOG10_TOL,
            pH_tolerance_basis=NATIVE_PH_BASIS,
            pH_gap_note=numeric_report.get("pH_gap_note"),
            gamma_max_abs_diff=numeric_report["gamma_max_abs_diff"],
            water_activity_native=numeric_report["water_activity_native"],
            water_activity_eval=numeric_report["water_activity_eval"],
            water_activity_abs_diff=numeric_report["water_activity_abs_diff"],
            effective_b_gamma=numeric_report["effective_b_gamma"],
            effective_a_size=numeric_report["effective_a_size"],
            warnings=numeric_report["warnings"],
        ),
    )
    return summary, binding, before, result, meta, residual, detail

def compile_cell(recipe, source_dir, work_dir, *, runtime=RUNTIME):
    """Run the complete isolated closed-cell chain and return its receipt."""
    require(isinstance(recipe, dict), "单格配方须为对象")
    gemsdb = _is_gembase(recipe)
    branch = recipe.get("branch")
    runtime_info = runtime_manifest(runtime)
    if gemsdb:
        from . import gem_gembase as gembase
        info = gembase.inspect_source(source_dir, recipe.get("source_id"), branch)
    else:
        require(branch in ("withoutss", "withss"), "请选择配方相分支 withoutss 或 withss")
        info = inspect_mines(source_dir, branch)
    validate_recipe(recipe, info)
    recipe = deepcopy(recipe)
    require(isinstance(work_dir, (str, os.PathLike)) and str(work_dir).strip(), "请指定隔离工作目录")
    work = Path(work_dir).absolute()
    require(".." not in work.parts, "工作目录不能含上级路径")
    require(not work.exists(), "隔离工作目录已存在，拒绝覆盖")
    work.mkdir(parents=True)
    staged = _stage_source(source_dir, info, work, runtime)
    app, user = work / "app", work / "user"
    tools = runtime / "bin"
    _run([tools / "check-db", "-s", str(app), "-u", str(user),
          "-f", str(app / "Resources/DB.default")], work=work, runtime=runtime,
         recipe=recipe, log="check-db")
    packed, colon_key = packed_key(recipe)
    project_key = recipe["project"]["code"] + ":" + recipe["project"]["name"] + ":"
    if gemsdb:
        filter_arg = "." + gembase.PROFILES[recipe["source_id"]]["filter"]
    else:
        filter_arg = ".3rdparty.mines"
    _run([tools / "gems-project", "-s", str(app), "-u", str(user), "new", project_key,
          filter_arg, ",".join(recipe["elements"])], work=work, runtime=runtime,
         recipe=recipe, log="new")
    logs = (work / "logs/new.log").read_text()
    require("project " + project_key + " created" in logs and "was not created" not in logs,
            "MINES 工程创建输出异常")
    dumps = {}
    for module in ("projec", "icomp", "compos", "phase"):
        out = work / f"{module}.json"
        _run([tools / "gems-project", "-s", str(app), "-u", str(user), "export",
              module, project_key, str(out)], work=work, runtime=runtime,
             recipe=recipe, log="export-" + module)
        dumps[module] = _load_records(out)
    project = dumps["projec"][0]
    require(_key_tuple(project["key"]) == (recipe["project"]["code"], recipe["project"]["name"]),
            "原生工程键不符")
    ic_names = sorted(_unwrap(x)[:4].strip() for x in project["dod"]["ICvp"])
    require(ic_names == sorted(recipe["elements"]), "原生 IC 列表与请求元素不精确一致")
    phase_keys = {_key_tuple(x["key"]) for x in dumps["phase"]}
    aq_code = recipe["aqueous"]["code"]
    aq_info = gem_models.AQUEOUS[aq_code]
    if gemsdb:
        # Some local libraries ship a static aqueous phase (PSI/Nagra aq_sit_p)
        # alongside the explicitly requested generated aq_gen.  Only the
        # requested generated phase is selected into the replay.
        aqueous = [k for k in phase_keys
                   if k[0] == "a" and k[2] == recipe["aqueous"]["phase"]]
        require(len(aqueous) == 1 and aqueous[0][0] == "a"
                and aqueous[0][4] == aq_info["generator_key"],
                f"生成水相不唯一或引擎标识不是 {aq_info['generator_key']}")
    else:
        aqueous = [k for k in phase_keys if k[0] == "a"]
        require(len(aqueous) == 1 and aqueous[0][2] == recipe["aqueous"]["phase"]
                and aqueous[0][4] == aq_info["generator_key"],
                f"生成水相不唯一或引擎标识不是 {aq_info['generator_key']}")
    gas_code = recipe["aqueous"]["gas"]
    if gas_code != "-":
        ginfo = gem_models.GAS[gas_code]
        gen_gas = [k for k in phase_keys if k[2] == ginfo["phase_name"]]
        require(len(gen_gas) == 1 and gen_gas[0][0] == ginfo["phase_code"][0]
                and gen_gas[0][3] == "gm" and gen_gas[0][4] == ginfo["generator_key"],
                f"生成气相/流体相不唯一或引擎标识不是 {ginfo['generator_key']}")
    else:
        require(not [k for k in phase_keys if k[2] in ("gas_gen", "fluid_gen")],
                "配方关闭气相但原生项目生成了气相/流体相")
    ph_names = {k[2] for k in phase_keys}
    missing_ph = [name for name in recipe["phases"] if name not in ph_names]
    require(not missing_ph, "原生工程缺请求固相: " + "、".join(missing_ph))
    solid_stages = ("s", "c") if gemsdb else ("s",)
    for name in recipe["phases"]:
        matches = [k for k in phase_keys if k[0] == "s" and k[2] == name]
        require(len(matches) == 1, f"原生工程相 {name} 不唯一或非固相")
        k = matches[0]
        require(k[3] in solid_stages, f"{name} 是固溶体相或相态不受支持，当前单格链仅支持纯固相")
        rec = next(x for x in dumps["phase"] if _key_tuple(x["key"]) == k)
        require(len(rec["dod"].get("pDC_v_") or []) == 1, f"{name} 不是单端元固相")
    dump_path = work / "dump.json"
    _run([tools / "gems-project", "-s", str(app), "-u", str(user), "dump",
          project_key, str(dump_path)], work=work, runtime=runtime, recipe=recipe, log="dump")
    dump = json.loads(dump_path.read_bytes())
    replay_doc = _make_replay(recipe, project, dumps["phase"], dumps["compos"], dump, packed)
    replay_path = work / "replay.json"
    replay_path.write_text(json.dumps(replay_doc, indent=1, allow_nan=False) + "\n")
    tsv_path = work / "replay.tsv"
    _run([tools / "gems-project", "-s", str(app), "-u", str(user), "replay",
          project_key, str(replay_path), str(tsv_path), "aia"], work=work,
         runtime=runtime, recipe=recipe, log="replay")
    replay_text = (work / "logs/replay.log").read_text()
    require("replayed 1 equilibria: 1 calculated, 0 failed" in replay_text and
            "not found in this project" not in replay_text,
            "原生 replay 未报告单格成功或存在未解析项")
    wanted_phases = expected_phases(recipe)
    replay = _parse_tsv(tsv_path, wanted_phases)
    require(replay["key"] == colon_key, "原生 replay 保存键不符")
    dump2_path = work / "dump-replayed.json"
    _run([tools / "gems-project", "-s", str(app), "-u", str(user), "dump",
          project_key, str(dump2_path)], work=work, runtime=runtime, recipe=recipe,
         log="dump-replayed")
    dump2 = json.loads(dump2_path.read_bytes())
    equilibria = dump2.get("equilibria") if isinstance(dump2, dict) else None
    require(isinstance(equilibria, list) and len(equilibria) == 1 and
            _saved_key_matches(equilibria[0].get("key"), packed, colon_key),
            "replay 后 SysEq 未保存或键不符")
    export_config = work / "export-config.json"
    export_dir = work / "export"
    export_config.write_text(json.dumps({
        "comment": recipe.get("comment", "MINES native export"),
        "calc_mode": 0, "io_mode": "-j", "brief_mode": False, "with_comments": False,
        "projects": [{"key": project_key,
                      "systems": [{"key": colon_key, "io_mode": "-j"}]}],
    }, indent=1) + "\n")
    _run([tools / "gems3k-export", "-s", str(app), "-u", str(user),
          "-p", str(export_config), "-e", str(export_dir)], work=work,
         runtime=runtime, recipe=recipe, log="export")
    listings = sorted(export_dir.glob("j_*/*-dat.lst"))
    require(len(listings) == 1 and not listings[0].is_symlink(), "原生导出未产生唯一清单")
    entry = listings[0].resolve()
    if gemsdb:
        source_label = f"{info['profile_info']['title']} {info['branch']} {info['fingerprint'][:16]}"
    else:
        source_label = f"MINES DB19.1.default {recipe['branch']} {info['fingerprint'][:16]}"
    summary, binding, before, solved, meta, residual, detail = _check_export(
        entry, recipe, wanted_phases, replay, source_label)
    if gemsdb:
        after = gembase.inspect_source(source_dir, info["source_id"], recipe["branch"])
    else:
        after = inspect_mines(source_dir, recipe["branch"])
    require(after["fingerprint"] == info["fingerprint"], "只读源库在运行后发生变化")
    phases_out = {name: before["xPH"][i] for i, name in enumerate(summary["phases"])}
    gas_code = recipe["aqueous"]["gas"]
    aq_code = recipe["aqueous"]["code"]
    gas_detail = detail.get("gas")
    species_mol = [
        dict(name=name, phase=summary["phases"][summary["phase_index"][j]],
             mol=before["xDC"][j])
        for j, name in enumerate(summary["species"])]
    readback_doc = dict(
        pH=before["pH"], IS=before["IS"], Eh=before["Eh"], Gs=before["Gs"],
        temperature_C=before["TK"] - 273.15, pressure_Pa=before["P"],
        phases=phases_out, species_mol=species_mol,
        mass_balance_residual=residual,
        resolve=dict(pH=solved["pH"], IS=solved["IS"], status=meta["status"]),
        activity_code=aq_code, gas_code=gas_code,
    )
    if gas_detail is not None:
        readback_doc["gas_phase_amount_mol"] = gas_detail.get("phase_amount_mol")
        readback_doc["gas_composition"] = gas_detail.get("composition")
        readback_doc["gas_fugacity_bar"] = gas_detail.get("fugacity_bar")
        readback_doc["gas_parameter_set_sha256"] = gas_detail["parameter_set"]["sha256"]
    source_meta = dict(directory=str(Path(source_dir).absolute()), branch=recipe["branch"],
                       fingerprint=info["fingerprint"], files=staged)
    if gemsdb:
        source_meta.update(source_kind="gemsdb", source_id=info["source_id"],
                           profile=info["profile"])
    receipt = dict(
        schema=(GEMBASE_RECEIPT_SCHEMA if gemsdb else RECEIPT_SCHEMA),
        recipe_sha256=fingerprint(recipe),
        source=source_meta,
        runtime=runtime_info, project_key=project_key, system_key=colon_key,
        packed_key=packed, summary=summary, binding=binding,
        replay=replay, readback=readback_doc,
        phase_types=detail["phase_types"],
        activity=dict(contract=detail["requested_activity"],
                      native=detail["native_activity"]),
        gas=gas_detail,
        numeric_check=detail["numeric_check"],
        checks=dict(
            ic_exact=True,
            aqueous_unique_edh_h=(aq_code == "H"),
            aqueous_unique_model=True,
            gas_disabled=(gas_code == "-"),
            gas_model_verified=True,
            independent_gas_readback=True,
            activity_contract=True,
            liquid_single_phase=True,
            mass_and_charge_balance=True,
            cold_solve_consistent=True,
            source_unchanged=True),
        entry=str(entry), export_dir=str(entry.parent),
    )
    (work / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False,
                                                   allow_nan=False, indent=2) + "\n")
    return receipt
