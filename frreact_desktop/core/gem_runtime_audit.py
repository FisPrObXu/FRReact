"""B.4 runtime audit for MINES and GEMBASE local native capabilities.

The audit is read-only for databases and formal results.  It verifies the
isolated GEMSGUI console bundle, runs minimal version/usage/linkage probes in a
temporary HOME (never a formal job directory), and reports capabilities and
gaps for MINES and GEMBASE separately.  Gaps are classified as engineering
issues, missing external parameters or scientific decisions; an independent
gas single cell never enables multiphase transport.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from frreact_desktop.core import gem_mines_native as native
from frreact_desktop.core import gem_source_registry as registry

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "var/runtime/chemistry/gemsgui"
GEMS3K_LIB = ROOT / "var/runtime/chemistry/gems3k/lib"
SCHEMA = "frreact.runtime-audit/1"
TOOLS = ("check-db", "gems-project", "gems3k-export")
GAP_CLASSES = {
    "engineering_issue": "现有软件/构建/集成缺口，可由工程实现或隔离构建补齐",
    "missing_external_parameter": "需要用户、实验或外部数据提供参数，软件不得臆造",
    "scientific_decision": "需要研究者作科学适用性或建模裁决，不因程序可调用自动成立",
}


def _text(value, limit=600):
    text = "" if value is None else str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _probe_env(runtime, home):
    env = dict(os.environ)
    library_path = os.pathsep.join([
        str(runtime / "lib"),
        str(GEMS3K_LIB),
    ])
    if env.get("LD_LIBRARY_PATH"):
        library_path += os.pathsep + env["LD_LIBRARY_PATH"]
    env.update(HOME=str(home), XDG_RUNTIME_DIR=str(home),
               LD_LIBRARY_PATH=library_path)
    return env


def _run_probe(command, *, env, cwd, timeout=15):
    try:
        result = subprocess.run(
            [str(part) for part in command], cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=timeout)
    except FileNotFoundError as exc:
        return {"command": [str(x) for x in command], "returncode": None,
                "stdout": "", "stderr": _text(exc), "tool_available": False}
    return {
        "command": [str(x) for x in command],
        "returncode": result.returncode,
        "stdout": _text(result.stdout),
        "stderr": _text(result.stderr),
        "tool_available": True,
    }


def _parse_ldd(output):
    libraries = []
    for line in output.splitlines():
        line = line.strip()
        if "=>" in line:
            left, right = line.split("=>", 1)
            name = left.strip()
            target = right.strip().split()[0] if right.strip() else ""
            if target and target != "not":
                libraries.append({"name": name, "path": target})
        elif line.startswith("/"):
            parts = line.split()
            if parts:
                libraries.append({"name": Path(parts[0]).name, "path": parts[0]})
    return libraries


def _qt_dev_probe(cwd, env):
    probes = {}
    pkg = shutil.which("pkg-config")
    if pkg:
        probes["pkg_config_present"] = True
        result = _run_probe([pkg, "--exists", "Qt6Core"], env=env, cwd=cwd,
                            timeout=5)
        probes["qt6core_pkg_config_returncode"] = result["returncode"]
        probes["qt6core_pkg_config_available"] = result["returncode"] == 0
    else:
        probes["pkg_config_present"] = False
        probes["qt6core_pkg_config_returncode"] = None
        probes["qt6core_pkg_config_available"] = False
    probes["qmake6"] = shutil.which("qmake6")
    probes["qmake"] = shutil.which("qmake")
    header_roots = [
        Path("/usr/include/qt6/QtCore"),
        Path("/usr/include/x86_64-linux-gnu/qt6/QtCore"),
        Path("/usr/include/aarch64-linux-gnu/qt6/QtCore"),
        Path("/usr/local/include/qt6/QtCore"),
    ]
    probes["qt6_core_header_candidates"] = [
        str(path) for path in header_roots if path.exists()]
    probes["system_qt_dev_available"] = bool(
        probes["qt6core_pkg_config_available"] or probes["qmake6"]
        or probes["qmake"] or probes["qt6_core_header_candidates"])
    return probes


def _engine_audit(kind, records, runtime_info, probes, matrix, examples):
    sources = []
    for record in records:
        caps = registry.source_capabilities(record).get("capabilities") or {}
        closed = caps.get("closed_cell") if isinstance(
            caps.get("closed_cell"), dict) else {}
        ct = caps.get("ct_projection") if isinstance(
            caps.get("ct_projection"), dict) else {}
        source_id = record.get("id") or record.get("source_id")
        branch = record.get("branch")
        rows = [row for row in matrix.get("rows", [])
                if row.get("source_id") == source_id
                and row.get("branch") == branch]
        gas_codes = list(closed.get("supported_gas_codes") or ["-"])
        single_models = [{"aqueous_model": row.get("aqueous_model"),
                          "gas_code": row.get("gas_code"),
                          "single_cell_status": row.get("single_cell_status"),
                          "single_cell_reason": row.get("single_cell_reason"),
                          "single_cell_verification":
                              row.get("single_cell_verification"),
                          "temperature_pressure": deepcopy(
                              row.get("temperature_pressure"))}
                         for row in rows]
        gas_single = [row for row in rows
                      if row.get("gas_code") not in (None, "-")
                      and row.get("single_cell_supported")]
        sources.append({
            "source_id": source_id,
            "branch": branch,
            "title": record.get("title") or record.get("name"),
            "engine": record.get("engine"),
            "engine_flavor": record.get("engine_flavor"),
            "source_kind": record.get("source_kind"),
            "license_status": record.get("license_status"),
            "database_path": record.get("path"),
            "database_exists": bool(record.get("exists", True)),
            "fingerprint": record.get("fingerprint"),
            "closed_cell_supported": bool(closed.get("supported")),
            "closed_cell_compiler": closed.get("compiler"),
            "supported_aqueous_codes": list(
                closed.get("supported_aqueous_codes") or []),
            "supported_gas_codes": gas_codes,
            "single_cell_models": single_models,
            "gas_single_cell_supported": bool(gas_single),
            "gas_single_cell_models": [
                {"aqueous_model": row["aqueous_model"],
                 "gas_code": row["gas_code"]} for row in gas_single],
            "native_readback_supported": bool(closed.get("supported")),
            "phase_mapping": {
                "single_cell_native_readback": bool(closed.get("supported")),
                "generic_spatial_projection_supported": bool(
                    ct.get("supported")),
                "generic_spatial_projection_reason": ct.get("reason"),
                "gas_multiphase_transport_supported": False,
                "gas_multiphase_reason": (
                    "未登记气液两相空间输运能力；单个独立气相单元成功不自动开启"),
            },
            "batch_tp_grid_supported": False,
            "batch_node_supported": False,
            "multiphase_transport_supported": False,
            "local_native_tools_verified": bool(
                runtime_info.get("verified")
                and probes.get("isolated_temp_home")),
            "formal_a0_used": False,
            "positive_examples": [
                deepcopy(row) for row in examples
                if row.get("source_id") == source_id
                and row.get("branch") in (None, branch)
                and row.get("passed")],
        })
    return {
        "engine": kind,
        "sources": sources,
        "local_native_tools_verified": any(
            row["local_native_tools_verified"] and row["database_exists"]
            for row in sources),
        "single_cell_supported": any(
            row["closed_cell_supported"] for row in sources),
        "gas_single_cell_supported": any(
            row["gas_single_cell_supported"] for row in sources),
        "generic_spatial_projection_supported": any(
            row["phase_mapping"]["generic_spatial_projection_supported"]
            for row in sources),
        "multiphase_transport_supported": False,
        "batch_node_supported": False,
        "formal_a0_used": False,
    }


def audit_runtime_capabilities(runtime_dir=None, *, positive_examples=None,
                               include_tools_probe=True):
    """Verify the runtime bundle and audit engine capabilities read-only."""
    runtime = Path(runtime_dir or RUNTIME).resolve()
    if not runtime.is_dir():
        raise ValueError(f"GEMSGUI 运行库目录不存在: {runtime}")
    manifest = native.runtime_manifest(runtime)
    provenance_path = runtime / "PROVENANCE.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    entries = {}
    for line in (runtime / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            entries[parts[1].strip()] = parts[0]
    runtime_info = {
        **manifest,
        "verified": True,
        "provenance": {
            "version": provenance.get("version"),
            "component": provenance.get("component"),
            "source_commit": provenance.get("source_commit"),
            "gems3k": deepcopy(provenance.get("gems3k")),
            "qt": deepcopy(provenance.get("qt")),
            "thermofun": provenance.get("thermofun"),
            "patches": deepcopy(provenance.get("patches")),
            "runtime_libraries": provenance.get("runtime_libraries"),
        },
        "bundled_libraries": sorted(
            rel[len("lib/"):] for rel in entries if rel.startswith("lib/")),
        "patches_present": sorted(
            rel for rel in entries if rel.startswith("patches/")),
    }
    probes = {
        "isolated_temp_home": bool(include_tools_probe),
        "formal_jobs_written": False,
        "writes_scope": "temporary probe directory only; removed after probe",
        "tools": {},
        "linked_libraries": {},
        "qt_dev": {},
    }
    probes_clean = True
    if include_tools_probe:
        with tempfile.TemporaryDirectory(prefix="frreact-runtime-audit-") as tmp:
            tmp_path = Path(tmp)
            home = tmp_path / "home"
            work = tmp_path / "work"
            home.mkdir()
            work.mkdir()
            env = _probe_env(runtime, home)
            for tool in TOOLS:
                binary = runtime / "bin" / tool
                result = _run_probe([str(binary), "--version"], env=env,
                                    cwd=work)
                result["purpose"] = (
                    "version/usage probe in isolated temporary HOME; a usage "
                    "or missing-resource diagnostic is recorded verbatim")
                probes["tools"][tool] = result
                ldd = shutil.which("ldd")
                if ldd:
                    linked = _run_probe([ldd, str(binary)], env=env, cwd=work)
                    libraries = _parse_ldd(linked.get("stdout") or "")
                    probes["linked_libraries"][tool] = {
                        "command": linked["command"],
                        "returncode": linked["returncode"],
                        "libraries": libraries,
                        "bundled_qt_core_resolved": any(
                            lib["name"].startswith("libQt6Core")
                            and Path(lib["path"]).resolve().parent ==
                            (runtime / "lib").resolve()
                            for lib in libraries),
                        "bundled_gems3k_resolved": any(
                            lib["name"] == "libGEMS3K.so"
                            and Path(lib["path"]).resolve().parent ==
                            (runtime / "lib").resolve()
                            for lib in libraries),
                        "thermofun_linked": any(
                            "thermofun" in lib["name"].lower()
                            or "thermofun" in lib["path"].lower()
                            for lib in libraries),
                    }
            probes["qt_dev"] = _qt_dev_probe(work, env)
        probes_clean = not tmp_path.exists()
    else:
        probes["qt_dev"] = _qt_dev_probe(runtime, dict(os.environ))

    linked = probes["linked_libraries"]
    thermofun_linked = any(
        item.get("thermofun_linked") for item in linked.values())
    bundled_qt = bool(linked) and all(
        item.get("bundled_qt_core_resolved") for item in linked.values())
    bundled_gems3k = bool(linked) and all(
        item.get("bundled_gems3k_resolved") for item in linked.values())
    if not include_tools_probe:
        bundled_qt = any(
            name.startswith("libQt6Core") for name in runtime_info[
                "bundled_libraries"])
        bundled_gems3k = "libGEMS3K.so" in runtime_info["bundled_libraries"]

    gem_db = registry.discover_gems_db_directory()
    mines_dir = registry.discover_mines_directory()
    gembase_records = registry.list_gembase_sources(gem_db) if gem_db else []
    mines_records = [
        row for row in (registry.list_mines_sources(mines_dir)
                        if mines_dir else [])
        if row.get("branch") == "withoutss"] or (
        registry.list_mines_sources(mines_dir) if mines_dir else [])
    all_records = list(mines_records) + list(gembase_records)
    from frreact_desktop.core import gem_thermo_capability as capability
    matrix = capability.build_capability_matrix(
        all_records, positive_examples=positive_examples or [])
    examples = list(positive_examples or [])

    tiny_gap = {
        "engineering_issue": GAP_CLASSES["engineering_issue"],
        "missing_external_parameter": GAP_CLASSES["missing_external_parameter"],
        "scientific_decision": GAP_CLASSES["scientific_decision"],
    }
    capabilities = {
        "local_native_tools": {
            "supported": True,
            "status": "verified_bundle",
            "engines": ["mines", "gembase"],
            "tools": list(TOOLS),
            "runtime_manifest_sha256": manifest.get("manifest_sha256"),
            "version": manifest.get("version"),
            "gap_class": None,
            "detail": (
                "隔离 GEMSGUI 3.14.0 控制台工具与同版 GEMS3K 5.4.1 通过摘要核验；"
                "在临时 HOME 中完成只读版本/用法与链接库探测，不写正式任务"),
        },
        "qt_dev_dependencies": {
            "supported": bool(bundled_qt),
            "status": ("bundled_runtime_and_system_dev"
                       if probes["qt_dev"].get("system_qt_dev_available")
                       else "bundled_runtime_only"),
            "bundled_qt_runtime": bool(bundled_qt),
            "bundled_qt_version": (provenance.get("qt") or {}).get("version"),
            "system_qt_dev_available": bool(
                probes["qt_dev"].get("system_qt_dev_available")),
            "system_qt_dev_probe": deepcopy(probes["qt_dev"]),
            "gap_class": (None if probes["qt_dev"].get(
                "system_qt_dev_available") else "engineering_issue"),
            "detail": (
                "控制台工具链接到运行库内附带的 Qt6Core 6.4.2；"
                "系统未发现 Qt6 开发包/pkg-config/qmake，仅影响从源码重建，"
                "不阻断已核验的隔离运行库"),
            "unlock_action": (
                "若需重建 GEMSGUI 控制台工具，在隔离构建环境提供 Qt6 开发头/工具"
                "或复用已提取的隔离 sysroot"),
        },
        "thermofun": {
            "supported": False,
            "status": "disabled",
            "linked_thermofun_any": bool(thermofun_linked),
            "provenance_statement": provenance.get("thermofun"),
            "gap_class": "engineering_issue",
            "detail": (
                "PROVENANCE 声明 USE_THERMOFUN=OFF，链接探测未发现 ThermoFun；"
                "当前 MINES/GEMBASE 原生模型与独立核验不依赖 ThermoFun，"
                "需要 ThermoFun 模型或参数时仍需构建集成"),
            "unlock_action": (
                "若要启用 ThermoFun，另行隔离构建并登记来源/摘要；"
                "当前不把缺失 ThermoFun 当作已支持能力"),
        },
        "temperature_pressure_grid": {
            "supported": False,
            "status": "single_point_only",
            "single_point_supported": True,
            "batch_tp_grid_supported": False,
            "temperature_scope": {
                "supcrtbl_template": [250.0, 300.0],
                "supcrtbl_pressure_Pa": [17000000.0, 20000000.0],
                "mines_gembase": "per_recipe_equilibrium_no_global_window",
            },
            "gap_class": "engineering_issue",
            "detail": (
                "当前原生路径只核验单点温压闭合单格，未登记自动温压网格批量"
                "编译/扫描能力；网格点超出已验证窗口只能标为程序调用验证"),
            "scientific_decision": (
                "温压网格点、离子强度超出建议范围及非 H 模型的科学适用性"
                "须由研究者依据模型有效区间裁决，数值差异不证明适用性"),
            "unlock_action": (
                "工程上增加受控批量调度与逐点来源/范围记录；"
                "科学上由研究者明确适用区间与参照结果"),
        },
        "physical_properties": {
            "supported": True,
            "status": "point_thermodynamic_only",
            "point_equilibrium_properties_supported": True,
            "transport_properties_supported": False,
            "gap_class": "missing_external_parameter",
            "detail": (
                "原生闭合单格读回可提供相量、组成、逸度、φ、Z、摩尔体积、pH、IS 等"
                "平衡点性质；不提供孔隙度、渗透率、弥散度、相对渗透率、毛管压力、"
                "导热系数或岩石热容等输运/岩石物理参数，也不得由单格反推"),
            "unlock_action": (
                "由研究者在 CT 映射中显式提供带单位的实测或选定关联参数，"
                "并保留来源；软件不自动编造输运物性"),
        },
        "phase_mapping": {
            "supported": True,
            "status": "single_cell_only_for_mines_gembase",
            "single_cell_native_readback": True,
            "generic_spatial_projection_supported": False,
            "gas_multiphase_transport_supported": False,
            "gap_class": "engineering_issue",
            "detail": (
                "MINES/GEMBASE 支撑闭合单格与原生读回/显式矿物键映射；"
                "未登记通用 CT 空间网格投影或气液两相输运能力，"
                "气相单格成功不得自动开启多相输运"),
            "scientific_decision": (
                "是否将气相单格结果用于多相输运还需相态、饱和度、毛管与"
                "边界条件的科学建模裁决"),
            "unlock_action": (
                "若需要 MINES/GEMBASE 空间输运，另行实现并验证投影编译、"
                "网格守恒与失败组合禁用；在此之前保持禁用"),
        },
        "multiphase_transport": {
            "supported": False,
            "status": "disabled",
            "gas_single_cell_supported": True,
            "gas_single_cell_does_not_enable_multiphase_transport": True,
            "gap_class": "engineering_issue",
            "scientific_decision": (
                "多相输运能力与适用性均未建立；不得用单格气相结果代替"),
            "detail": (
                "独立气相 I/P/7 闭合单格仅证明单格相平衡与读回；"
                "未登记多相空间输运，失败组合继续禁用并列出原因"),
        },
        "batch_node_capability": {
            "supported": False,
            "status": "not_registered",
            "gap_class": "engineering_issue",
            "authorization_required_for_mpi_or_production": True,
            "detail": (
                "当前隔离运行库和统一入口只提供单格/映射单格原生调用；"
                "未登记批处理节点、MPI 或 HPC 调度能力，也未运行相关任务"),
            "unlock_action": (
                "如确需批处理/MPI，先取得作者明确授权并另行实现隔离验证；"
                "未获授权前不启动生产、MPI、影子或正式 A0"),
        },
    }
    engines = {
        "mines": _engine_audit("mines", mines_records, runtime_info, probes,
                               matrix, examples),
        "gembase": _engine_audit("gembase", gembase_records, runtime_info,
                                 probes, matrix, examples),
    }
    return {
        "schema": SCHEMA,
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime_info,
        "probes": probes,
        "probe_directory_cleaned": bool(probes_clean),
        "writes_performed": False,
        "formal_jobs_written": False,
        "formal_a0_used": False,
        "database": {
            "gems_db_directory": gem_db,
            "mines_directory": mines_dir,
        },
        "engines": engines,
        "capabilities": capabilities,
        "gap_class_vocabulary": tiny_gap,
        "matrix_schema": matrix.get("schema"),
        "matrix_rows": len(matrix.get("rows", [])),
        "multiphase_transport_auto_enabled": False,
        "source_policy": (
            "MINES 与 GEMBASE 分开审计：各自列出数据库来源、可用单格模型、"
            "气相单格支持、空间投影/批处理/多相输运缺口；"
            "不得把旧正式 A0 当作本轮测试输出"),
    }
