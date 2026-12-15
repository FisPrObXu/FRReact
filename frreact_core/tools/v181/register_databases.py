#!/usr/bin/env python3
"""Register the four PHREEQC databases as independent, read-only scenarios.

Rules enforced here
-------------------
* The original files under ``./phreeqc-3.8.6-17100/database``
  are only read.  Their SHA-256 is measured before and after the copy and the
  copy is made into a content-addressed asset store.
* Every database gets its own record (no shared/merged species list).
* Absent elements/phases are recorded as absent.  They are never added.
* ``validation_status`` starts as ``REGISTERED`` and is upgraded only by the
  audit step; loading a database is never treated as thermodynamic validation.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from v181.dbmeta import database_meta, sha256_file  # noqa: E402

V181 = ROOT / "reports" / "flow_v1_8_1"
ASSETS = V181 / "database" / "assets"
REGISTRY_DIR = V181 / "database" / "registry"
DEFAULT_DB_DIR = Path("./phreeqc-3.8.6-17100/database")

DATABASES = [
    {
        "database_id": "phreeqc_dat",
        "display_name": "phreeqc.dat",
        "short_label": "phreeqc.dat",
        "filename": "phreeqc.dat",
        "purpose": "Benchmark / general low-temperature reference used by the v1.7-v1.8 workflow.",
        "purpose_zh": "低温柔和基准库；v1.7–v1.8 工作流使用的参考数据库。",
        "limitations": [
            "No REE master species (La, Ce, Nd, Sm, Gd, Yb, Lu, Y): REE chemistry is NOT_SUPPORTED, not approximated.",
            "Extended Debye-Huckel / WATEQ activity model; above about 1 mol/kgw the model is outside its conventional validity range.",
            "Pressure dependence is parameterised through molar volumes, but the high-pressure probes are untested against measured data in this task.",
            "A thermodynamic dataset is not a site-specific calibration and does not establish mineral identity or reactive surface area.",
        ],
        "limitations_zh": [
            "不含 REE 主物种（La、Ce、Nd、Sm、Gd、Yb、Lu、Y）：REE 化学记为 NOT_SUPPORTED，不做近似。",
            "WATEQ 扩展 Debye-Hückel 活度模型；超过约 1 mol/kgw 已超出常规适用区间。",
            "压力项由摩尔体积参数化，但本任务的高压探针没有实测数据校验。",
            "热力学数据集不是场地标定，也不能证明矿物身份或反应表面积。",
        ],
    },
    {
        "database_id": "llnl",
        "display_name": "LLNL",
        "short_label": "LLNL",
        "filename": "llnl.dat",
        "purpose": "Large general-purpose LLNL dataset with REE aqueous species; primary REE comparison case.",
        "purpose_zh": "大型通用 LLNL 数据集，含 REE 水溶物种；本轮 REE 对照的主案例。",
        "limitations": [
            "Converted from thermo.com.V8.R6.230 (2000); the original header calls the conversion 'relatively untested'.",
            "Species-specific valid temperature ranges are documented in comments but are not enforced by the engine.",
            "LLNL B-dot activity model; not Pitzer. Above about 1-2 mol/kgw results are extrapolations.",
            "The large species inventory contains estimated constants; species presence is not validation.",
            "REE mineral phases are not validated in this task even where names exist.",
        ],
        "limitations_zh": [
            "由 thermo.com.V8.R6.230（2000）转换；原文件自称该转换“相对未经验证”。",
            "各物种的有效温度区间只写在注释里，PHREEQC 不会强制执行。",
            "LLNL B-dot 活度模型，不是 Pitzer；超过约 1–2 mol/kgw 属于外推。",
            "物种数量大且含估算常数；出现某个物种不等于它被验证。",
            "本轮没有验证 REE 矿物相，即使库中存在相名。",
        ],
    },
    {
        "database_id": "thermoddem_v1_10",
        "display_name": "Thermoddem V1.10",
        "short_label": "Thermoddem",
        "filename": "PHREEQC_ThermoddemV1.10_15Dec2020.dat",
        "purpose": "BRGM Thermoddem V1.10 (2020) with REE aqueous species; second REE comparison case.",
        "purpose_zh": "BRGM Thermoddem V1.10（2020），含 REE 水溶物种；第二个 REE 对照案例。",
        "limitations": [
            "B-dot activity model; not Pitzer. High ionic strength results are extrapolations.",
            "Some constants are temperature-analytic; applicability outside 0-300 C is not guaranteed.",
            "REE aqueous species are present, but REE mineral phases and solid-solution behaviour are not validated here.",
            "The database name embeds a release date (2020-12-15); later Thermoddem releases are different datasets and must be registered separately.",
            "A thermodynamic dataset does not prove that a candidate phase is present in the CT sample.",
        ],
        "limitations_zh": [
            "B-dot 活度模型，不是 Pitzer；高离子强度结果属于外推。",
            "部分常数是温度解析式；超出 0–300 °C 不保证适用。",
            "有 REE 水溶物种，但本轮没有验证 REE 矿物相或固溶体行为。",
            "数据库名含 2020-12-15 发布日；后续 Thermoddem 版本是不同数据集，必须单独登记。",
            "热力学数据集不能证明 CT 样品中真的存在某个候选相。",
        ],
    },
    {
        "database_id": "pitzer",
        "display_name": "Pitzer",
        "short_label": "Pitzer",
        "filename": "pitzer.dat",
        "purpose": "Independent high-ionic-strength control; deliberately not required to cover REE.",
        "purpose_zh": "高离子强度独立对照库；按任务要求不要求覆盖 REE。",
        "limitations": [
            "No REE master species: REE is NOT_SUPPORTED, not substituted from another database.",
            "Pyrite and Strontianite are absent from this dataset; those probes are NOT_SUPPORTED.",
            "Pitzer parameters cover selected systems only; unparameterised species fall back to another activity model.",
            "Intended for brines; the low-ionic-strength cases are a control, not the primary use.",
        ],
        "limitations_zh": [
            "不含 REE 主物种：REE 记为 NOT_SUPPORTED，不从其他库借物种。",
            "Pyrite 与 Strontianite 不在该库中，对应探针记为 NOT_SUPPORTED。",
            "Pitzer 参数只覆盖部分体系；未参数化的物种会回退到其他活度模型。",
            "该库面向卤水；低离子强度案例只是对照，不是主要用途。",
        ],
    },
]

PHASE_TARGETS = ("Celestite", "Anhydrite", "Gypsum", "Pyrite")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _copy_asset(src: Path, sha: str, database_id: str) -> Path:
    dest_dir = ASSETS / database_id / sha
    dest = dest_dir / src.name
    if dest.is_file():
        if sha256_file(dest) != sha:
            raise SystemExit(f"existing asset hash mismatch: {dest}")
        return dest
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    shutil.copyfile(src, tmp)
    got = sha256_file(tmp)
    if got != sha:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"copy hash mismatch: {got} != {sha}")
    tmp.replace(dest)
    try:
        dest.chmod(0o444)
    except OSError:
        pass
    return dest


def _temperature_record(meta: dict[str, Any]) -> dict[str, Any]:
    grid = meta["model"]["temperature_parameter_grid_C"]
    if grid:
        lo, hi = min(grid), max(grid)
        return {
            "declared_parameter_grid_C": grid,
            "declared_min_C": lo,
            "declared_max_C": hi,
            "basis": "LLNL_AQUEOUS_MODEL_PARAMETERS -temperatures grid",
            "engine_enforced": False,
            "probe_plan_C": [25, 120, 200, 300, 320],
            "supported_probe_C": [t for t in (25, 120, 200, 300) if lo <= t <= hi],
            "extrapolated_probe_C": [320],
            "validated_C": None,
            "note": ("PHREEQC does not enforce a temperature range; probes above the "
                     "declared grid are reported as EXTRAPOLATED."),
        }
    return {
        "declared_parameter_grid_C": None,
        "declared_min_C": None,
        "declared_max_C": None,
        "basis": ("No -temperatures grid; the 0-300 C analytical-expression convention "
                  "is assumed for the comparison and flagged as an assumption."),
        "assumed_model_range_C": [0, 300],
        "engine_enforced": False,
        "probe_plan_C": [25, 120, 200, 300, 320],
        "supported_probe_C": [25, 120, 200, 300],
        "extrapolated_probe_C": [320],
        "validated_C": None,
        "note": ("Assumed 0-300 C model range, not a declared per-species range; "
                 "300 C is at the limit and 320 C is EXTRAPOLATED."),
    }


def _pressure_record(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": meta["pressure"]["pressure_dependence_model"],
        "molar_volume_entries": meta["pressure"]["molar_volume_entries"],
        "critical_constant_entries": meta["pressure"]["critical_constant_entries"],
        "probe_plan_atm": [1, 100, 300],
        "validated_atm": None,
        "note": ("Pressure dependence exists only where -Vm / critical constants are "
                 "parameterised; no measured high-pressure benchmark was run in v1.8.1."),
    }


def _short_species(meta: dict[str, Any], element: str) -> list[str]:
    return sorted(meta["species_by_element"].get(element, []))


def build_record(spec: dict[str, Any], src: Path, meta: dict[str, Any],
                 asset: Path) -> dict[str, Any]:
    elements = meta["elements"]
    major_presence = {el: el in elements for el in
                      ("Sr", "Ca", "Mg", "Fe", "S", "Si", "Al", "Na", "Cl")}
    ree_presence = {el: el in elements for el in
                    ("La", "Ce", "Nd", "Sm", "Gd", "Yb", "Lu", "Y")}
    phases = meta["phase_names"]
    targets = meta["target_phases"]
    return {
        "schema": "ctpro-v181-database-registry/1.0",
        "database_id": spec["database_id"],
        "display_name": spec["display_name"],
        "short_label": spec["short_label"],
        "filename": spec["filename"],
        "purpose": spec["purpose"],
        "purpose_zh": spec["purpose_zh"],
        "source_path": str(src.resolve()),
        "source_sha256": meta["sha256"],
        "sha256": meta["sha256"],
        "asset_path": str(asset.resolve()),
        "size_bytes": meta["size_bytes"],
        "file_version": meta["file_version"],
        "model_type": meta["model"]["aqueous_activity_model"],
        "aqueous_activity_model": meta["model"]["aqueous_activity_model"],
        "model_flags": {
            "pitzer_block": meta["model"]["has_pitzer_block"],
            "sit_block": meta["model"]["has_sit_block"],
            "llnl_bdot": meta["model"]["has_llnl_aqueous_model_parameters"],
        },
        "temperature_range": _temperature_record(meta),
        "pressure_parameters": _pressure_record(meta),
        "supported_elements": elements,
        "element_count": len(elements),
        "major_elements": major_presence,
        "ree_elements": ree_presence,
        "supported_aqueous_species": sorted(s["name"] for s in meta["species"]),
        "supported_aqueous_species_count": meta["species_count"],
        "supported_mineral_phases": phases,
        "supported_mineral_phases_count": meta["phase_count"],
        "key_phase_logK_25C": {
            name: (targets[name]["log_k_25C"] if targets[name]["present"] else None)
            for name in PHASE_TARGETS
        },
        "key_phase_present": {name: bool(targets[name]["present"]) for name in PHASE_TARGETS},
        "ree_species_preview": {
            el: _short_species(meta, el)[:24] for el in
            ("La", "Ce", "Nd", "Sm", "Gd", "Yb", "Lu", "Y")
        },
        "known_limitations": list(spec["limitations"]),
        "known_limitations_zh": list(spec.get("limitations_zh") or []),
        "validation_status": {
            "registration": "REGISTERED_READ_ONLY",
            "engine_load": "NOT_RUN",
            "species_availability": "STATIC_PARSE_ONLY",
            "thermodynamic_applicability": "NOT_VALIDATED",
            "scientific_reaction_transport": "NOT_VALIDATED",
        },
        "provenance": {
            "distribution": "PHREEQC 3.8.6-17100 (USGS, public domain)",
            "distribution_root": str(src.parent.parent),
            "read_only_original": True,
            "copied_to_asset_store": True,
            "registered_utc": utc_now(),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db-dir", default=str(DEFAULT_DB_DIR))
    args = ap.parse_args()
    db_dir = Path(args.db_dir)
    ASSETS.mkdir(parents=True, exist_ok=True)
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for spec in DATABASES:
        src = db_dir / spec["filename"]
        if not src.is_file():
            raise SystemExit(f"database missing: {src}")
        sha_before = sha256_file(src)
        stat_before = src.stat()
        meta = database_meta(src)
        if meta["sha256"] != sha_before:
            raise SystemExit(f"source changed while hashing: {src}")
        asset = _copy_asset(src, sha_before, spec["database_id"])
        sha_after = sha256_file(src)
        if sha_after != sha_before or src.stat().st_mtime != stat_before.st_mtime:
            raise SystemExit(f"source database was modified: {src}")
        record = build_record(spec, src, meta, asset)
        record["source_unchanged"] = True
        record["asset_sha256"] = sha256_file(asset)
        records.append(record)
        sources.append({
            "database_id": spec["database_id"],
            "filename": spec["filename"],
            "source_path": str(src.resolve()),
            "source_sha256": sha_before,
            "source_size_bytes": stat_before.st_size,
            "source_mtime_utc": dt.datetime.fromtimestamp(
                stat_before.st_mtime, dt.timezone.utc).replace(microsecond=0).isoformat(),
            "copy_sha256": record["asset_sha256"],
            "read_only_chmod_0444": True,
        })
        manifest = {
            "schema": "ctpro-v181-database-asset/1.0",
            "database_id": spec["database_id"],
            "source_path": str(src.resolve()),
            "source_sha256": sha_before,
            "copied_filename": asset.name,
            "copied_sha256": record["asset_sha256"],
            "copied_size_bytes": asset.stat().st_size,
            "read_only": True,
            "note": "Original is never edited; this is a read-only content-addressed copy.",
        }
        (asset.parent / "ASSET_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"registered {spec['database_id']:<18} elements={meta['element_count']:<3} "
              f"species={meta['species_count']:<5} phases={meta['phase_count']:<5} sha={sha_before[:12]}")

    registry = {
        "schema": "ctpro-v181-database-registry/1.0",
        "version": "1.8.1",
        "created_utc": utc_now(),
        "database_dir": str(db_dir.resolve()),
        "database_count": len(records),
        "databases": records,
        "rules": [
            "Each database is an independent, optional scenario.",
            "Species and reaction constants from different databases are never merged.",
            "A missing element or phase is NOT_SUPPORTED; it is never added or substituted.",
            "Engine load success is recorded separately from scientific applicability.",
        ],
    }
    (REGISTRY_DIR / "database_registry_v1_8_1.json").write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (REGISTRY_DIR / "database_sources_v1_8_1.json").write_text(
        json.dumps({"schema": "ctpro-v181-database-sources/1.0",
                    "created_utc": utc_now(),
                    "distribution_root": str(db_dir.parent.resolve()),
                    "sources": sources},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"registry: {REGISTRY_DIR / 'database_registry_v1_8_1.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
