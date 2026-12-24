"""Analysis Studio engine: arbitrary variables, arbitrary fields, real arithmetic.

Every operation works on whatever variables the result files actually contain
(via the dynamic registry); nothing here names 55R, pH-only or a fixed plot set.
Spatial comparisons refuse mismatched native grids instead of silently
interpolating.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import Catalog
from .fields import (
    FieldReader, FieldSetInfo, difference, inspect_field_set, inspect_zip_member,
    probe, region_mask, slice2d, stats,
)
from .variables import ATOMIC_WEIGHT

MAX_SCATTER_POINTS = 20000


@dataclass
class AnalysisResult:
    kind: str
    title: str
    unit: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    table: list[dict[str, Any]] = field(default_factory=list)
    arrays: dict[str, Any] = field(default_factory=dict)
    xlabel: str = ""
    ylabel: str = ""
    provenance: list[str] = field(default_factory=list)
    note: str = ""
    warning: str = ""


# --------------------------------------------------------------------- helpers
def field_set_row(catalog: Catalog, field_set_id: str) -> dict[str, Any]:
    row = catalog.get_field_set(field_set_id)
    if not row:
        raise KeyError(f"field set {field_set_id} not found")
    return dict(row)


def variable_rows(catalog: Catalog, field_set_id: str) -> list[dict[str, Any]]:
    rows = _ensure_variables(catalog, field_set_id)
    result = []
    for row in rows:
        item = dict(row)
        item["components"] = json.loads(item.pop("components_json", "[]") or "[]")
        item["shape"] = json.loads(item.pop("shape_json", "null") or "null")
        result.append(item)
    return result


def _ensure_variables(catalog: Catalog, field_set_id: str):
    """Register variables on demand for field sets imported lazily/large runs."""
    existing = catalog.variables(field_set_id)
    if existing:
        return existing
    row = catalog.get_field_set(field_set_id)
    if not row or str(row.get("format")) == "raw":
        return existing
    path = str(row.get("path") or "")
    stage = str(row.get("stage") or "")
    time_s = row.get("time_s")
    try:
        if "::" in path:
            archive, member = path.split("::", 1)
            info = inspect_zip_member(archive, member, stage=stage, time_s=time_s)
        else:
            info = inspect_field_set(path, stage=stage, time_s=time_s, deep=False)
    except Exception:  # noqa: BLE001
        return existing
    if not info.keys:
        return existing
    for descriptor in info.descriptors()[:800]:
        descriptor.field_set_id = field_set_id
        catalog.upsert_variable(descriptor, run_id=str(row.get("run_id") or ""))
    return catalog.variables(field_set_id)


def reader_for(catalog: Catalog, field_set_id: str) -> FieldReader:
    row = field_set_row(catalog, field_set_id)
    path = str(row.get("path") or "")
    stage = str(row.get("stage") or "")
    time_s = row.get("time_s")
    if str(row.get("format")) == "raw":
        meta = json.loads(row.get("meta_json") or "{}")
        shape = tuple(json.loads(row.get("shape_json") or "null") or ())
        arrays = meta.get("arrays") or {}
        info = FieldSetInfo(
            path=path, format="raw", shape=shape or None,
            origin=tuple(json.loads(row.get("origin_json") or "null") or ()) or None,
            spacing=tuple(json.loads(row.get("spacing_json") or "null") or ()) or None,
            keys=list(arrays.keys()),
            ncomp={key: 1 for key in arrays},
            array_shapes={key: tuple(shape) for key in arrays},
            stage=stage, time_s=time_s,
            container=str(meta.get("container") or path.split("::")[0]),
            raw_arrays=arrays, direction=meta.get("direction"), error="",
        )
        return FieldReader(path, info)
    meta = json.loads(row.get("meta_json") or "{}")
    if meta.get("npz_views"):
        if meta.get("gem_checkpoint"):
            from .gem_fields import registered
            registered(catalog,row["run_id"],field_set_id)
        if meta.get("accepted_checkpoint"):
            from .accepted_fields import digest
            if not Path(path).is_file() or digest(Path(path)) != meta.get("sha256"):
                raise ValueError("接受态场文件缺失或校验失败，请刷新已发布结果")
        shape = tuple(json.loads(row["shape_json"]))
        info = FieldSetInfo(path=path, format="npz", shape=shape,
                            origin=tuple(json.loads(row["origin_json"])),
                            spacing=tuple(json.loads(row["spacing_json"])),
                            keys=list(meta["npz_views"]), stage=stage, time_s=time_s,
                            direction=meta["direction"], npz_views=meta["npz_views"],
                            origin_evidence="已发布反应格首格中心",
                            spacing_evidence="已发布反应格实测轴长对应的格距")
        return FieldReader(path, info)
    if "::" in path:
        archive, member = path.split("::", 1)
        info = inspect_zip_member(archive, member, stage=stage, time_s=time_s, deep=False)
    else:
        info = inspect_field_set(path, stage=stage, time_s=time_s, deep=False)
    return FieldReader(info.path, info)


def _weights(reader: FieldReader) -> np.ndarray | None:
    try:
        if "bulk_m3" in reader.info.keys:
            return reader.raw("bulk_m3")
        if "porosity" in reader.info.keys:
            return reader.values("effective_water_capacity_m3")
    except Exception:  # noqa: BLE001
        return None
    return None


def _provenance(row: dict[str, Any]) -> list[str]:
    bits = [f"运行 {row.get('run_id')}", f"场文件 {Path(str(row.get('path'))).name}"]
    meta = json.loads(row.get("meta_json") or "{}")
    if meta.get("accepted_checkpoint"):
        bits.extend((f"接受提交 {meta['accepted_checkpoint']}", f"原生清单 SHA-256 {meta['manifest_sha256']}",
                     f"数据库 SHA-256 {meta['database_sha256']}", f"空间场 SHA-256 {meta['sha256']}"))
    elif meta.get("stage_start"):
        bits.extend((f"阶段起点 {meta['stage_start']}", f"阶段终点 {meta['stage_end']}",
                     f"数据库 SHA-256 {meta['database_sha256']}", f"空间场 SHA-256 {meta['sha256']}",
                     f"分析清单 SHA-256 {meta['analysis_sha256']}"))
    elif meta.get("transport_parent"):
        bits.extend((f"输运父态 {meta['transport_parent']}", f"输运收据 SHA-256 {meta['receipt_sha256']}",
                     f"父态数据库 SHA-256 {meta['database_sha256']}", f"空间场 SHA-256 {meta['sha256']}"))
    if row.get("stage"):
        bits.append(f"阶段 {row['stage']}")
    if row.get("time_s") is not None:
        bits.append(f"时间 {float(row['time_s']):.0f} s")
    spacing = json.loads(row.get("spacing_json") or "null")
    if spacing:
        bits.append("原生网格步长 " + " × ".join(f"{v:.3g}" for v in spacing) + " m")
    return bits


# ------------------------------------------------------------------ operations
def whole_rock(catalog: Catalog, field_set_id: str, key: str) -> AnalysisResult:
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    values = reader.values(key)
    weights = _weights(reader)
    summary = stats(values, weights=weights)
    flat = np.asarray(values, dtype=float).ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size > MAX_SCATTER_POINTS:
        finite = finite[np.random.default_rng(7).choice(
            finite.size, MAX_SCATTER_POINTS, replace=False)]
    counts, edges = np.histogram(finite, bins=_histogram_bins(finite)) if finite.size else (
        np.array([]), np.array([]))
    unit = _unit_of(catalog, field_set_id, key)
    result = AnalysisResult(
        kind="histogram", title=f"全岩统计 · {_label_of(catalog, field_set_id, key)}",
        unit=unit, summary=summary,
        arrays={"values": finite, "counts": counts, "edges": edges},
        xlabel=f"{_label_of(catalog, field_set_id, key)} [{unit}]" if unit else _label_of(catalog, field_set_id, key),
        ylabel="单元数", provenance=_provenance(row),
        note="统计基于原生单元，不插值到更高分辨率。" if weights is not None else
             "该结果未提供单元体积，按单元等权统计。",
    )
    return result


def region_stats(catalog: Catalog, field_set_id: str, key: str, roi: dict[str, int]) -> AnalysisResult:
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    values = reader.values(key)
    mask = region_mask(values.shape, **roi)
    weights = _weights(reader)
    summary = stats(values, mask=mask, weights=weights)
    summary["region_cells"] = int(mask.sum())
    unit = _unit_of(catalog, field_set_id, key)
    return AnalysisResult(
        kind="stats", title=f"分区统计 · {_label_of(catalog, field_set_id, key)}",
        unit=unit, summary=summary,
        table=[{"指标": k, "数值": v} for k, v in summary.items()],
        provenance=_provenance(row) + [f"ROI {roi}"],
    )


def point_probe(catalog: Catalog, field_set_id: str, key: str,
                i: int, j: int, k: int) -> AnalysisResult:
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    values = reader.values(key)
    value = probe(values, i, j, k)
    unit = _unit_of(catalog, field_set_id, key)
    return AnalysisResult(
        kind="stats", title=f"单格点分析 · {_label_of(catalog, field_set_id, key)}",
        unit=unit, summary={"i": i, "j": j, "k": k, "value": value},
        table=[{"指标": "i", "数值": i}, {"指标": "j", "数值": j},
               {"指标": "k", "数值": k}, {"指标": "值", "数值": value}],
        provenance=_provenance(row),
    )


def time_series(catalog: Catalog, field_set_ids: list[str], key: str,
                reducer: str = "mean") -> AnalysisResult:
    rows = [field_set_row(catalog, fid) for fid in field_set_ids]
    rows.sort(key=lambda row: (row.get("time_s") is None,
                               float(row.get("time_s") or 0.0),
                               row.get("stage") or ""))
    points: list[dict[str, Any]] = []
    unit = ""
    for index, row in enumerate(rows):
        reader = reader_for(catalog, row["id"])
        try:
            values = reader.values(key)
        except KeyError:
            continue
        unit = _unit_of(catalog, row["id"], key) or unit
        weights = _weights(reader)
        summary = stats(values, weights=weights)
        value = summary.get(reducer)
        if value is None:
            value = summary.get("mean")
        time_s = row.get("time_s")
        points.append({
            "index": index, "stage": row.get("stage") or "",
            "time_s": time_s,
            "time_label": _time_label(time_s, index),
            "value": value, "run_id": row.get("run_id"), "field_set": row["id"],
            "min": summary.get("min"), "max": summary.get("max"),
            "median": summary.get("median"),
        })
    return AnalysisResult(
        kind="line", title=f"时间序列 · {key}", unit=unit,
        table=points, arrays={"x": [p["time_label"] for p in points],
                              "y": [p["value"] for p in points],
                              "time": [p["time_s"] for p in points]},
        xlabel="时间 / 阶段", ylabel=f"{key} [{unit}]" if unit else key,
        summary={"points": len(points), "reducer": reducer},
        provenance=[f"共 {len(points)} 个时间节点（原生快照，无重新求解）"],
    )


def compare_series(catalog: Catalog, field_sets_a: list[str],
                   field_sets_b: list[str], key: str,
                   reducer: str = "mean") -> AnalysisResult:
    """Compare the time evolution of one variable between two scenarios."""
    series_a = time_series(catalog, field_sets_a, key, reducer)
    series_b = time_series(catalog, field_sets_b, key, reducer)
    table: list[dict[str, Any]] = []
    for row in series_a.table:
        table.append({"情景": "A", **row})
    for row in series_b.table:
        table.append({"情景": "B", **row})
    unit = series_a.unit or series_b.unit
    return AnalysisResult(
        kind="multiline", title=f"情景时间序列对比 · {key}", unit=unit,
        table=table,
        arrays={
            "a_x": series_a.arrays.get("x", []), "a_y": series_a.arrays.get("y", []),
            "b_x": series_b.arrays.get("x", []), "b_y": series_b.arrays.get("y", []),
            "a_time": [row.get("time_s") for row in series_a.table],
            "b_time": [row.get("time_s") for row in series_b.table],
        },
        summary={"a_points": len(series_a.table), "b_points": len(series_b.table),
                 "reducer": reducer},
        xlabel="时间 / 阶段", ylabel=f"{key} [{unit}]" if unit else key,
        provenance=["A：" + "；".join(series_a.provenance[:1]),
                    "B：" + "；".join(series_b.provenance[:1])],
        note="两条曲线分别来自各自的原生快照序列，未重新求解、未插值。",
    )


def compare(catalog: Catalog, field_set_a: str, field_set_b: str, key: str) -> AnalysisResult:
    row_a = field_set_row(catalog, field_set_a)
    row_b = field_set_row(catalog, field_set_b)
    reader_a = reader_for(catalog, field_set_a)
    reader_b = reader_for(catalog, field_set_b)
    a = reader_a.values(key)
    b = reader_b.values(key)
    diff = difference(a, b)
    summary = stats(diff)
    summary["shape"] = list(diff.shape)
    mid = [shape // 2 for shape in diff.shape[:3]]
    mid_map = diff[:, :, mid[2]] if diff.ndim == 3 else diff[..., 0][:, :, mid[2]]
    unit = _unit_of(catalog, field_set_a, key)
    return AnalysisResult(
        kind="heatmap", title=f"空间差值 · {key}",
        unit=unit, summary=summary,
        arrays={"diff": diff, "map": mid_map, "shape": list(diff.shape)},
        xlabel="x 单元", ylabel="y 单元",
        provenance=_provenance(row_a) + ["对比 →"] + _provenance(row_b),
        note="差值为 A − B，基于相同原生分辨率逐单元计算。",
    )


def cross_plot(catalog: Catalog, field_set_id: str, key_x: str, key_y: str,
               key_color: str = "") -> AnalysisResult:
    """Multi-variable cross plot: x, y and an optional colour variable."""
    reader = reader_for(catalog, field_set_id)
    x = np.asarray(reader.values(key_x), dtype=float).ravel()
    y = np.asarray(reader.values(key_y), dtype=float).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    color = None
    if key_color:
        color = np.asarray(reader.values(key_color), dtype=float).ravel()
        mask &= np.isfinite(color)
    x, y = x[mask], y[mask]
    if color is not None:
        color = color[mask]
    if x.size > MAX_SCATTER_POINTS:
        sample = np.random.default_rng(13).choice(x.size, MAX_SCATTER_POINTS, replace=False)
        x, y = x[sample], y[sample]
        if color is not None:
            color = color[sample]
    rho = float(np.corrcoef(x, y)[0, 1]) if x.size > 2 and np.std(x) and np.std(y) else float("nan")
    summary = {"pearson_r": rho, "samples": int(x.size)}
    if color is not None and color.size > 2 and np.std(color):
        summary["r_x_color"] = float(np.corrcoef(x, color)[0, 1])
        summary["r_y_color"] = float(np.corrcoef(y, color)[0, 1])
    colors = {}
    if key_color:
        for row in variable_rows(catalog, field_set_id):
            if row["key"] == key_color:
                colors = {"unit": row.get("unit") or "", "label": row.get("title") or key_color}
                break
    return AnalysisResult(
        kind="scatter_color", title=f"多变量交叉图 · {key_x} × {key_y}",
        arrays={"x": x, "y": y, "c": color if color is not None else x,
                "color_label": colors.get("label", key_color),
                "color_unit": colors.get("unit", "")},
        summary=summary,
        xlabel=_label_of(catalog, field_set_id, key_x),
        ylabel=_label_of(catalog, field_set_id, key_y),
        provenance=_provenance(field_set_row(catalog, field_set_id)),
        note="第三变量仅用于着色；颜色不改变 x/y 统计。",
    )


def correlation(catalog: Catalog, field_set_id: str, key_a: str,
                key_b: str) -> AnalysisResult:
    reader = reader_for(catalog, field_set_id)
    a = np.asarray(reader.values(key_a), dtype=float).ravel()
    b = np.asarray(reader.values(key_b), dtype=float).ravel()
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size > MAX_SCATTER_POINTS:
        sample = np.random.default_rng(11).choice(a.size, MAX_SCATTER_POINTS, replace=False)
        a, b = a[sample], b[sample]
    coefficient = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 and np.std(a) and np.std(b) else float("nan")
    return AnalysisResult(
        kind="scatter", title=f"变量相关性 · {key_a} vs {key_b}",
        arrays={"x": a, "y": b, "rho": coefficient},
        summary={"pearson_r": coefficient, "samples": int(a.size)},
        xlabel=key_a, ylabel=key_b,
        provenance=_provenance(field_set_row(catalog, field_set_id)),
    )


def mineral_budget(catalog: Catalog, field_set_id: str,
                   per_volume: bool = True) -> AnalysisResult:
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    rows: list[dict[str, Any]] = []
    volumes = None
    if per_volume and "bulk_m3" in reader.info.keys:
        volumes = reader.raw("bulk_m3")
    for base in ("minerals_mol", "stock_mol"):
        if base not in reader.info.keys:
            continue
        array = reader.values(base)
        components = reader.info.components.get(base) or [
            f"{base}[{i}]" for i in range(array.shape[-1])]
        for index, name in enumerate(components):
            values = array[..., index]
            total_mol = float(np.nansum(values * volumes)) if volumes is not None else float(np.nansum(values))
            rows.append({"矿物相": name, "总量_mol": total_mol,
                         "单元均值_mol": float(np.nanmean(values)),
                         "最大_mol": float(np.nanmax(values))})
        break
    if not rows:
        for item in variable_rows(catalog, field_set_id):
            if item["key"].startswith("mineral_") and item["key"].endswith("_mol"):
                values = reader.values(item["key"])
                total = float(np.nansum(values * volumes)) if volumes is not None else float(np.nansum(values))
                rows.append({"矿物相": item.get("title") or item["key"], "总量_mol": total,
                             "单元均值_mol": float(np.nanmean(values)),
                             "最大_mol": float(np.nanmax(values))})
    rows.sort(key=lambda item: item["总量_mol"], reverse=True)
    return AnalysisResult(
        kind="bar", title="矿物预算", unit="mol", table=rows,
        arrays={"labels": [r["矿物相"] for r in rows],
                "values": [r["总量_mol"] for r in rows]},
        xlabel="矿物相", ylabel="积分总量 [mol]",
        summary={"minerals": len(rows), "volume_weighted": volumes is not None},
        provenance=_provenance(row),
        note="体积加权积分" if volumes is not None else "未提供体积数组，按单元数积分",
    )


def element_budget(catalog: Catalog, field_set_id: str) -> AnalysisResult:
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    totals: dict[str, float] = {}
    for base, prefix, label in (
            ("dissolved_element_mol", "dissolved_element_", "溶解"),
            ("solid_element_mol", "solid_element_", "固相"),
            ("gas_element_mol", "gas_element_", "气相")):
        if base in reader.info.keys:
            array = reader.values(base)
            comps = reader.info.components.get(base) or [
                f"E{i}" for i in range(array.shape[-1])]
            for index, name in enumerate(comps):
                totals[f"{name}·{label}"] = float(np.nansum(array[..., index]))
            continue
        for key in reader.info.keys:
            if key.startswith(prefix) and key.endswith("_mol"):
                element = key[len(prefix):-len("_mol")]
                totals[f"{element}·{label}"] = float(
                    np.nansum(np.asarray(reader.values(key))))
    rows = [{"元素/相": key, "总量_mol": value,
             "质量_g": value * ATOMIC_WEIGHT.get(key.split("·")[0], 0.0)}
            for key, value in sorted(totals.items(), key=lambda kv: kv[1], reverse=True)]
    return AnalysisResult(
        kind="bar", title="元素收支", unit="mol", table=rows,
        arrays={"labels": [r["元素/相"] for r in rows], "values": [r["总量_mol"] for r in rows]},
        xlabel="元素 / 相", ylabel="总量 [mol]",
        summary={"entries": len(rows)},
        provenance=_provenance(row),
    )


def slice_map(catalog: Catalog, field_set_id: str, key: str, axis: str,
              index: int) -> AnalysisResult:
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    values = reader.values(key)
    plane = slice2d(values, axis, index)
    if plane.ndim != 2:
        raise ValueError("所选变量不是标量空间场")
    unit = _unit_of(catalog, field_set_id, key)
    return AnalysisResult(
        kind="heatmap", title=f"剖切 {axis.upper()}={index} · {_label_of(catalog, field_set_id, key)}",
        unit=unit, arrays={"map": plane, "view_minus_x": axis == "x"}, summary=stats(plane),
        xlabel="y 单元（从 −x 看向 +x）" if axis == "x" else "x 单元",
        ylabel="y 单元" if axis == "z" else "z 单元", provenance=_provenance(row) + [f"剖切轴 {axis.upper()} 索引 {index}"],
    )


# ----------------------------------------------------------------------- plots
def build_figure(result: AnalysisResult):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    families = {font.name for font in font_manager.fontManager.ttflist}
    preferred = [name for name in ("Droid Sans Fallback", "Noto Sans CJK SC",
                                   "WenQuanYi Zen Hei", "DejaVu Sans")
                 if name in families]
    if preferred:
        # matplotlib supports cascading fallback when the family list is given
        plt.rcParams["font.family"] = preferred + ["DejaVu Sans"]
        plt.rcParams["font.sans-serif"] = preferred + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    figure = plt.Figure(figsize=(7.2, 4.6), dpi=100, tight_layout=True)
    axes = figure.add_subplot(111)
    kind = result.kind
    if kind == "histogram":
        edges = np.asarray(result.arrays.get("edges", []))
        counts = np.asarray(result.arrays.get("counts", []))
        if edges.size and counts.size:
            axes.stairs(counts, edges, fill=True, color="#2b6cb0", alpha=0.85)
            mean = result.summary.get("mean")
            if mean is not None:
                axes.axvline(mean, color="#c53030", linestyle="--", linewidth=1.2,
                             label=f"均值 {mean:.4g}")
                axes.legend(fontsize=8, framealpha=0.85, loc="upper right")
    elif kind == "line":
        x = result.arrays.get("x", [])
        y = result.arrays.get("y", [])
        times = result.arrays.get("time")
        if times and len(times) == len(y) and all(v is not None for v in times):
            axes.plot([float(v) / 31557600.0 for v in times], y,
                      marker="o", color="#2b6cb0")
            axes.set_xlabel("时间 (yr)")
        else:
            try:
                numeric = [float(v) for v in x]
            except (TypeError, ValueError):
                numeric = None
            if numeric and len(numeric) == len(y):
                axes.plot(numeric, y, marker="o", color="#2b6cb0")
                axes.set_xlabel(result.xlabel or "位置")
            else:
                axes.plot(range(len(x)), y, marker="o", color="#2b6cb0")
                axes.set_xticks(range(len(x)))
                axes.set_xticklabels(x, rotation=30, ha="right", fontsize=8)
        axes.grid(alpha=0.25)
    elif kind == "heatmap":
        mapping = np.asarray(result.arrays.get("map", []))
        if mapping.size:
            image = axes.imshow(mapping.T, origin="lower", aspect="auto", cmap="viridis")
            if result.arrays.get("view_minus_x"):
                axes.invert_xaxis()
            figure.colorbar(image, ax=axes, shrink=0.85,
                            label=result.unit or "value")
    elif kind == "multiline":
        a_time = result.arrays.get("a_time") or []
        b_time = result.arrays.get("b_time") or []
        a_y = result.arrays.get("a_y", [])
        b_y = result.arrays.get("b_y", [])
        numeric = (len(a_time) == len(a_y) and len(b_time) == len(b_y)
                   and all(value is not None for value in a_time + b_time))
        if numeric:
            axes.plot([float(v) / 31557600.0 for v in a_time], a_y,
                      marker="o", color="#2b6cb0", label="情景 A")
            axes.plot([float(v) / 31557600.0 for v in b_time], b_y,
                      marker="s", color="#c05621", label="情景 B")
            axes.set_xlabel("时间 (yr)")
        else:
            a_x = result.arrays.get("a_x", [])
            b_x = result.arrays.get("b_x", [])
            axes.plot(range(len(a_x)), a_y, marker="o", color="#2b6cb0", label="情景 A")
            axes.plot(range(len(b_x)), b_y, marker="s", color="#c05621", label="情景 B")
            labels = list(a_x) + [label for label in b_x if label not in a_x]
            axes.set_xticks(range(len(labels)))
            axes.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        axes.legend(fontsize=8)
        axes.grid(alpha=0.25)
    elif kind == "scatter":
        x = np.asarray(result.arrays.get("x", []))
        y = np.asarray(result.arrays.get("y", []))
        if x.size:
            axes.scatter(x, y, s=5, alpha=0.35, color="#2f855a")
            axes.set_xlabel(result.xlabel)
            axes.set_ylabel(result.ylabel)
    elif kind == "scatter_color":
        x = np.asarray(result.arrays.get("x", []))
        y = np.asarray(result.arrays.get("y", []))
        c = np.asarray(result.arrays.get("c", []))
        if x.size:
            points = axes.scatter(x, y, c=c, s=6, alpha=0.55, cmap="viridis")
            label = result.arrays.get("color_label") or "colour"
            unit = result.arrays.get("color_unit") or ""
            figure.colorbar(points, ax=axes, shrink=0.85,
                            label=f"{label} [{unit}]" if unit else label)
    elif kind == "bar":
        labels = result.arrays.get("labels", [])
        values = result.arrays.get("values", [])
        if labels:
            axes.barh(range(len(labels)), values, color="#4a5568")
            axes.set_yticks(range(len(labels)))
            axes.set_yticklabels(labels, fontsize=8)
            axes.invert_yaxis()
            axes.grid(axis="x", alpha=0.25)
    else:
        axes.axis("off")
        text = "\n".join(f"{k}: {v}" for k, v in result.summary.items())
        axes.text(0.02, 0.98, text, va="top", fontsize=9)
    axes.set_title(result.title, fontsize=10, loc="left")
    if kind not in ("scatter", "scatter_color", "stats"):
        axes.set_xlabel(result.xlabel)
        axes.set_ylabel(result.ylabel)
    return figure


# ------------------------------------------------------------------------ export
def export_csv(result: AnalysisResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["analysis", result.title])
        writer.writerow(["unit", result.unit])
        writer.writerow(["summary", json.dumps(result.summary, ensure_ascii=False)])
        writer.writerow([])
        if result.table:
            headers = list(result.table[0].keys())
            writer.writerow(headers)
            for row in result.table:
                writer.writerow([row.get(header) for header in headers])
        elif result.kind == "histogram":
            writer.writerow(["bin_left", "bin_right", "count"])
            edges = result.arrays.get("edges", [])
            counts = result.arrays.get("counts", [])
            for index, count in enumerate(counts):
                writer.writerow([edges[index], edges[index + 1], count])
        elif result.kind in ("line", "scatter"):
            xs = result.arrays.get("x", [])
            ys = result.arrays.get("y", [])
            colors = result.arrays.get("c")
            writer.writerow(["x", "y"] + (["c"] if colors else []))
            for index, (xv, yv) in enumerate(zip(xs, ys)):
                row = [xv, yv]
                if colors:
                    row.append(colors[index])
                writer.writerow(row)
    return path


def export_json(result: AnalysisResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "frreact.analysis-result/1",
        "title": result.title, "kind": result.kind, "unit": result.unit,
        "summary": result.summary, "table": result.table,
        "xlabel": result.xlabel, "ylabel": result.ylabel,
        "arrays": {key: value for key, value in result.arrays.items()},
        "provenance": result.provenance, "note": result.note, "warning": result.warning,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


MAX_VTI_POINTS = 2_000_000


def export_vti(catalog: Catalog, field_set_id: str, key: str,
               path: str | Path) -> Path:
    """Write one registered variable as a standard ASCII VTK ImageData file."""
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    values = np.asarray(reader.values(key), dtype=float)
    while values.ndim > 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 3:
        raise ValueError("该变量不是三维空间场，无法导出 VTI")
    nx, ny, nz = values.shape
    if nx * ny * nz > MAX_VTI_POINTS:
        raise ValueError(f"场规模 {nx}×{ny}×{nz} 超过 VTI 导出上限 {MAX_VTI_POINTS}；"
                         "请使用原生文件或导出子区域")
    info = reader.info
    spacing = list(info.spacing) if info.spacing else [1.0, 1.0, 1.0]
    origin = list(info.origin) if info.origin else [0.0, 0.0, 0.0]
    # Readers expose XYZ regardless of native storage. VTK orders X fastest.
    from xml.etree import ElementTree as ET
    direction = np.eye(3) if info.direction is None else np.asarray(info.direction).reshape(3, 3)
    extent = f"0 {nx-1} 0 {ny-1} 0 {nz-1}"
    def vector(x):
        return " ".join(f"{v:.17g}" for v in x)
    root = ET.Element("VTKFile", type="ImageData", version="1.0", byte_order="LittleEndian")
    image = ET.SubElement(root, "ImageData", WholeExtent=extent, Spacing=vector(spacing),
                          Origin=vector(origin), Direction=vector(direction.ravel()))
    metadata = ET.SubElement(image, "FieldData")
    for name, text in (("label", _label_of(catalog, field_set_id, key)),
                       ("unit", _unit_of(catalog, field_set_id, key)),
                       ("source", f"{row.get('path','')}::{key}")):
        entry = ET.SubElement(metadata, "Array", type="String", Name=name, NumberOfTuples="1", format="ascii")
        entry.text = " ".join(map(str, str(text).encode("utf-8"))) + " 0"
    piece = ET.SubElement(image, "Piece", Extent=extent)
    points = ET.SubElement(piece, "PointData", Scalars=key)
    field = ET.SubElement(points, "DataArray", type="Float64", Name=key, NumberOfComponents="1", format="ascii")
    field.text = vector(values.ravel(order="F"))
    ET.SubElement(piece, "CellData")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def export_json(result: AnalysisResult, path: str | Path) -> Path:
    path = Path(path)
    payload = {
        "kind": result.kind, "title": result.title, "unit": result.unit,
        "summary": result.summary, "table": result.table,
        "provenance": result.provenance, "note": result.note,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ----------------------------------------------------------------------- utils
def _unit_of(catalog: Catalog, field_set_id: str, key: str) -> str:
    for item in variable_rows(catalog, field_set_id):
        if item["key"] == key:
            return str(item.get("unit") or "")
    return ""


def _label_of(catalog: Catalog, field_set_id: str, key: str) -> str:
    for item in variable_rows(catalog, field_set_id):
        if item["key"] == key:
            return str(item.get("title") or item.get("label") or key)
    return key


def _histogram_bins(values: np.ndarray) -> int | np.ndarray:
    """Freedman–Diaconis style binning, bounded for very narrow ranges."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 1
    low, high = float(finite.min()), float(finite.max())
    if low == high:
        if low - .5 < high + .5:
            return 1
        # At large magnitudes NumPy's default half-unit expansion can round away.
        return np.array([np.nextafter(low, -np.inf), low]) if low > 0 else np.array([low, np.nextafter(low, np.inf)])
    q75, q25 = np.percentile(finite, [75, 25])
    width = 2 * (q75 - q25) / np.cbrt(finite.size)
    if width <= 0:
        width = (high - low) / 24 or 1e-12
    count = int(np.clip((high-low)/width, 8, 60)) if np.isfinite(high-low) else 8
    fractions = np.linspace(0., 1., count+1)
    # Collapse duplicate edges when the data span only a few representable floats.
    return np.unique((1.-fractions)*low + fractions*high)


def _time_label(time_s: Any, index: int) -> str:
    if time_s in (None, ""):
        return f"t{index}"
    seconds = float(time_s)
    years = seconds / 31557600.0
    if years >= 1:
        return f"{years:.0f} yr"
    if seconds >= 86400:
        return f"{seconds / 86400:.1f} d"
    return f"{seconds:.0f} s"


# ---------------------------------------------------------------- generic menus
def _axis_profile(values, axis: str):
    array = np.asarray(values, dtype=float)
    while array.ndim > 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim not in (3, 4):
        raise ValueError("沿程分布需要三维空间变量")
    if array.ndim == 4:
        array = np.nanmean(array, axis=-1)
    dim = "xyz".index(axis.lower())
    other = tuple(d for d in range(3) if d != dim)
    finite = np.isfinite(array)
    count = finite.sum(axis=other)
    profile = np.divide(np.where(finite, array, 0.).sum(axis=other), count,
                        out=np.full(count.shape, np.nan), where=count>0)
    return profile, dim


def _axis_coordinates(info, dim: int, count: int) -> np.ndarray:
    if info.spacing and len(info.spacing) == 3 and info.spacing[dim]:
        spacing = float(info.spacing[dim])
        origin = float(info.origin[dim]) if info.origin and info.origin[dim] is not None else 0.0
        offset = 0.0 if info.npz_views or info.raw_arrays or info.point_data else 0.5
        return origin + (np.arange(count) + offset) * spacing
    return np.arange(count, dtype=float)


def profile(catalog: Catalog, field_set_id: str, key: str, axis: str = "x") -> AnalysisResult:
    row = field_set_row(catalog, field_set_id)
    reader = reader_for(catalog, field_set_id)
    values = reader.values(key)
    profile_values, dim = _axis_profile(values, axis)
    coords = _axis_coordinates(reader.info, dim, len(profile_values))
    unit = _unit_of(catalog, field_set_id, key)
    label = _label_of(catalog, field_set_id, key)
    summary = stats(profile_values)
    summary.update({"axis": axis, "n": int(len(profile_values)),
                    "spacing_m": (reader.info.spacing[dim] if reader.info.spacing else None)})
    return AnalysisResult(
        kind="line", title=f"沿程分布（{axis.upper()} 轴向平均）· {label}", unit=unit,
        summary=summary, arrays={"x": coords.tolist(), "y": profile_values.tolist()},
        xlabel=f"{axis.upper()} 位置 [m]" if reader.info.spacing else f"{axis.upper()} 索引",
        ylabel=f"{label} [{unit}]" if unit else label,
        provenance=_provenance(row),
        note="沿指定轴对另外两轴做单元等权平均；不做插值。")


def reaction_front(catalog: Catalog, field_set_id: str, key: str, axis: str = "x",
                   fraction: float = 0.5) -> AnalysisResult:
    base = profile(catalog, field_set_id, key, axis=axis)
    x = np.asarray(base.arrays["x"], dtype=float)
    y = np.asarray(base.arrays["y"], dtype=float)
    finite = np.isfinite(y)
    if finite.sum() < 2:
        raise ValueError("该变量的沿程剖面没有足够有效值")
    y0, y1 = float(y[finite][0]), float(y[finite][-1])
    low, high = float(np.nanmin(y)), float(np.nanmax(y))
    if high <= low:
        raise ValueError("该变量沿程近似恒定，无法定义反应前缘")
    rising = y1 >= y0
    target = low + float(fraction) * (high - low) if rising else high - float(fraction) * (high - low)
    indices = np.where(finite & ((y >= target) if rising else (y <= target)))[0]
    if indices.size == 0:
        position, index = None, None
    else:
        index = int(indices[0]); position = float(x[index])
    base.title = f"反应前缘（{fraction:.0%} 阈值）· {base.title.split('·')[-1].strip()}"
    base.summary.update({"threshold_fraction": fraction, "direction": "上升" if rising else "下降",
                         "front_index": index, "front_position": position,
                         "min": low, "max": high, "x_endpoints": [float(x[0]), float(x[-1])]})
    base.table = [{"指标": "前缘位置", "值": position},
                  {"指标": "前缘索引", "值": index},
                  {"指标": "方向", "值": "上升" if rising else "下降"},
                  {"指标": "阈值比例", "值": fraction}]
    return base


def porosity_permeability(catalog: Catalog, field_set_id: str) -> AnalysisResult:
    rows = variable_rows(catalog, field_set_id)
    keys = [row["key"] for row in rows]
    porosity = next((k for k in keys if "porosity_total" in k), None) or next(
        (k for k in keys if k.endswith("porosity") or "porosity" in k), None)
    permeability = next((k for k in keys if "k_m2" in k or "permeability" in k), None)
    if not porosity or not permeability:
        raise ValueError("需要同时登记孔隙率变量与渗透率变量（含 porosity / k_m2）")
    reader = reader_for(catalog, field_set_id)
    phi = np.asarray(reader.values(porosity), dtype=float).ravel()
    perm = np.asarray(reader.values(permeability), dtype=float).ravel()
    count = min(phi.size, perm.size)
    phi, perm = phi[:count], perm[:count]
    valid = np.isfinite(phi) & np.isfinite(perm) & (phi > 0) & (perm > 0)
    phi, perm = phi[valid], perm[valid]
    if phi.size < 10:
        raise ValueError("有效孔隙率—渗透率数据点不足（需 >10 个正值）")
    if phi.size > MAX_SCATTER_POINTS:
        pick = np.random.default_rng(7).choice(phi.size, MAX_SCATTER_POINTS, replace=False)
        phi, perm = phi[pick], perm[pick]
    slope, intercept = np.polyfit(np.log10(phi), np.log10(perm), 1)
    predicted = slope * np.log10(phi) + intercept
    ss_res = float(np.sum((np.log10(perm) - predicted) ** 2))
    ss_tot = float(np.sum((np.log10(perm) - np.mean(np.log10(perm))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    row = field_set_row(catalog, field_set_id)
    return AnalysisResult(
        kind="scatter", title="孔隙率—渗透率演化关系",
        summary={"n": int(phi.size), "log10_slope": float(slope),
                 "log10_intercept": float(intercept), "r2": float(r2),
                 "porosity_key": porosity, "permeability_key": permeability},
        arrays={"x": phi.tolist(), "y": perm.tolist()},
        xlabel=f"孔隙率（{porosity}）", ylabel=f"渗透率 [{_unit_of(catalog, field_set_id, permeability) or 'm²'}]",
        provenance=_provenance(row),
        note="按正值的 log10 双对数拟合；样本超过 2 万点时等距抽样。")
