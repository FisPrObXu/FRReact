"""Physical-coordinate correspondence between sample CT and field grids.

The desktop never silently resamples one grid onto another.  This module reports
the physical extents, voxel-size ratios, target-cell coverage and the source
index range corresponding to a target grid so researchers can judge alignment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GridGeometry:
    shape: tuple[int, int, int]
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]

    @property
    def extent(self) -> tuple[tuple[float, float], ...]:
        return tuple(
            (self.origin[axis],
             self.origin[axis] + (self.shape[axis] - 1) * self.spacing[axis])
            for axis in range(3))


def correspondence(source: GridGeometry, target: GridGeometry) -> dict[str, Any]:
    """Compare two physical grids without resampling either dataset."""
    source_extent = source.extent
    target_extent = target.extent
    ratios = []
    for axis in range(3):
        if target.spacing[axis] <= 0:
            ratios.append(None)
        else:
            ratios.append(source.spacing[axis] / target.spacing[axis])
    overlap = []
    coverage = []
    index_ranges = []
    for axis in range(3):
        low = max(source_extent[axis][0], target_extent[axis][0])
        high = min(source_extent[axis][1], target_extent[axis][1])
        overlap.append((low, high) if high >= low else (0.0, 0.0))
        centers = [target.origin[axis] + (index + 0.5) * target.spacing[axis]
                   for index in range(target.shape[axis])]
        inside = [center for center in centers
                  if source_extent[axis][0] <= center <= source_extent[axis][1]]
        coverage.append(len(inside) / max(1, len(centers)))
        if inside:
            first = int(round((inside[0] - source.origin[axis]) / source.spacing[axis]))
            last = int(round((inside[-1] - source.origin[axis]) / source.spacing[axis]))
            index_ranges.append((max(0, first), min(source.shape[axis] - 1, last)))
        else:
            index_ranges.append(None)
    inside_all = 1.0
    for axis in range(3):
        inside_all *= coverage[axis]
    return {
        "source": source, "target": target,
        "source_extent": source_extent, "target_extent": target_extent,
        "overlap": overlap,
        "spacing_ratio": ratios,
        "coverage_per_axis": coverage,
        "coverage": inside_all,
        "source_index_ranges": index_ranges,
        "same_shape": source.shape == target.shape,
        "same_spacing": all(abs(a - b) < 1e-15 for a, b in
                            zip(source.spacing, target.spacing)),
        "needs_resampling_for_cellwise_compare": source.shape != target.shape,
    }


def report_text(result: dict[str, Any]) -> str:
    source: GridGeometry = result["source"]
    target: GridGeometry = result["target"]
    lines = [
        "多尺度空间对应检查（只读，不重采样）",
        "",
        "样品 CT 网格：" + " × ".join(str(v) for v in source.shape)
        + " · 体元 " + " × ".join(f"{v:.4g}" for v in source.spacing) + " m",
        "当前场网格：" + " × ".join(str(v) for v in target.shape)
        + " · 体元 " + " × ".join(f"{v:.4g}" for v in target.spacing) + " m",
        "",
    ]
    for axis, name in enumerate("XYZ"):
        low, high = result["overlap"][axis]
        lines.append(
            f"{name} 范围：样品 [{source.extent[axis][0]:.4g}, "
            f"{source.extent[axis][1]:.4g}] · 场 "
            f"[{target.extent[axis][0]:.4g}, {target.extent[axis][1]:.4g}] · "
            f"重叠 [{low:.4g}, {high:.4g}]")
        ratio = result["spacing_ratio"][axis]
        lines.append(
            f"   体元比（样品/场）：{ratio:.4g}；场单元中心落入样品范围比例："
            f"{result['coverage_per_axis'][axis] * 100:.1f}%")
        mapping = result["source_index_ranges"][axis]
        if mapping:
            lines.append(f"   对应样品索引范围：{mapping[0]} … {mapping[1]}")
        else:
            lines.append("   对应样品索引范围：无（无重叠）")
    lines.append("")
    lines.append(f"三维覆盖率：{result['coverage'] * 100:.2f}%")
    if result["same_shape"] and result["same_spacing"]:
        lines.append("结论：两个网格一致，可按单元直接比较。")
    else:
        lines.append("结论：网格不同；单元级比较需要显式重采样或按物理坐标聚合，"
                     "桌面不会静默插值。")
    return "\n".join(lines)
