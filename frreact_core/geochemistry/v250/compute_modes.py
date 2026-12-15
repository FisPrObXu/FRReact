"""The three computing modes exposed by the unified workbench.

Each mode is a preset bundle over parameters the coupled kernel already supports. The presets do not
change the physics: they select the hydraulic-feedback mode, the reaction cadence and the chemistry
parallel back end, and they are stored in the project configuration as ``compute_mode`` so that the
run snapshot records the choice.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

QUICK = "quick_screening"
STANDARD = "standard_research"
HIGH = "high_resolution"

_MODES = {
    QUICK: dict(
        id=QUICK,
        label_cn="快速筛选",
        label_en="Quick Screening",
        target_cn="分钟级",
        summary_cn=("冻结水力（R0），每阶段一次平衡更新。适合比较流体配方、温压与初始状态，"
                    "不用于最终科研结论。"),
        settings=dict(
            feedback=dict(mode="R0"),
            chemistry=dict(updates_per_event=1),
            resources=dict(ranks=30, workers=30, chemistry_backend="openmp"),
        ),
    ),
    STANDARD: dict(
        id=STANDARD,
        label_cn="标准科研计算",
        label_en="Standard Research",
        target_cn="1–3 小时",
        summary_cn=("默认正式分析：25³ 化学网格上的完整 Thermoddem 反应体系、连续事件，"
                    "启用粗网格局部水力反馈（R1-coarse）。论文结果使用该模式。"),
        settings=dict(
            feedback=dict(mode="R1-coarse"),
            chemistry=dict(updates_per_event=1),
            resources=dict(ranks=30, workers=30, chemistry_backend="openmp"),
        ),
    ),
    HIGH: dict(
        id=HIGH,
        label_cn="高精度科研计算",
        label_en="High-resolution Research",
        target_cn="数小时起",
        summary_cn=("在标准模式基础上提高反应节奏（每阶段两次更新）；配合更细化学网格或更多事件"
                    "使用，成本随设置上升。已配置连接动态储量与反应后压力、并登记 MPI 化学启动器的"
                    "项目，可在资源设置中再切换到 30-rank 化学。"),
        settings=dict(
            feedback=dict(mode="R1-coarse"),
            chemistry=dict(updates_per_event=2),
            resources=dict(ranks=30, workers=30, chemistry_backend="openmp"),
        ),
    ),
}


def local_capacity():
    """Respect Linux affinity and cgroup quotas within the project resource envelope."""
    cpus=min(30,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1)
    cg=Path('/sys/fs/cgroup')
    cpu=cg/'cpu.max'
    if cpu.is_file():
        quota,period=cpu.read_text().split()
        if quota!='max':
            cpus=min(cpus,max(1,int(quota)//int(period)))
    memory=60*1024**3
    try:
        free=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        memory=min(memory,free)
    except (OSError,StopIteration):
        pass
    maximum=cg/'memory.max'
    usage=cg/'memory.current'
    if maximum.is_file() and usage.is_file() and (limit:=maximum.read_text().strip())!='max':
        memory=min(memory,max(0,int(limit)-int(usage.read_text())))
    return dict(cpus=cpus,memory_bytes=memory)


def catalogue(capabilities: dict | None = None) -> list[dict]:
    """Return the three modes with the settings that would be applied here."""
    capabilities = capabilities or {}
    capacity=local_capacity()['cpus']
    limit=min(capacity,capabilities.get('grid_rank_limit',capacity))
    rows = []
    for mode in (QUICK, STANDARD, HIGH):
        row = copy.deepcopy(_MODES[mode])
        settings = row["settings"]
        if settings["resources"].get("chemistry_backend") == "mpi" and (capacity<30 or not capabilities.get(
                "native_chemistry_mpi")):
            settings["resources"]["chemistry_backend"] = "openmp"
            settings["resources"]["workers"] = capacity
            row["adjusted_cn"] = "此环境采用与可用资源匹配的 OpenMP 化学线程。"
        settings["resources"]["ranks"]=min(settings["resources"]["ranks"],max(1,limit))
        settings["resources"]["workers"]=min(settings["resources"]["workers"],capacity)
        rows.append(row)
    return rows


def resolve(mode: str) -> dict:
    if mode not in _MODES:
        raise ValueError("未知计算模式：" + str(mode))
    return copy.deepcopy(_MODES[mode])


def apply(config: dict, mode: str, capabilities: dict | None = None) -> tuple[dict, dict]:
    """Merge the mode preset into a project configuration; return (new config, summary)."""
    preset = next(row for row in catalogue(capabilities) if row["id"] == mode)
    updated = copy.deepcopy(config)
    settings = copy.deepcopy(preset["settings"])
    if "class_model" in updated:
        settings.pop("feedback", None)
        settings.pop("chemistry", None)
        if updated["resources"].get("chemistry_backend") == "mpi":
            settings["resources"].update(chemistry_backend="mpi", workers=1)
    feedback = dict(updated.get("feedback") or {})
    feedback.update(settings.get("feedback", {}))
    if feedback.get("mode") != "RQ":
        feedback["rq_factor"] = 1.0
    if feedback.get("mode") == "R0":
        # R0 has no permeability/diffusion model of its own; drop keys the validators reject
        for key in ("permeability_exponent", "diffusion_m2_s", "dispersivity_m",
                    "feedback_interval_s"):
            feedback.pop(key, None)
    updated["feedback"] = feedback
    chemistry = dict(updated.get("chemistry") or {})
    chemistry.update(settings.get("chemistry", {}))
    updated["chemistry"] = chemistry
    resources = dict(updated.get("resources") or {})
    resources.update(settings.get("resources", {}))
    updated["resources"] = resources
    updated["compute_mode"] = mode
    summary = dict(
        mode=mode,
        label_cn=preset["label_cn"],
        label_en=preset["label_en"],
        target_cn=preset["target_cn"],
        applied=settings,
        note_cn=("逐类材料项目保留其区域反馈、化学后端和反应节奏。"
                 if "class_model" in updated else "运行快照记录所选预设及实际作用的参数。"),
    )
    if preset.get("adjusted_cn"):
        summary["adjusted_cn"] = preset["adjusted_cn"]
    return updated, summary
