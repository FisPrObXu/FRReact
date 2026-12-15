"""Dynamic variable registry.

FRReact result files already carry dozens to hundreds of scientific variables
(``pH``, ``pe``, ``pressure_Pa``, ``mineral_Quartz(alpha)_mol``,
``dissolved_element_mol`` ...).  Nothing in the GUI may hard-code a variable
list: this module derives descriptors from the *actual arrays found in a result
file*, adds physically meaningful derived variables, and supplies unit/domain
metadata for presentation and filtering.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .object_model import VariableDescriptor

#: Atomic weights (g/mol) used only for derived mass variables.
ATOMIC_WEIGHT: dict[str, float] = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011,
    "N": 14.007, "O": 15.999, "F": 18.998, "Na": 22.990, "Mg": 24.305, "Al": 26.982,
    "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "K": 39.098, "Ca": 40.078,
    "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845,
    "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Br": 79.904, "Rb": 85.468,
    "Sr": 87.62, "Y": 88.906, "Zr": 91.224, "Mo": 95.95, "Ag": 107.87, "Cd": 112.41,
    "Sn": 118.71, "I": 126.90, "Cs": 132.91, "Ba": 137.33, "La": 138.91, "Ce": 140.12,
    "Nd": 144.24, "Sm": 150.36, "Eu": 151.96, "Gd": 157.25, "Tb": 158.93, "Dy": 162.50,
    "Ho": 164.93, "Er": 167.26, "Tm": 168.93, "Yb": 173.05, "Lu": 174.97, "Hf": 178.49,
    "Pb": 207.2, "Th": 232.04, "U": 238.03, "Ra": 226.0, "As": 74.922, "Se": 78.971,
}

DOMAIN_LABELS = {
    "geochemistry": "地球化学",
    "hydraulics": "水力学",
    "pore": "孔隙结构",
    "transport": "输运",
    "thermal": "热学",
    "bulk": "整体统计",
    "other": "其他",
}

_EXACT: dict[str, tuple[str, str, str, str]] = {
    # key: (label_cn, unit, domain, description)
    "pH": ("pH", "", "geochemistry", "水溶液 pH"),
    "pe": ("pe", "", "geochemistry", "电子活度指数 pe"),
    "pressure_Pa": ("压力", "Pa", "hydraulics", "孔隙流体压力"),
    "porosity": ("孔隙率", "-", "pore", "孔隙率"),
    "gas_saturation": ("气体饱和度", "-", "pore", "气相饱和度"),
    "water_kg": ("水量", "kg", "hydraulics", "单元孔隙水质量"),
    "liquid_volume_m3": ("液体体积", "m³", "hydraulics", "孔隙液体体积"),
    "chloride_mol_kgw": ("Cl⁻ 浓度", "mol/kgw", "geochemistry", "氯离子质量摩尔浓度"),
    "temperature_C": ("温度", "°C", "thermal", "温度场"),
    "inlet_B_kg": ("B 流体注入量", "kg", "transport", "B 阶段流体注入质量"),
    "inlet_MIX1_kg": ("MIX1 流体注入量", "kg", "transport", "MIX1 阶段流体注入质量"),
    "inlet_A_kg": ("A 流体注入量", "kg", "transport", "A 阶段流体注入质量"),
    "inlet_MIX2_kg": ("MIX2 流体注入量", "kg", "transport", "MIX2 阶段流体注入质量"),
    "water_m3": ("含水量", "m³", "hydraulics", "单元含水量"),
    "bulk_m3": ("单元体积", "m³", "pore", "单元总体积"),
    "hydraulic_capacity_m3": ("水力容量", "m³", "hydraulics", "有效水容量"),
    "stock_mol": ("矿物库存", "mol", "geochemistry", "矿物初始库存"),
    "by_class_m3": ("分类体积", "m³", "pore", "按材料类别统计的体积"),
    "class_ids": ("材料类别", "-", "pore", "材料类别编号"),
}

_COMPONENT_BASES: list[tuple[re.Pattern[str], tuple[str, str, str]]] = [
    (re.compile(r"^mineral_(.+)_mol$"), ("矿物", "mol", "geochemistry")),
    (re.compile(r"^gas_(.+)_mol$"), ("气体", "mol", "geochemistry")),
    (re.compile(r"^dissolved_element_(.+)_mol$"), ("溶解元素", "mol", "geochemistry")),
    (re.compile(r"^solid_element_(.+)_mol$"), ("固相元素", "mol", "geochemistry")),
    (re.compile(r"^gas_element_(.+)_mol$"), ("气相元素", "mol", "geochemistry")),
    (re.compile(r"^si_(.+)$"), ("饱和指数", "", "geochemistry")),
    (re.compile(r"^activity_(.+)$"), ("活度", "-", "geochemistry")),
    (re.compile(r"^aq_(.+)_mol_kgw$"), ("水溶组分", "mol/kgw", "geochemistry")),
    (re.compile(r"^q([xyz])$"), ("达西通量", "m³/s", "hydraulics")),
    (re.compile(r"^(?:positive|negative)_q([xyz])$"), ("有向面通量", "m³/s", "hydraulics")),
]


def classify(key: str, components: list[str] | None = None) -> tuple[str, str, str, str]:
    """Return ``(label, unit, domain, description)`` for a raw array key."""
    if key in _EXACT:
        return _EXACT[key]
    if components:
        # component container arrays: ``minerals_mol`` + ``mineral_names``
        base = key.lower()
        if base.startswith("mineral") and ("mol" in base or "stock" in base):
            return ("矿物相库存", "mol", "geochemistry", "按矿物相分列的存量")
        if base.startswith("gas") and "mol" in base:
            return ("气相组分", "mol", "geochemistry", "按气体组分分列的存量")
        if base.startswith("dissolved") and "element" in base:
            return ("溶解元素", "mol", "geochemistry", "按元素分列的溶解量")
        if base.startswith("solid") and "element" in base:
            return ("固相元素", "mol", "geochemistry", "按元素分列的固相量")
        if base.startswith("gas") and "element" in base:
            return ("气相元素", "mol", "geochemistry", "按元素分列的气相量")
    for pattern, meta in _COMPONENT_BASES:
        match = pattern.match(key)
        if match:
            suffix = match.group(1) if match.groups() else ""
            return (f"{meta[0]} {suffix}".strip(), meta[1], meta[2], "")
    if key in DATABASE_STYLE:
        return DATABASE_STYLE[key]
    return (key.replace("_", " "), "", "other", "")


DATABASE_STYLE: dict[str, tuple[str, str, str, str]] = {
    "aq_activity": ("水溶液活度", "-", "geochemistry", "水溶液活度场"),
    "ionic_strength": ("离子强度", "mol/kgw", "geochemistry", "离子强度"),
    "mineral_inventory": ("矿物库存", "mol", "geochemistry", "矿物库存"),
}


@dataclass
class FieldSetLayout:
    """Minimal description needed to derive variables from a result file."""

    path: str
    format: str
    shape: tuple[int, ...]
    keys: list[str] = field(default_factory=list)
    components: dict[str, list[str]] = field(default_factory=dict)
    ncomp: dict[str, int] = field(default_factory=dict)
    array_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    origin: tuple[float, float, float] | None = None
    spacing: tuple[float, float, float] | None = None
    stage: str = ""
    time_s: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _element_weights(components: Iterable[str]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for name in components:
        for symbol, weight in ATOMIC_WEIGHT.items():
            if name == symbol or name.startswith(symbol) and name[1:].isdigit():
                weights[name] = weight
    return weights


def derive_descriptors(layout: FieldSetLayout) -> list[VariableDescriptor]:
    """Build the variable catalogue for one field set."""
    results: list[VariableDescriptor] = []
    for key in layout.keys:
        ncomp = layout.ncomp.get(key, 1)
        comps = layout.components.get(key, [])
        label, unit, domain, description = classify(key, comps)
        base_shape = layout.array_shapes.get(key, tuple(layout.shape))
        shape = tuple(base_shape) + ((ncomp,) if ncomp > 1 else ())
        results.append(VariableDescriptor(
            key=key, label=label, unit=unit, domain=domain,
            shape=shape, ncomp=ncomp, components=list(comps), native=True,
            comparable=True, source=layout.path, description=description,
            color_hint=_color_hint(domain),
        ))

    # ---- derived variables that are honestly computable from the stored arrays
    keys = set(layout.keys)
    derived: list[tuple[str, str, str, str, tuple[int, ...], str]] = []
    if {"qx", "qy", "qz"} <= keys:
        # face arrays of shape (n-1, n, n) are averaged to cell centres
        derived.append((
            "darcy_flux_magnitude", "达西通量模量", "m³/s", "hydraulics",
            tuple(layout.shape), "由 qx/qy/qz 面通量平均到单元中心后求模"))
    if any(k in keys for k in ("minerals_mol", "stock_mol")):
        derived.append((
            "mineral_total_mol", "矿物总量", "mol", "geochemistry",
            tuple(layout.shape), "对全部矿物相存量求和"))
    if "dissolved_element_mol" in keys:
        derived.append((
            "dissolved_element_total_mol", "溶解元素总量", "mol", "geochemistry",
            tuple(layout.shape), "对全部溶解元素求和"))
    if "solid_element_mol" in keys:
        derived.append((
            "solid_element_total_mol", "固相元素总量", "mol", "geochemistry",
            tuple(layout.shape), "对全部固相元素求和"))
    if "porosity" in keys and "pressure_Pa" in keys:
        derived.append((
            "effective_water_capacity_m3", "有效水容量", "m³", "hydraulics",
            tuple(layout.shape), "孔隙率 × 单元体积（按 bulk_m3 或单位体积）"))
    for key, label, unit, domain, shape, note in derived:
        results.append(VariableDescriptor(
            key=key, label=label, unit=unit, domain=domain, shape=shape,
            native=False, comparable=True, source=layout.path,
            description=note, color_hint=_color_hint(domain),
        ))

    # element mass derived variables (unit g) when element composition exists
    weights = _element_weights(layout.components.get("dissolved_element_mol", []))
    for name, weight in weights.items():
        for source in ("dissolved_element_mol", "solid_element_mol"):
            if source in keys and name in layout.components.get(source, []):
                results.append(VariableDescriptor(
                    key=f"mass_{source}_{name}_g", label=f"{name} 质量（{source.split('_')[0]}）",
                    unit="g", domain="geochemistry", shape=tuple(layout.shape),
                    native=False, comparable=True, source=layout.path,
                    description=f"{name} 摩尔量 × {weight} g/mol",
                    color_hint=_color_hint("geochemistry")))
    return _dedupe(results)


def _dedupe(items: list[VariableDescriptor]) -> list[VariableDescriptor]:
    seen: dict[str, VariableDescriptor] = {}
    for item in items:
        seen.setdefault(item.key, item)
    return list(seen.values())


def _color_hint(domain: str) -> str:
    return {
        "geochemistry": "viridis",
        "hydraulics": "cividis",
        "pore": "inferno",
        "transport": "plasma",
        "thermal": "coolwarm",
        "other": "viridis",
    }.get(domain, "viridis")


def group_by_domain(descriptors: Iterable[VariableDescriptor]) -> dict[str, list[VariableDescriptor]]:
    grouped: dict[str, list[VariableDescriptor]] = {}
    for descriptor in descriptors:
        grouped.setdefault(descriptor.domain, []).append(descriptor)
    return grouped
