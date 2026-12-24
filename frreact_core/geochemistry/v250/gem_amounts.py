"""Inspect native inventories without starting IPM. Amounts are mol, kg and m³."""
from math import fsum, isfinite

from .gem_system import check_node, parse, require, verified


def phase_species(binding):
    """Pair each DC with its parent phase. DC names alone need not be unique."""
    system, payload = verified(binding)
    _, d = parse(payload["dch"], "dch")
    components = system["components"]
    n = len(components)
    result = []
    for j, (name, owner) in enumerate(zip(system["species"], system["phase_index"], strict=True)):
        result.append(dict(phase=system["phases"][owner], species=name, index=j, phase_index=owner,
                           species_class=d["ccDC"][j], phase_class=d["ccPH"][owner],
                           kg_per_mol=d["DCmm"][j],
                           coefficients=dict(zip(components, d["A"][j*n:(j+1)*n], strict=True))))
    return result


def from_solution_concentration(components, mol_per_litre, solution_m3):
    """Recover *aqueous* totals only. H and O already include solvent water."""
    require(type(solution_m3) in (float, int) and isfinite(solution_m3) and solution_m3 > 0,
            "需要正的溶液体积 m³")
    require(isinstance(mol_per_litre, dict) and set(mol_per_litre) == set(components)
            and len(mol_per_litre) == len(components), "水相独立组分不完整或重复")
    amounts = {}
    for key in components:
        x = mol_per_litre[key]
        require(type(x) in (float, int) and isfinite(x), f"{key} 浓度无效")
        amounts[key] = x * (1000.0 * solution_m3)
        require(isfinite(amounts[key]), f"{key} 摩尔量溢出")
    return amounts


def audit_dbr(binding, node):
    """Report discrepancies even when a supplied DBR is an unequilibrated input."""
    system = binding["system"]
    check_node(system, node)
    species = phase_species(binding)
    components = system["components"]
    n = len(components)
    groups = [[] for _ in system["phases"]]
    for dc in species:
        groups[dc["phase_index"]].append(dc)
    def balance(group):
        return {k: fsum(node["xDC"][dc["index"]] * dc["coefficients"][k]
                        for dc in group) for k in components}
    def delta(actual, expected):
        return {k: a - expected[k] for k, a in zip(components, actual, strict=True)}
    totals = balance(species)
    solid = balance([dc for dc in species if dc["phase_class"] == "s"])
    report = dict(scope="DBR_inventory_only", system_sha256=binding["sha256"],
                  system_mol=dict(zip(components,node["bIC"],strict=True)),
                  solid_mol=dict(zip(components,node["bSP"],strict=True)),
                  bIC_minus_species_mol=delta(node["bIC"],totals),
                  bSP_minus_solid_species_mol=delta(node["bSP"],solid),
                  phase_minus_species_mol={}, solution_minus_species_mol={}, aqueous=[])
    for i, group in enumerate(groups):
        phase = system["phases"][i]
        report["phase_minus_species_mol"][phase] = node["xPH"][i] - fsum(
            node["xDC"][dc["index"]] for dc in group)
        if i >= system["solutions"]:
            continue
        amounts = node["bPS"][i*n:(i+1)*n]
        report["solution_minus_species_mol"][phase] = delta(amounts, balance(group))
        if group[0]["phase_class"] != "a":
            continue
        mass, volume = node["mPS"][i], node["vPS"][i]
        entry = dict(phase=phase, solution_kg=mass, solution_m3=volume,
                     aqueous_mol=dict(zip(components,amounts,strict=True)))
        report["aqueous"].append(entry)
        water = [dc for dc in group if dc["species_class"] == "W"]
        if len(water) == 1:
            dc = water[0]
            solvent = node["xDC"][dc["index"]]
            entry.update(solvent=dc["species"], solvent_mol=solvent,
                         solvent_kg=solvent*dc["kg_per_mol"],
                         carrier_minus_solvent_mol=node["xPA"][i]-solvent,
                         non_solvent_mol={k: v-solvent*dc["coefficients"][k]
                                          for k,v in entry["aqueous_mol"].items()})
        if volume > 0 and mass > 0:
            concentration = {k: v/(1000.0*volume) for k,v in entry["aqueous_mol"].items()}
            entry.update(density_kg_m3=mass/volume, aqueous_mol_L_including_solvent=concentration,
                         roundtrip_difference_mol=delta(amounts, from_solution_concentration(
                             components, concentration, volume)))
    return report
