#!/usr/bin/env python3
"""Read-only PHREEQC thermodynamic database metadata extraction (v1.8.1).

The parser only *reads* the original database.  It never rewrites a keyword or
a constant.  Everything it reports is evidence for a capability matrix, not a
claim that the thermodynamic model is valid for a geological site.

Parsed structures
-----------------
* ``SOLUTION_MASTER_SPECIES``  -> elements
* ``SOLUTION_SPECIES``         -> aqueous species, log K at 25 C, options
* ``PHASES``                   -> mineral/gas phases, log K at 25 C, options
* ``PITZER`` / ``SIT`` / ``LLNL_AQUEOUS_MODEL_PARAMETERS`` -> activity model
* ``NAMED_EXPRESSIONS`` / ``RATES`` -> auxiliary definitions (counts only)
"""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

# Keywords that start a database block.  A line at column zero whose first
# token is in this set opens a new section; a later block of the same name is
# appended, never merged with the earlier one.
BLOCK_KEYWORDS = {
    "SOLUTION_MASTER_SPECIES", "SOLUTION_SPECIES", "PHASES",
    "EXCHANGE_MASTER_SPECIES", "EXCHANGE_SPECIES",
    "SURFACE_MASTER_SPECIES", "SURFACE_SPECIES",
    "PITZER", "SIT", "LLNL_AQUEOUS_MODEL_PARAMETERS",
    "NAMED_EXPRESSIONS", "RATES", "END", "KNOBS", "PRINT",
    "SOLUTION", "EQUILIBRIUM_PHASES", "KINETICS", "SELECTED_OUTPUT",
    "USER_PUNCH", "GAS_PHASE", "ISOTOPES", "ISOTOPE_RATIOS",
    "CALCULATE_VALUES", "GAS_BINARY_PARAMETERS", "NAMED_EXPRESSIONS",
}

# Elements reported by the fixed v1.8.1 comparison protocol.
MAJOR_ELEMENTS = ("Sr", "Ca", "Mg", "Fe", "S", "Si", "Al", "Na", "Cl")
REE_ELEMENTS = ("La", "Ce", "Nd", "Sm", "Gd", "Yb", "Lu", "Y")

PHASE_TARGETS = ("Celestite", "Anhydrite", "Gypsum", "Pyrite")

# PHREEQC analytical-expression convention: log K(T) = A1 + A2*T + A3/T
# + A4*log10(T) + A5/T^2, with T in kelvin.
T_REF_K = 298.15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(path: Path) -> str:
    """Read a database tolerantly: some distributed files are not UTF-8."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def split_blocks(lines: list[str]) -> dict[str, list[str]]:
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for line in lines:
        token = line.split()[0] if line and not line[0].isspace() else ""
        if token in BLOCK_KEYWORDS:
            current = token
            blocks.setdefault(current, [])
            continue
        if current is not None:
            # A second END closes the file's data section; keep collecting so
            # that later blocks are not silently lost.
            blocks[current].append(line)
    return blocks


def _numeric_tokens(text: str) -> list[float]:
    out: list[float] = []
    for token in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", text):
        try:
            out.append(float(token))
        except ValueError:
            pass
    return out


def _option(block: list[str], start: int, name: str) -> tuple[str | None, int]:
    """Return the value text of an indented ``-name`` option and its line span."""
    line = block[start]
    stripped = line.strip()
    # PHREEQC accepts option words with or without a leading dash; several
    # distributed databases (Thermoddem) omit it for log_k / delta_h.
    for prefix in (f"-{name}", f"-{name.replace('_', '')}", name):
        if stripped == prefix or stripped.startswith(prefix + " "):
            value = stripped[len(prefix):].strip()
            # Some options continue on following indented lines (Vm, Pitzer).
            j = start + 1
            while j < len(block) and block[j][:1].isspace() and \
                    not block[j].strip().startswith("-"):
                value += " " + block[j].strip()
                j += 1
            return value, j
    return None, start


def _logk_from_analytic(values: list[float], t_k: float = T_REF_K) -> float | None:
    if len(values) < 1:
        return None
    a = list(values[:5]) + [0.0] * (5 - min(5, len(values)))
    try:
        return (a[0] + a[1] * t_k + a[2] / t_k
                + a[3] * math.log10(t_k) + a[4] / (t_k * t_k))
    except (ValueError, ZeroDivisionError):
        return None


def _parse_options(block: list[str], start: int) -> dict[str, Any]:
    """Parse the indented options that follow one species/phase definition."""
    opts: dict[str, Any] = {"log_k": None, "analytic": None, "delta_h": None,
                            "vm": None, "t_c": None, "p_c": None,
                            "omega": None, "gamma": None, "dw": None,
                            "phase_name": None, "reaction": None}
    i = start
    while i < len(block):
        line = block[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if not line[:1].isspace():
            break  # next species/phase name starts at column zero
        for key in ("analytical_expression", "analytic", "log_k", "delta_h",
                    "Vm", "T_c", "P_c", "Omega", "gamma", "dw", "viscosity"):
            value, end = _option(block, i, key)
            if value is None:
                continue
            nums = _numeric_tokens(value)
            if key in ("analytical_expression", "analytic"):
                opts["analytic"] = nums
            elif key == "Vm":
                opts["vm"] = nums if nums else None
            elif key == "T_c":
                opts["t_c"] = nums[0] if nums else None
            elif key == "P_c":
                opts["p_c"] = nums[0] if nums else None
            elif key == "Omega":
                opts["omega"] = nums[0] if nums else None
            elif key == "gamma":
                opts["gamma"] = nums if nums else None
            elif key == "dw":
                opts["dw"] = nums if nums else None
            elif key == "log_k" and nums:
                opts["log_k"] = nums[0]
            elif key == "delta_h" and nums:
                opts["delta_h"] = nums[0]
            i = end
            break
        else:
            i += 1
    return opts


def _effective_logk(opts: dict[str, Any]) -> float | None:
    if opts.get("log_k") is not None:
        return float(opts["log_k"])
    if opts.get("analytic"):
        return _logk_from_analytic(opts["analytic"])
    return None


def parse_species(blocks: dict[str, list[str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    lines = blocks.get("SOLUTION_SPECIES", [])
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not line or line[0].isspace() or stripped.startswith("#"):
            i += 1
            continue
        if "=" not in stripped:
            i += 1
            continue
        definition = stripped.split("#", 1)[0].strip()
        if "=" not in definition:
            i += 1
            continue
        # PHREEQC defines the species as the first species on the right-hand
        # side of the association reaction (e.g. ``La+3 + Cl- = LaCl+2``).
        rhs = definition.split("=", 1)[1].strip()
        name = rhs.split(" + ")[0].strip()
        opts = _parse_options(lines, i + 1)
        out.append({
            "name": name,
            "reaction": stripped,
            "log_k_25C": _effective_logk(opts),
            "analytic": opts["analytic"],
            "delta_h_kJ_mol": opts["delta_h"],
            "molar_volume": opts["vm"],
            "gamma_parameters": opts["gamma"],
            "has_t_c": opts["t_c"] is not None,
            "has_p_c": opts["p_c"] is not None,
        })
        i += 1
    return out


def parse_phases(blocks: dict[str, list[str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    lines = blocks.get("PHASES", [])
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not line or line[0].isspace() or stripped.startswith("#"):
            i += 1
            continue
        if "=" in stripped:
            i += 1
            continue
        name = stripped.split()[0]
        # Thermoddem writes the phase reaction at column zero; phreeqc.dat
        # indents it.  Skip a non-indented reaction line explicitly.
        opt_start = i + 1
        if opt_start < len(lines) and not lines[opt_start][:1].isspace() \
                and "=" in lines[opt_start]:
            opt_start += 1
        opts = _parse_options(lines, opt_start)
        out.append({
            "name": name,
            "log_k_25C": _effective_logk(opts),
            "analytic": opts["analytic"],
            "delta_h_kJ_mol": opts["delta_h"],
            "molar_volume": opts["vm"],
            "has_t_c": opts["t_c"] is not None,
            "has_p_c": opts["p_c"] is not None,
        })
        i += 1
    return out


def parse_master_elements(blocks: dict[str, list[str]]) -> list[str]:
    elements: set[str] = set()
    for line in blocks.get("SOLUTION_MASTER_SPECIES", []):
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            continue
        token = stripped.split()[0]
        base = token.split("(", 1)[0]
        if re.fullmatch(r"[A-Z][a-z]?", base):
            elements.add(base)
    # H and O are implicit in every database through H2O; they are not listed
    # as master species by all files.
    elements.update({"H", "O"})
    return sorted(elements)


def _parse_temperature_grid(blocks: dict[str, list[str]]) -> list[float] | None:
    lines = blocks.get("LLNL_AQUEOUS_MODEL_PARAMETERS", [])
    for i, line in enumerate(lines):
        if line.strip().startswith("-temperatures"):
            values: list[float] = []
            j = i + 1
            while j < len(lines) and lines[j][:1].isspace() and \
                    not lines[j].strip().startswith("-"):
                values.extend(_numeric_tokens(lines[j]))
                j += 1
            return values or None
    return None


def file_version(path: Path, text: str) -> dict[str, Any]:
    """Extract a human version string from the header without guessing."""
    head = "\n".join(text.splitlines()[:40])
    candidates: list[tuple[str, str]] = []
    patterns = (
        ("thermoddem", r"Version\s+(V?[0-9]+(?:\.[0-9]+)*)"),
        ("date", r"BDD Date\s*:\s*([0-9/]+)"),
        ("created", r"Created\s+([0-9]{1,2} [A-Za-z]+ [0-9]{4})"),
        ("svn", r"\$Id:\s*\S+\s+([0-9]+)"),
    )
    for label, pattern in patterns:
        m = re.search(pattern, head, re.IGNORECASE)
        if m:
            candidates.append((label, m.group(1)))
    return {
        "detected": dict(candidates),
        "filename": path.name,
        "header_first_line": text.splitlines()[0][:200] if text else "",
    }


def database_meta(path: Path) -> dict[str, Any]:
    text = read_text(path)
    lines = text.splitlines()
    blocks = split_blocks(lines)
    elements = parse_master_elements(blocks)
    species = parse_species(blocks)
    phases = parse_phases(blocks)
    t_grid = _parse_temperature_grid(blocks)

    has_pitzer = bool(blocks.get("PITZER"))
    has_sit = bool(blocks.get("SIT"))
    has_llnl = bool(blocks.get("LLNL_AQUEOUS_MODEL_PARAMETERS"))

    if has_pitzer:
        activity_model = "Pitzer specific-ion interaction (MacInnes convention)"
    elif has_sit:
        activity_model = "SIT (specific ion interaction theory)"
    elif has_llnl:
        activity_model = "LLNL extended Debye-Huckel (B-dot, temperature grid)"
    else:
        activity_model = "Extended Debye-Huckel (WATEQ, ion-size + b-dot)"

    vm_count = sum(1 for s in species if s["molar_volume"]) + \
        sum(1 for p in phases if p["molar_volume"])
    critical_count = sum(1 for s in species if s["has_t_c"]) + \
        sum(1 for p in phases if p["has_t_c"])

    species_by_element: dict[str, list[str]] = {}
    for element in elements:
        pattern = re.compile(rf"(?<![A-Za-z]){re.escape(element)}(?![a-z])")
        names = [s["name"] for s in species if pattern.search(s["name"])]
        if names:
            species_by_element[element] = names

    phase_names = [p["name"] for p in phases]
    phase_by_name = {p["name"]: p for p in phases}
    target_phases = {}
    for target in PHASE_TARGETS:
        p = phase_by_name.get(target)
        target_phases[target] = {
            "present": p is not None,
            "log_k_25C": p["log_k_25C"] if p else None,
            "analytic": p["analytic"] if p else None,
            "molar_volume": p["molar_volume"] if p else None,
            "has_t_c": p["has_t_c"] if p else None,
        }

    return {
        "schema": "ctpro-v181-database-meta/1.0",
        "source_path": str(path.resolve()),
        "filename": path.name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "file_version": file_version(path, text),
        "line_count": len(lines),
        "model": {
            "aqueous_activity_model": activity_model,
            "has_pitzer_block": has_pitzer,
            "has_sit_block": has_sit,
            "has_llnl_aqueous_model_parameters": has_llnl,
            "temperature_parameter_grid_C": t_grid,
        },
        "elements": elements,
        "element_count": len(elements),
        "species": species,
        "species_count": len(species),
        "species_by_element": species_by_element,
        "phases": phases,
        "phase_count": len(phases),
        "phase_names": phase_names,
        "target_phases": target_phases,
        "pressure": {
            "molar_volume_entries": vm_count,
            "critical_constant_entries": critical_count,
            "pressure_dependence_model": (
                "molar-volume / Redlich correction + Peng-Robinson gas EOS"
                if vm_count or critical_count else "not parameterised"),
        },
        "auxiliary_blocks": sorted(k for k in blocks if k in {
            "EXCHANGE_SPECIES", "SURFACE_SPECIES", "RATES",
            "NAMED_EXPRESSIONS", "ISOTOPES", "GAS_BINARY_PARAMETERS"}),
    }


def rees_in(meta: dict[str, Any]) -> dict[str, bool]:
    present = set(meta["elements"])
    return {el: el in present for el in REE_ELEMENTS}


def majors_in(meta: dict[str, Any]) -> dict[str, bool]:
    present = set(meta["elements"])
    return {el: el in present for el in MAJOR_ELEMENTS}


if __name__ == "__main__":
    import json
    import sys

    for arg in sys.argv[1:]:
        print(json.dumps(database_meta(Path(arg)), indent=2, ensure_ascii=False))
