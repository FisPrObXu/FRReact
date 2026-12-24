"""Independent preview-vs-contact checks for GEM-R5 §3 real contact audit.

These helpers combine the read-only core contact audit with the actual desktop
``preview_cell`` implementation.  Every helper records explicit pass/fail checks
and never writes formal A0, revisions, requests or results.
"""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from frreact_core.geochemistry.v250 import gem_conditions
from frreact_core.geochemistry.v250 import gem_design
from frreact_core.geochemistry.v250.capacity_extension import ReactionOwners
from frreact_core.geochemistry.v250.gem_production import Grid
from . import modeling_decisions as md


def _sha_spec(spec):
    return sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _close(a, b, rel=1e-10, abs_=1e-28):
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def _compact_preview(result):
    keys = (
        "schema", "preview_kind", "panel", "ok", "errors", "warnings",
        "stage", "stage_index", "fluid_key", "domain", "cell_id", "row_index",
        "material_label", "cell_dominant_material", "grid_material_matches",
        "n_mobile", "group", "computed_partition_names", "binding_sha256",
        "system_sha256", "native_identity", "point_kind", "point_key",
        "native_T_K", "native_P_Pa", "temperature_C", "pressure_Pa",
        "stage_temperature_C", "stage_pressure_Pa", "temperature_matches_stage",
        "pH", "ionic_strength", "residual_max_rMB", "status_code", "check_ok",
        "residuals", "free_water_kg", "normalization", "writes_formal_a0",
        "writes_files", "failure_location", "zero_initial_components",
        "input_liquid_molality", "input_stock_mol_kgw", "input_solid_mol",
        "water_components_mol", "bIC_fingerprint", "guess_policy",
        "formal_contact_equivalence", "water_source", "stock_source",
        "volume_constraint", "unit_conversions", "pressure_semantics",
        "effective_aqueous_model", "feed_solution_package", "film_index",
        "film_water_m3", "film_parent", "phase_bounds",
    )
    out = {k: result.get(k) for k in keys if k in result}
    # Large nested structures can be summarized without losing the check itself.
    if "phase_bounds" in out and isinstance(out["phase_bounds"], dict):
        out["phase_bounds"] = {"count": len(out["phase_bounds"]),
                               "modes": sorted({str((v or {}).get("mode"))
                                                for v in out["phase_bounds"].values()})}
    if "residuals" in out and not isinstance(out["residuals"], dict):
        out["residuals"] = str(out["residuals"])
    if "effective_aqueous_model" in out and isinstance(out["effective_aqueous_model"], dict):
        eff = out["effective_aqueous_model"]
        out["effective_aqueous_model"] = {
            k: eff.get(k) for k in ("code", "name", "requested_code", "conflict",
                                    "conflict_reason", "supported")}
    return out


def _checks():
    return []


def _add(checks, name, ok, detail=None):
    checks.append(dict(name=name, ok=bool(ok), detail=detail))


def compare_initial_panel(audit, spec, representative="mobile_0", *, solve=False,
                          include_snapshot=False):
    """Compare preview_cell(initial) cell/domain inputs with real contact jobs."""
    rep = (audit.get("representatives") or {}).get(representative)
    if not rep:
        return dict(ok=False, errors=[f"missing representative {representative}"],
                    checks=[], preview=None)
    before = _sha_spec(spec)
    result = md.preview_cell(
        spec, 0, rep["domain"], None, int(rep["cell_id"]), solve=bool(solve),
        panel="initial", include_snapshot=include_snapshot)
    checks = _checks()
    errors = []
    add = lambda n, ok, d=None: _add(checks, n, ok, d)
    add("preview_ok", result.get("ok"), result.get("errors"))
    add("preview_kind_panel",
        result.get("preview_kind") == "grid_cell"
        and result.get("panel") == "initial"
        and result.get("domain") == rep["domain"]
        and result.get("cell_id") == rep["cell_id"],
        {"domain": result.get("domain"), "cell_id": result.get("cell_id")})
    add("group_matches_contact_group",
        result.get("group") == rep["group"],
        {"preview": result.get("group"), "contact": rep["group"]})
    ws = result.get("water_source") or {}
    add("water_source_projected_initial",
        ws.get("kind") == "projected_A0"
        and ws.get("fluid_key") == audit["model"]["initial_water_key"]
        and ws.get("fluid_key") == audit["model"]["initial_bath_key"],
        {"kind": ws.get("kind"), "fluid": ws.get("fluid_key")})
    add("domain_volume_matches",
        _close(ws.get("domain_volume_m3"), rep["domain_volume_m3"], rel=1e-13, abs_=0),
        {"preview": ws.get("domain_volume_m3"), "contact": rep["domain_volume_m3"]})
    add("recipe_dose_matches",
        _close(result.get("free_water_kg"), rep["recipe_dose_kg"], rel=1e-13, abs_=0),
        {"preview": result.get("free_water_kg"), "contact": rep["recipe_dose_kg"]})
    add("h2o_tracer_mass_matches",
        _close(ws.get("tracer_water_kg"), rep["h2o_tracer_mass_kg"], rel=1e-12, abs_=1e-30)
        and _close(ws.get("tracer_water_mol"), rep["h2o_tracer_mol_ext"], rel=1e-12, abs_=1e-30),
        {"preview_kg": ws.get("tracer_water_kg"),
         "contact_kg": rep["h2o_tracer_mass_kg"]})
    # Aqueous molality and extensive component vectors.
    liq = result.get("input_liquid_molality") or {}
    liq_all = rep.get("input_liquid_molality_all") or {}
    bad_liq = [k for k, v in liq.items()
               if k in liq_all and not _close(v, liq_all[k], rel=1e-10, abs_=1e-25)]
    add("liquid_molality_matches_jobs", not bad_liq,
        {"mismatch": bad_liq[:10], "keys": sorted(liq)})
    components = result.get("water_components_mol") or {}
    rep_components = rep.get("water_components_mol") or {}
    bad_comp = [k for k, v in components.items()
                if not _close(v, rep_components.get(k, 0.0), rel=1e-11, abs_=1e-30)]
    add("water_extensive_vector_matches",
        len(components) == len(rep_components) and not bad_comp,
        {"mismatch": bad_comp[:10]})
    # Solid molality/extensive and permissions.
    stock_ext = result.get("input_solid_mol") or {}
    rep_ext = rep.get("input_solid_mol") or {}
    bad_ext = [k for k, v in stock_ext.items()
               if not _close(v, rep_ext.get(k, 0.0), rel=1e-10, abs_=1e-28)]
    add("solid_extensive_matches_shared_stock",
        set(stock_ext) == set(rep_ext) and not bad_ext,
        {"preview_keys": sorted(stock_ext), "contact_keys": sorted(rep_ext),
         "mismatch": bad_ext[:10]})
    molal = result.get("input_stock_mol_kgw") or {}
    bad_mol = [k for k, v in molal.items()
               if not _close(v, (rep.get("input_solid_molality") or {}).get(k, 0.0),
                             rel=1e-10, abs_=1e-28)]
    add("solid_molality_matches_jobs", not bad_mol, {"mismatch": bad_mol[:10]})
    in_group = sorted(p for p, rec in (result.get("phase_permissions") or {}).items()
                      if (rec or {}).get("in_group"))
    add("permissions_match", set(rep["permissions"]) == set(in_group),
        {"contact": rep["permissions"], "in_group": in_group})
    vc = result.get("volume_constraint") or {}
    add("common_pore_volume_matches",
        _close(vc.get("common_pore_volume_m3"), rep["common_pore_volume_m3"],
               rel=1e-12, abs_=1e-30),
        {"preview": vc.get("common_pore_volume_m3"),
         "contact": rep["common_pore_volume_m3"]})
    # Original CT water vs projected water: preview must expose both distinctly.
    orig = ws.get("original_ct_water") or {}
    audit_orig = (audit.get("original_ct_water") or {}).get("representatives", {}).get(representative) or {}
    add("original_ct_water_displayed_separately",
        orig.get("available") == bool((audit.get("original_ct_water") or {}).get("available")),
        {"preview": orig, "audit": audit_orig})
    if orig.get("available") and audit_orig:
        add("original_ct_water_value_matches",
            _close(orig.get("water_kg"), audit_orig.get("original_ct_water_kg"),
                   rel=1e-13, abs_=0)
            and bool(orig.get("differs_from_projected")) == bool(audit_orig.get("differs")),
            {"preview_kg": orig.get("water_kg"),
             "audit_kg": audit_orig.get("original_ct_water_kg")})
    add("stock_source_formal",
        (result.get("stock_source") or {}).get("kind") == "formal_shared_stock",
        result.get("stock_source"))
    fce = result.get("formal_contact_equivalence") or {}
    add("formal_contact_equivalence",
        bool(fce.get("uses_formal_geometry"))
        and bool(fce.get("uses_formal_layout"))
        and bool(fce.get("uses_formal_shared_body_capacity"))
        and bool(fce.get("uses_formal_groups"))
        and bool(fce.get("uses_formal_support_film_support"))
        and bool(fce.get("uses_initial_contact_inputs"))
        and not bool(fce.get("uses_feed_solution_package"))
        and fce.get("zero_axis_floor") is None,
        fce)
    add("unit_conversions_and_pressure_semantics",
        all(k in (result.get("unit_conversions") or {})
            for k in ("temperature", "pressure", "amount", "volume"))
        and all(k in (result.get("pressure_semantics") or {})
                for k in ("formation_absolute_pressure_Pa",
                          "thermodynamic_reference_pressure_Pa",
                          "hydraulic_drive_pressure_delta_Pa",
                          "volume_constraint_multiplier")),
        {"conversions": result.get("unit_conversions"),
         "pressure_semantics_keys": sorted((result.get("pressure_semantics") or {}).keys())})
    add("no_formal_writes",
        not result.get("writes_formal_a0") and not result.get("writes_files"))
    if solve:
        add("chem_solved_ok", result.get("ok") and result.get("check_ok")
            and (result.get("residuals") or {}).get("passed"),
            {"pH": result.get("pH"), "residuals": result.get("residuals")})
        add("temperature_stage_match", bool(result.get("temperature_matches_stage")),
            {"temperature_C": result.get("temperature_C")})
    add("input_spec_unchanged", _sha_spec(spec) == before)
    ok = all(c["ok"] for c in checks)
    errors = [f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    return dict(ok=ok, checks=checks, errors=errors,
                preview=_compact_preview(result))


def compare_feed_panel(spec, *, stage=0, domain="mobile", cell_id=0, solve=False):
    """Verify independent stage feed solution package and zero solids."""
    before = _sha_spec(spec)
    plan = spec["gem_ct"]
    stages = spec.get("stages") or []
    if not (0 <= stage < len(stages)):
        return dict(ok=False, errors=[f"bad stage {stage}"], checks=[], preview=None)
    fluid = stages[stage].get("fluid")
    recipe = (plan.get("waters") or {}).get(fluid) or {}
    result = md.preview_cell(spec, stage, domain, None, cell_id,
                             solve=bool(solve), panel="feed")
    checks = []; errors = []
    add = lambda n, ok, d=None: _add(checks, n, ok, d)
    add("preview_ok", result.get("ok"), result.get("errors"))
    add("panel_feed_kind",
        result.get("panel") == "feed" and result.get("preview_kind") == "grid_cell"
        and result.get("fluid_key") == fluid,
        {"fluid": result.get("fluid_key"), "requested_stage": stage})
    ws = result.get("water_source") or {}
    add("feed_uses_stage_fluid",
        ws.get("kind") == "stage_feed_only" and ws.get("fluid_key") == fluid,
        {"kind": ws.get("kind"), "fluid": ws.get("fluid_key")})
    add("feed_dose_volume_over_solution",
        _close(result.get("free_water_kg"),
               float(ws.get("domain_volume_m3") or 0.0)
               / float(ws.get("recipe_solution_m3") or 1.0),
               rel=1e-13, abs_=0)
        and _close(ws.get("recipe_solution_m3"), recipe.get("solution_m3"),
                   rel=1e-13, abs_=0),
        {"dose": result.get("free_water_kg"),
         "volume": ws.get("domain_volume_m3"),
         "solution": ws.get("recipe_solution_m3")})
    add("feed_zero_solid",
        (result.get("stock_source") or {}).get("kind") == "feed_only_zero_solid"
        and all(abs(float(v)) <= 1e-30 for v in (result.get("input_solid_mol") or {}).values())
        and all(abs(float(v)) <= 1e-30 for v in (result.get("input_stock_mol_kgw") or {}).values()),
        {"stock_source": result.get("stock_source")})
    fsp = result.get("feed_solution_package") or {}
    entry_ok = bool(fsp.get("entry")) and Path(fsp.get("entry")).is_file()
    sha_ok = bool(fsp.get("system_sha256"))
    if recipe.get("system") is not None:
        sha_ok = sha_ok and fsp.get("system_sha256") == recipe.get("system")
    add("independent_feed_solution_package",
        result.get("group") == f"feed-{fluid}" and entry_ok and sha_ok
        and fsp.get("background") == (plan.get("model") or {}).get("background", "NaCl"),
        {"group": result.get("group"), "entry": fsp.get("entry"),
         "entry_exists": entry_ok, "system_sha256": fsp.get("system_sha256"),
         "recipe_system": recipe.get("system")})
    liq = result.get("input_liquid_molality") or {}
    bad = []
    for k, v in (recipe.get("inventory") or {}).items():
        if k in liq:
            if not _close(liq[k], v, rel=1e-12, abs_=1e-25):
                bad.append((k, liq[k], v))
        else:
            # Missing supported key means the recipe element had zero/none.
            if abs(float(v)) > 1e-30:
                bad.append((k, None, v))
    for k, v in liq.items():
        if k not in (recipe.get("inventory") or {}) and abs(float(v)) > 1e-30:
            bad.append((k, v, 0.0))
    add("feed_liquid_matches_recipe", not bad,
        {"mismatch": bad[:10], "recipe_keys": sorted((recipe.get("inventory") or {}).keys())})
    fce = result.get("formal_contact_equivalence") or {}
    add("feed_formal_package_not_group_contact",
        bool(fce.get("uses_feed_solution_package"))
        and bool(fce.get("uses_formal_geometry"))
        and bool(fce.get("uses_formal_layout"))
        and not bool(fce.get("uses_formal_groups"))
        and not bool(fce.get("uses_initial_contact_inputs")),
        fce)
    add("no_formal_writes",
        not result.get("writes_formal_a0") and not result.get("writes_files"))
    if solve:
        add("feed_chem_solved_ok", result.get("ok") and result.get("check_ok"),
            {"pH": result.get("pH"), "errors": result.get("errors")})
        add("feed_solid_dc_empty", result.get("DC", {}).get("solid") == [],
            {"solid_dc_len": len(result.get("DC", {}).get("solid") or [])})
        if recipe.get("pH") is not None and result.get("pH") is not None:
            add("feed_pH_matches_recipe_pH",
                _close(result.get("pH"), recipe.get("pH"), rel=1e-6, abs_=1e-6),
                {"preview": result.get("pH"), "recipe": recipe.get("pH")})
    add("input_spec_unchanged", _sha_spec(spec) == before)
    return dict(ok=all(c["ok"] for c in checks), checks=checks,
                errors=[f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]],
                preview=_compact_preview(result))


def compare_exchange_panel(audit, spec, *, stage=0, domain="mobile", cell_id=0,
                           solve=False):
    """Verify whole-domain hypothetical exchange diagnostic against formal groups."""
    before = _sha_spec(spec)
    plan_work = deepcopy(spec["gem_ct"])
    if not (plan_work.get("model") or {}).get("request"):
        plan_work["model"]["request"] = "offline-exchange-preview-check"
    grid = Grid(plan_work)
    layout = grid.layout
    n = int(layout.n_mobile)
    if domain == "film":
        hits = np.flatnonzero(np.asarray(layout.cells) == int(cell_id))
        if len(hits) != 1:
            return dict(ok=False, errors=[f"cell {cell_id} is not a film parent"],
                        checks=[], preview=None)
        row = n + int(hits[0])
    else:
        row = int(cell_id)
    shared = ReactionOwners.from_material(grid.reference, layout, grid.target).shared_body_capacity()
    stages = spec.get("stages") or []
    fluid = stages[stage].get("fluid")
    waters = plan_work.get("waters") or {}
    recipe = waters.get(fluid) or {}
    inventory = recipe.get("inventory") or {}
    axes = [k for k, v in inventory.items() if isinstance(v, (int, float)) and v > 0]
    parts = gem_design.groups(grid.reference, layout, shared, plan_work["initial"],
                              plan_work["table"], axes)
    name_for_row = None
    for key, rows in parts.items():
        if row in set(int(x) for x in rows):
            name_for_row = gem_design.partition_name(key)
            break
    volume = float(layout.volume_m3[row])
    dose = volume / float(recipe.get("solution_m3") or 1.0)
    aq = grid.vectors[fluid] * (1000.0 * volume)
    result = md.preview_cell(spec, stage, domain, None, cell_id,
                             solve=bool(solve), panel="exchange")
    checks = []; errors = []
    add = lambda n, ok, d=None: _add(checks, n, ok, d)
    add("preview_ok", result.get("ok"), result.get("errors"))
    add("panel_exchange_hypothetical",
        result.get("panel") == "exchange"
        and (result.get("water_source") or {}).get("kind") == "hypothetical_exchange"
        and (result.get("water_source") or {}).get("fluid_key") == fluid,
        {"panel": result.get("panel"),
         "water_source": result.get("water_source")})
    add("exchange_group_matches_independent_partition",
        result.get("group") == name_for_row and name_for_row in (plan_work.get("systems") or {}),
        {"preview": result.get("group"), "computed": name_for_row})
    add("exchange_dose_volume_over_solution",
        _close(result.get("free_water_kg"), dose, rel=1e-13, abs_=0),
        {"preview": result.get("free_water_kg"), "independent": dose})
    # Input aqueous molalities match feed water recipe; solid stock matches shared ledger.
    liq = result.get("input_liquid_molality") or {}
    bad_liq = []
    for k, v in liq.items():
        expected = float(inventory.get(k, 0.0))
        if abs(float(v) - expected) > 1e-11 * max(abs(expected), abs(float(v)), 1e-25):
            bad_liq.append((k, v, expected))
    add("exchange_liquid_matches_feed_recipe", not bad_liq, {"mismatch": bad_liq[:10]})
    keys = list(grid.keys)
    phases = list(grid.phases)
    permissions = list((plan_work.get("permissions") or {}).get(name_for_row) or [])
    stock_expected = {}
    # Map model phase labels to table species keys exactly as preview_cell does.
    key_by_label = {}
    for r in (plan_work.get("table") or {}).get("species") or []:
        key_by_label.setdefault(r.get("label"), r.get("key"))
        key_by_label.setdefault(r.get("key"), r.get("key"))
    for p in permissions:
        idx = phases.index(p)
        stock_expected[key_by_label.get(p, p)] = float(shared.stock[row, idx])
    got_stock = {k: float(v) for k, v in (result.get("input_solid_mol") or {}).items()}
    bad_stock = [k for k in set(stock_expected) | set(got_stock)
                 if not _close(got_stock.get(k, 0.0), stock_expected.get(k, 0.0),
                               rel=1e-10, abs_=1e-28)]
    add("exchange_solid_matches_initial_shared_stock", not bad_stock,
        {"expected_keys": sorted(stock_expected), "preview_keys": sorted(got_stock),
         "mismatch": bad_stock[:10]})
    common_pore = float(grid.reference.pore()[int(cell_id), int(grid.site)])
    add("exchange_common_pore_matches",
        _close((result.get("volume_constraint") or {}).get("common_pore_volume_m3"),
               common_pore, rel=1e-12, abs_=1e-30),
        {"preview": (result.get("volume_constraint") or {}).get("common_pore_volume_m3"),
         "independent": common_pore})
    add("exchange_stock_source_formal",
        (result.get("stock_source") or {}).get("kind") == "formal_shared_stock")
    fce = result.get("formal_contact_equivalence") or {}
    add("exchange_formal_groups_not_feed_or_initial_transport",
        bool(fce.get("uses_formal_geometry")) and bool(fce.get("uses_formal_layout"))
        and bool(fce.get("uses_formal_groups")) and bool(fce.get("uses_formal_shared_body_capacity"))
        and not bool(fce.get("uses_feed_solution_package"))
        and not bool(fce.get("uses_initial_contact_inputs")),
        fce)
    add("exchange_note_diagnostic_not_transport",
        "未进行输运" in str((result.get("water_source") or {}).get("note", ""))
        or "假想" in str((result.get("water_source") or {}).get("note", "")),
        (result.get("water_source") or {}).get("note"))
    add("no_formal_writes",
        not result.get("writes_formal_a0") and not result.get("writes_files"))
    add("input_spec_unchanged", _sha_spec(spec) == before)
    return dict(ok=all(c["ok"] for c in checks), checks=checks,
                errors=[f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]],
                preview=_compact_preview(result))


def check_missing_exchange_package(audit, spec, *, stage=0, domain="film",
                                   cell_id=None):
    """A missing exchange partition must fail closed with exact situation/group."""
    before = _sha_spec(spec)
    plan_work = deepcopy(spec["gem_ct"])
    if not (plan_work.get("model") or {}).get("request"):
        plan_work["model"]["request"] = "offline-exchange-missing-check"
    grid = Grid(plan_work)
    layout = grid.layout
    n = int(layout.n_mobile)
    if cell_id is None:
        reps = audit.get("representatives") or {}
        cell_id = int((reps.get("film_parent") or {}).get("cell_id",
                      int(layout.cells[0]) if len(layout.cells) else 0))
    if domain == "film":
        hits = np.flatnonzero(np.asarray(layout.cells) == int(cell_id))
        if len(hits) != 1:
            return dict(ok=False, errors=[f"cell {cell_id} is not a film parent"],
                        checks=[], preview=None)
        row = n + int(hits[0])
    else:
        if not 0 <= int(cell_id) < n:
            return dict(ok=False, errors=[f"bad mobile cell {cell_id}"],
                        checks=[], preview=None)
        row = int(cell_id)
    shared = ReactionOwners.from_material(grid.reference, layout, grid.target).shared_body_capacity()
    stages = spec.get("stages") or []
    if not (0 <= stage < len(stages)):
        return dict(ok=False, errors=[f"bad stage {stage}"], checks=[], preview=None)
    fluid = stages[stage].get("fluid")
    recipe = (plan_work.get("waters") or {}).get(fluid) or {}
    axes = [k for k, v in (recipe.get("inventory") or {}).items()
            if isinstance(v, (int, float)) and v > 0]
    parts = gem_design.groups(grid.reference, layout, shared, plan_work["initial"],
                              plan_work["table"], axes)
    group = None
    for key, rows in parts.items():
        if row in set(int(x) for x in rows):
            group = gem_design.partition_name(key)
            break
    result = md.preview_cell(spec, stage, domain, None, int(cell_id),
                             solve=False, panel="exchange")
    checks = []; errors = []
    add = lambda n, ok, d=None: _add(checks, n, ok, d)
    missing_expected = bool(group) and group not in (plan_work.get("systems") or {})
    add("exchange_package_is_missing_as_expected", missing_expected,
        {"group": group, "systems": sorted((plan_work.get("systems") or {}).keys())})
    loc = result.get("failure_location") or {}
    msg = " ".join(result.get("errors") or [])
    add("missing_exchange_fails_closed",
        not result.get("ok") and loc.get("location") == "partition_groups"
        and group is not None and group in msg and "原生包" in msg
        and "不能" in msg,
        {"errors": result.get("errors"), "failure_location": loc})
    add("missing_exchange_names_situation",
        loc.get("panel") == "exchange" and loc.get("domain") == domain
        and loc.get("stage") == stage and int(loc.get("cell_id", -1)) == int(cell_id)
        and loc.get("fluid") == fluid and loc.get("group") == group,
        {"expected": dict(panel="exchange", domain=domain, stage=stage,
                          cell_id=cell_id, fluid=fluid, group=group),
         "failure_location": loc})
    names = result.get("computed_partition_names") or loc.get("computed_partition_names") or []
    add("computed_groups_reported", group in names,
        {"computed_partition_names": names})
    add("no_formal_writes",
        not result.get("writes_formal_a0") and not result.get("writes_files"))
    add("input_spec_unchanged", _sha_spec(spec) == before)
    return dict(ok=all(c["ok"] for c in checks), checks=checks,
                errors=[f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]],
                expected_group=group, preview=_compact_preview(result))


def check_distinct_stage_points(spec, *, directory, stage_a=1, t_a=295.0, p_a=19e6,
                                stage_b=2, t_b=290.0, p_b=18e6, solve=False):
    """Two different stage points need two keys; attaching only one fails closed."""
    before = _sha_spec(spec)
    modified = deepcopy(spec)
    stages = modified.get("stages") or []
    if not (0 <= stage_a < len(stages) and 0 <= stage_b < len(stages)
            and stage_a != stage_b):
        return dict(ok=False, errors=["bad distinct stage selection"], checks=[])
    stages[stage_a].update(temperature_C=float(t_a), pressure_Pa=float(p_a))
    stages[stage_b].update(temperature_C=float(t_b), pressure_Pa=float(p_b))
    plan = modified["gem_ct"]
    key_a = gem_conditions.point_key(plan, float(t_a), float(p_a))
    key_b = gem_conditions.point_key(plan, float(t_b), float(p_b))
    point_dir = Path(directory) / "point_a"
    if point_dir.exists():
        return dict(ok=False, errors=[f"point directory exists: {point_dir}"], checks=[])
    package_a = gem_conditions.compile_point(modified["gem_ct"], float(t_a), float(p_a),
                                             point_dir)
    with_a = deepcopy(modified)
    with_a["gem_ct"]["points"] = {key_a: package_a}
    ok_a = md.preview_cell(with_a, stage_a, "mobile", None, 0, solve=bool(solve),
                           panel="exchange")
    missing_b = md.preview_cell(with_a, stage_b, "mobile", None, 0, solve=False,
                                panel="exchange")
    checks = []; errors = []
    add = lambda n, ok, d=None: _add(checks, n, ok, d)
    add("distinct_point_keys", key_a != key_b, {"key_a": key_a, "key_b": key_b})
    add("point_a_preview_ok", ok_a.get("ok") and ok_a.get("point_key") == key_a,
        {"errors": ok_a.get("errors"), "point_key": ok_a.get("point_key")})
    loc = missing_b.get("failure_location") or {}
    msg = " ".join(missing_b.get("errors") or [])
    add("missing_point_b_fails_closed",
        not missing_b.get("ok") and loc.get("location") == "temperature_pressure_point"
        and missing_b.get("point_key") == key_b and "原生包" in msg,
        {"errors": missing_b.get("errors"), "failure_location": loc,
         "point_key": missing_b.get("point_key"), "expected_key": key_b})
    add("no_formal_writes",
        not ok_a.get("writes_formal_a0") and not ok_a.get("writes_files")
        and not missing_b.get("writes_formal_a0") and not missing_b.get("writes_files"))
    add("input_spec_unchanged", _sha_spec(spec) == before)
    return dict(ok=all(c["ok"] for c in checks), checks=checks,
                errors=[f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]],
                point_keys={str(stage_a): key_a, str(stage_b): key_b},
                preview_a=_compact_preview(ok_a),
                preview_b=_compact_preview(missing_b))


def check_same_stage_point_reuse(spec, *, directory, stage_indices=(0, 1),
                                 temperature_C=295.0, pressure_Pa=19e6,
                                 domain="mobile", cell_id=0, panel="exchange",
                                 solve=False):
    """One compiled point package is reused for stages sharing identical T/P."""
    before = _sha_spec(spec)
    modified = deepcopy(spec)
    stages = modified.get("stages") or []
    if not stage_indices or any(not (0 <= int(i) < len(stages)) for i in stage_indices):
        return dict(ok=False, errors=["bad stage selection"], checks=[])
    for i in stage_indices:
        stages[int(i)].update(temperature_C=float(temperature_C),
                              pressure_Pa=float(pressure_Pa))
    plan = modified["gem_ct"]
    key = gem_conditions.point_key(plan, float(temperature_C), float(pressure_Pa))
    point_dir = Path(directory) / "point"
    if point_dir.exists():
        return dict(ok=False, errors=[f"point directory exists: {point_dir}"], checks=[])
    package = gem_conditions.compile_point(modified["gem_ct"], float(temperature_C),
                                           float(pressure_Pa), point_dir)
    with_point = deepcopy(modified)
    with_point["gem_ct"]["points"] = {key: package}
    checks = []; errors = []
    add = lambda n, ok, d=None: _add(checks, n, ok, d)
    verify_ok = True; verify_err = None
    try:
        gem_conditions.verify_point(with_point["gem_ct"], key, float(temperature_C),
                                    float(pressure_Pa))
    except Exception as exc:
        verify_ok = False; verify_err = f"{type(exc).__name__}: {exc}"
    add("single_package_verified", verify_ok, {"error": verify_err, "key": key})
    previews = []
    for i in stage_indices:
        r = md.preview_cell(with_point, int(i), domain, None, int(cell_id),
                            solve=bool(solve), panel=panel)
        previews.append(_compact_preview(r))
        add(f"stage_{i}_preview_ok",
            r.get("ok") and r.get("point_key") == key
            and (r.get("point_kind") == ("initial" if panel == "initial" else "stage")),
            {"errors": r.get("errors"), "point_key": r.get("point_key"),
             "point_kind": r.get("point_kind")})
        if solve:
            add(f"stage_{i}_chem_ok",
                bool(r.get("check_ok")) and (r.get("residuals") or {}).get("passed"),
                {"pH": r.get("pH"), "residuals": r.get("residuals")})
        add(f"stage_{i}_no_writes",
            not r.get("writes_formal_a0") and not r.get("writes_files"))
    add("input_spec_unchanged", _sha_spec(spec) == before)
    return dict(ok=all(c["ok"] for c in checks), checks=checks,
                errors=[f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]],
                point_key=key, stage_indices=[int(i) for i in stage_indices],
                previews=previews)


def check_edge_panels(spec, audit):
    """Fail-closed preview behavior for out-of-range, no film and wrong material."""
    cases = []
    edge = audit.get("edge_cases") or {}
    before = _sha_spec(spec)
    definitions = [
        ("mobile_out_of_range", dict(stage=0, domain="mobile", cell_id=edge.get("out_of_range_cell"))),
        ("mobile_negative", dict(stage=0, domain="mobile", cell_id=-1)),
        ("film_no_film_cell", dict(stage=0, domain="film", cell_id=edge.get("no_film_cell"))),
        ("film_out_of_range_row", dict(stage=0, domain="film",
                                       cell_id=edge.get("out_of_range_film_row"))),
    ]
    wrong = edge.get("wrong_material") or {}
    if wrong.get("requested") is not None:
        definitions.append((
            "material_mismatch",
            dict(stage=0, domain="mobile", cell_id=int(wrong.get("cell", 0)),
                 material_label=str(wrong.get("requested")))))
    for name, kw in definitions:
        if kw.get("cell_id") is None:
            continue
        args = dict(kw)
        material_label = args.pop("material_label", None)
        domain = args.pop("domain"); cell = args.pop("cell_id"); stage = args.get("stage", 0)
        result = md.preview_cell(spec, stage, domain, material_label, cell, solve=False)
        errors = " ".join(result.get("errors") or [])
        if name in ("mobile_out_of_range", "mobile_negative"):
            expected = ("越界" in errors) and str(cell) in errors
            loc = (result.get("failure_location") or {}).get("location") == "ct_grid"
        elif name == "film_no_film_cell":
            expected = "膜" in errors or "film parent" in errors
            loc = (result.get("failure_location") or {}).get("location") == "film_parent"
        elif name == "film_out_of_range_row":
            is_out = ("越界" in errors and str(cell) in errors
                      and (result.get("failure_location") or {}).get("location") == "ct_grid")
            is_nonparent = (("膜" in errors or "film parent" in errors)
                            and (result.get("failure_location") or {}).get("location") == "film_parent")
            expected = bool(is_out or is_nonparent)
            loc = bool(is_out or is_nonparent)
        else:
            expected = ("不符" in errors and str(wrong.get("actual")) in errors
                        and str(wrong.get("requested")) in errors)
            loc = (result.get("failure_location") or {}).get("location") == "material_label"
        cases.append(dict(
            scenario=name, expected_failure=bool(expected and loc),
            ok=(not result.get("ok")) and expected and loc,
            cell_id=cell, domain=domain,
            failure_location=result.get("failure_location"),
            errors=result.get("errors"),
            writes_formal_a0=bool(result.get("writes_formal_a0")),
            writes_files=bool(result.get("writes_files"))))
    ok = all(c["ok"] and not c["writes_formal_a0"] and not c["writes_files"]
             for c in cases) and _sha_spec(spec) == before
    return dict(ok=ok, cases=cases,
                errors=[c["scenario"] for c in cases
                        if not (c["ok"] and not c["writes_formal_a0"] and not c["writes_files"])],
                input_spec_unchanged=(_sha_spec(spec) == before))


def check_thermal_point_panel(spec, *, stage_index, temperature_C, pressure_Pa,
                              directory, domain="mobile", cell_id=0, solve=True,
                              panel="exchange"):
    """Verify missing stage point fails closed, compile isolated point, re-export/readback."""
    before = _sha_spec(spec)
    modified = deepcopy(spec)
    stages = modified.get("stages") or []
    if not (0 <= stage_index < len(stages)):
        return dict(ok=False, errors=[f"bad stage {stage_index}"], checks=[])
    stages[stage_index]["temperature_C"] = float(temperature_C)
    stages[stage_index]["pressure_Pa"] = float(pressure_Pa)
    plan = modified["gem_ct"]
    key = gem_conditions.point_key(plan, float(temperature_C), float(pressure_Pa))
    # Before point package: preview must fail closed, never compute from old T/P.
    missing = md.preview_cell(modified, stage_index, domain, None, cell_id,
                              solve=False, panel=panel)
    missing_errors = " ".join(missing.get("errors") or [])
    missing_ok = (not missing.get("ok")
                  and (missing.get("failure_location") or {}).get("location")
                  == "temperature_pressure_point"
                  and "原生包" in missing_errors
                  and missing.get("point_key") == key
                  and not missing.get("writes_formal_a0")
                  and not missing.get("writes_files"))
    point_dir = Path(directory) / "point"
    if point_dir.exists():
        return dict(ok=False, errors=[f"point directory already exists: {point_dir}"],
                    checks=[])
    package = gem_conditions.compile_point(modified["gem_ct"], float(temperature_C),
                                           float(pressure_Pa), point_dir)
    probe = dict(modified["gem_ct"], points={key: package})
    verify_point_ok = True
    verify_point_error = None
    try:
        gem_conditions.verify_point(probe, key, float(temperature_C), float(pressure_Pa))
    except Exception as exc:  # record exact failure; do not hide
        verify_point_ok = False
        verify_point_error = f"{type(exc).__name__}: {exc}"
    with_point = deepcopy(modified)
    with_point["gem_ct"]["points"] = {key: package}
    result = md.preview_cell(with_point, stage_index, domain, None, cell_id,
                             solve=bool(solve), panel=panel)
    checks = []; errors = []
    add = lambda n, ok, d=None: _add(checks, n, ok, d)
    add("missing_point_fails_closed", missing_ok,
        {"errors": missing.get("errors"), "failure_location": missing.get("failure_location"),
         "point_key": missing.get("point_key"), "expected_key": key})
    add("point_package_compiled_isolated",
        Path(package["template"]["binding"]["entry"]).is_file()
        and package["table"]["T_K"] == float(temperature_C) + 273.15
        and package["table"]["P_Pa"] == float(pressure_Pa),
        {"template_entry": package["template"]["binding"]["entry"]})
    add("point_package_cold_verify_point", verify_point_ok,
        {"error": verify_point_error, "key": key})
    add("preview_with_point_ok", result.get("ok"), result.get("errors"))
    add("point_kind_and_key",
        result.get("point_kind") == "stage" and result.get("point_key") == key,
        {"point_kind": result.get("point_kind"), "point_key": result.get("point_key")})
    add("native_table_uses_stage_point",
        _close(result.get("native_T_K"), float(temperature_C) + 273.15, rel=0, abs_=1e-9)
        and _close(result.get("native_P_Pa"), float(pressure_Pa), rel=0, abs_=1e-3),
        {"native_T_K": result.get("native_T_K"), "native_P_Pa": result.get("native_P_Pa")})
    if solve:
        add("preview_temperature_matches_stage",
            bool(result.get("temperature_matches_stage"))
            and _close(result.get("temperature_C"), float(temperature_C), rel=0, abs_=1e-6)
            and _close(result.get("pressure_Pa"), float(pressure_Pa), rel=0, abs_=1e-3),
            {"temperature_C": result.get("temperature_C"),
             "pressure_Pa": result.get("pressure_Pa")})
        add("preview_chemistry_ok", result.get("check_ok")
            and (result.get("residuals") or {}).get("passed"),
            {"pH": result.get("pH"), "residuals": result.get("residuals")})
    add("no_formal_writes",
        not result.get("writes_formal_a0") and not result.get("writes_files"))
    add("input_spec_unchanged", _sha_spec(spec) == before)
    return dict(ok=all(c["ok"] for c in checks), checks=checks,
                errors=[f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]],
                point_key=key, point_directory=str(point_dir),
                missing_point=dict(ok=missing_ok, errors=missing.get("errors"),
                                   failure_location=missing.get("failure_location")),
                preview=_compact_preview(result))
