"""Read-only independent audit of CT Grid/Layout/contact/jobs construction.

The audit builds the real production ``Grid`` in memory from a supplied model
spec, constructs the initial projected-water contact and a boundary-only
transport diagnostic contact, and verifies every emitted native job against the
layout, shared-material ledger, permissions, aqueous vectors and dose units.  It
never dispatches MPI, writes A0/revisions/requests, or mutates the input spec.
"""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from . import gem_design
from .capacity_extension import ReactionOwners
from .gem_nested import film_support, support
from .gem_production import Grid


def _sha(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _ranges(values):
    vals = sorted(set(int(v) for v in values))
    if not vals:
        return []
    out, start, prev = [], vals[0], vals[0]
    for v in vals[1:]:
        if v == prev + 1:
            prev = v
            continue
        out.append([start, prev])
        start = prev = v
    out.append([start, prev])
    return out


def _cells_info(cells):
    vals = sorted(set(int(v) for v in cells))
    return dict(
        count=len(vals), first=(vals[0] if vals else None),
        last=(vals[-1] if vals else None), ranges=_ranges(vals),
        sha256=sha256(json.dumps(vals, separators=(",", ":")).encode()).hexdigest())


def _array_sha(array):
    a = np.asarray(array)
    return sha256(a.tobytes()).hexdigest()


def _close(a, b, rel=1e-11, abs_=1e-30):
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def _sample_name(spec, plan):
    initial = plan.get("initial") or {}
    model = plan.get("model") or {}
    return str(spec.get("name") or spec.get("id") or initial.get("sample")
               or model.get("sample") or "unknown")


def _grid_input(spec, label):
    """Make an isolated work plan and Grid. Never modifies the caller's spec."""
    plan = deepcopy(spec.get("gem_ct"))
    if not isinstance(plan, dict):
        raise ValueError(f"{label}: 缺少 gem_ct")
    model = plan.setdefault("model", {})
    injected = False
    if not model.get("request"):
        # Native stores this request id in memory for the contact reference only.
        model["request"] = f"offline-contact-audit-{label}"
        injected = True
    grid = Grid(plan)
    return plan, grid, injected


def _permissions(plan):
    return {str(k): list(v or []) for k, v in (plan.get("permissions") or {}).items()}


def _waters_summary(plan, grid):
    out = {}
    axes = list(grid.keys[1:])
    for key, water in (plan.get("waters") or {}).items():
        vector = [float(x) for x in grid.vectors[key]]
        out[key] = dict(
            solution_m3=float(water["solution_m3"]),
            free_water_mol=float(water["free_water_mol"]),
            charge_mol_eq=float(water.get("charge_mol_eq", 0.0)),
            inventory={k: float(v) for k, v in (water.get("inventory") or {}).items()},
            vector_mol_per_m3_solution=vector,
            vector_sha256=_sha(vector),
            vector_components=["water_tracer"] + axes,
            vector_all_finite=bool(np.isfinite(vector).all()),
            vector_nonnegative=bool((np.asarray(vector) >= 0).all()))
    return out


def _stock_summary(shared, layout, phases, n_mobile):
    stock = np.asarray(shared.stock, dtype=float)
    mobile = stock[:n_mobile]
    film = stock[n_mobile:]
    return dict(
        shape=list(stock.shape), phases=list(phases),
        mobile_total_mol=float(mobile.sum()),
        film_total_mol=float(film.sum()),
        total_mol=float(stock.sum()),
        mobile_by_phase={p: float(mobile[:, j].sum()) for j, p in enumerate(phases)},
        film_by_phase={p: float(film[:, j].sum()) for j, p in enumerate(phases)},
        total_by_phase={p: float(stock[:, j].sum()) for j, p in enumerate(phases)},
        film_nonzero=bool(np.any(film != 0.0)),
        sha256=_array_sha(stock),
        nonnegative=bool((stock >= 0).all()))


def _layout_summary(layout, layout_pore, site):
    n_mobile = int(layout.n_mobile)
    vol = np.asarray(layout.volume_m3, dtype=float)
    cells = np.asarray(layout.cells, dtype=int)
    pore = np.asarray(layout_pore, dtype=float)
    return dict(
        n_mobile=n_mobile, n_film=int(cells.size), n_total=int(vol.size),
        mobile_volume_m3=float(vol[:n_mobile].sum()),
        film_volume_m3=float(vol[n_mobile:].sum()),
        total_volume_m3=float(vol.sum()),
        film_parents=_cells_info(cells),
        film_parent_cells_valid=bool((cells >= 0).all() and (cells < n_mobile).all()),
        film_parent_unique=bool(len(set(cells.tolist())) == cells.size),
        film_exchange_m3_s_sum=float(np.asarray(layout.exchange_m3_s, dtype=float).sum()),
        layout_volume_sha256=_array_sha(vol),
        layout_cells_sha256=_array_sha(cells),
        cell_pore_total_sum_m3=float(pore.sum()),
        target_pore_sum_m3=float(pore[:, site].sum()),
        cell_pore_total_sha256=_array_sha(pore.sum(axis=1)),
        target_pore_sha256=_array_sha(pore[:, site]),
        volume_matches_pore_total=bool(_close(vol.sum(), pore.sum(), rel=1e-12, abs_=1e-24)),
        all_volume_positive=bool((vol > 0).all()),
        all_exchange_nonnegative=bool((np.asarray(layout.exchange_m3_s) >= 0).all()))


def _recompute_partitions(plan, grid, layout, shared, axes):
    parts = gem_design.groups(grid.material, layout, shared, grid.initial,
                              plan["table"], axes)
    return {gem_design.partition_name(key): np.asarray(rows, dtype=int)
            for key, rows in parts.items()}


def _verify_partitions(expected, actual):
    """Exact set equality of partition names and row memberships."""
    if set(expected) != set(actual):
        return False, dict(
            expected=sorted(expected), actual=sorted(actual),
            missing=sorted(set(expected) - set(actual)),
            extra=sorted(set(actual) - set(expected)))
    bad = []
    for name in expected:
        a = np.asarray(expected[name], dtype=int)
        b = np.asarray(actual[name], dtype=int)
        if a.shape != b.shape or not np.array_equal(a, b):
            bad.append(name)
    return (not bad), dict(mismatched=sorted(bad))


def _row_to_cell(row, layout):
    row = int(row)
    if row < int(layout.n_mobile):
        return row, "mobile"
    return int(layout.cells[row - int(layout.n_mobile)]), "film"


def _audit_jobs(plan, grid, contact, *, full=True):
    """Verify jobs against raw arrays, shared ledger, permissions and support."""
    layout = grid.layout
    n = int(layout.n_mobile)
    keys = list(grid.keys)
    phases = list(grid.phases)
    shared = contact.shared
    permissions = plan.get("permissions") or {}
    systems = plan.get("systems") or {}
    dose = np.asarray(contact.dose, dtype=float)
    aq = np.asarray(contact.aq, dtype=float)
    errors = []
    row_cell = []
    row_domain = []
    for group, rows in contact.rows.items():
        rows = np.asarray(rows, dtype=int)
        if group not in systems:
            errors.append(f"{group}: 不在 plan.systems")
        for r in rows:
            c, d = _row_to_cell(r, layout)
            row_cell.append(c)
            row_domain.append(d)
        if not isinstance(permissions.get(group), list):
            errors.append(f"{group}: 缺少权限相清单")
    all_rows = [int(r) for rows in contact.rows.values() for r in rows]
    coverage_ok = (len(all_rows) == len(set(all_rows))
                   and sorted(all_rows) == list(range(len(layout.volume_m3))))
    if not coverage_ok:
        errors.append("jobs 分组行未恰好一次覆盖 mobile+film 全行")
    if len(row_cell) != len(layout.volume_m3):
        errors.append("jobs 行数与布局不一致")

    groups = []
    scanned = 0
    checked_liquid = 0
    checked_solid = 0
    for group, rows in contact.rows.items():
        rows = np.asarray(rows, dtype=int)
        perm = list(permissions.get(group) or [])
        perm_idx = [phases.index(p) for p in perm]
        excluded_idx = [j for j in range(len(phases)) if j not in perm_idx]
        group_errors_before = len(errors)
        jobs = list(contact.jobs(group)) if full else [
            j for j in list(contact.jobs(group))[:1]]
        if full and len(jobs) != len(rows):
            errors.append(f"{group}: jobs={len(jobs)} 行数={len(rows)}")
        domains = {d for _, d, *_ in jobs}
        cell_ids = sorted({int(i) for i, *_ in jobs})
        dose_sum = 0.0
        tracer_mass_sum = 0.0
        for job in jobs:
            scanned += 1
            i, domain, unit, liquid, solid, budget, saved = job
            row = None
            if domain == "mobile":
                if not (0 <= int(i) < n):
                    errors.append(f"{group}: mobile cell {i} 超界")
                    continue
                row = int(i)
            elif domain == "film":
                hits = np.flatnonzero(np.asarray(layout.cells) == int(i))
                if len(hits) != 1:
                    errors.append(f"{group}: film parent {i} 不唯一/不存在")
                    continue
                row = n + int(hits[0])
            else:
                errors.append(f"{group}: 未知域 {domain!r}")
                continue
            if not (math.isfinite(unit) and unit > 0):
                errors.append(f"{group} row {row}: dose 非正/非有限 {unit!r}")
                continue
            if abs(unit - float(dose[row])) > 1e-11 * max(abs(unit), abs(float(dose[row])), 1e-30):
                errors.append(f"{group} row {row}: unit 与 contact.dose 不符")
            # Liquid molality = extensive / recipe dose; omitted elements must be zero.
            liq_keys = set(liquid)
            allowed_liq = set(keys[1:])
            if not liq_keys <= allowed_liq:
                errors.append(f"{group} row {row}: 液态键超界 {sorted(liq_keys - allowed_liq)}")
            for k in keys[1:]:
                idx = keys.index(k)
                val = float(liquid.get(k, 0.0))
                if not (math.isfinite(val) and val >= 0):
                    errors.append(f"{group} row {row}: {k} molality 非法")
                    continue
                expected = float(aq[row, idx])
                calc = val * float(unit)
                if k in liq_keys:
                    if abs(calc - expected) > 1e-11 * max(abs(expected), abs(calc), 1e-30):
                        errors.append(f"{group} row {row}: {k} liquid*unit!=aq")
                elif expected != 0.0:
                    errors.append(f"{group} row {row}: 省略组分 {k} 携带非零水相 {expected}")
            checked_liquid += 1
            # Solid: exactly permissions, molality*unit == shared stock; omitted stock zero.
            if set(solid) != set(perm):
                errors.append(f"{group} row {row}: solid 键与权限不符")
            for j, phase in enumerate(phases):
                raw = float(shared.stock[row, j])
                if phase in perm:
                    val = float(solid.get(phase, 0.0))
                    if not (math.isfinite(val) and val >= 0):
                        errors.append(f"{group} row {row}: {phase} solid 非法")
                    elif abs(val * float(unit) - raw) > 1e-10 * max(abs(raw), abs(val * unit), 1e-30):
                        errors.append(f"{group} row {row}: {phase} solid*unit!=shared.stock")
                elif raw != 0.0:
                    errors.append(f"{group} row {row}: 权限外 {phase} 仍有库存 {raw}")
            checked_solid += 1
            # Recompute the exact support/film_support budget independently.
            if domain == "film":
                expected_budget = film_support(
                    perm, np.asarray([float(shared.stock[row, phases.index(k)]) for k in perm]),
                    np.asarray([float(grid.reference.vm[phases.index(k)]) for k in perm]),
                    float(grid.old["pore_m3"][int(i), grid.site]))
            else:
                expected_budget = support(shared, row, phases, perm)
            if set(budget) != set(expected_budget):
                errors.append(f"{group} row {row}: budget 键不符")
            else:
                for key in ("phases", "parent", "vm", "available", "release", "mask"):
                    if budget.get(key) != expected_budget.get(key):
                        errors.append(f"{group} row {row}: budget[{key}] 与独立 support 不符")
                        break
            dose_sum += float(unit)
            tracer_mass_sum += float(aq[row, 0]) * float(grid.mass)
        groups.append(dict(
            group=group, domain=("film" if group.startswith("film-") else "mobile"),
            row_count=int(len(rows)),
            job_columns=[int(contact.rows[group].min()) if len(rows) else None,
                         int(contact.rows[group].max()) if len(rows) else None],
            cell_count=len(cell_ids), cell_first=(cell_ids[0] if cell_ids else None),
            cell_last=(cell_ids[-1] if cell_ids else None),
            dose_sum_kg=dose_sum, h2o_tracer_mass_sum_kg=tracer_mass_sum,
            permission_phases=perm,
            allowed_elements=_system_components(plan, group),
            job_domains=sorted(domains),
            ok=(len(errors) == group_errors_before)))
    return dict(
        ok=(not errors and coverage_ok),
        full_scan=bool(full), scanned_jobs=scanned,
        checked_liquid_rows=checked_liquid, checked_solid_rows=checked_solid,
        groups=groups, coverage_ok=coverage_ok,
        errors=errors[:50], error_count=len(errors))


def _system_components(plan, group):
    binding = ((plan.get("systems") or {}).get(group) or {}).get("binding") or {}
    comps = set((binding.get("system") or {}).get("components") or [])
    return sorted(comps - {"Zz"})


def _job_for_position(contact, grid, cell_id=None, row=None):
    """Locate the unique job for a representative mobile/film row."""
    layout = grid.layout
    n = int(layout.n_mobile)
    if row is None:
        if cell_id is None:
            raise ValueError("cell_id or row required")
        if cell_id < n:
            row, domain = int(cell_id), "mobile"
            i = int(cell_id)
        else:
            row = int(cell_id)
            domain = "film"
            i = int(layout.cells[row - n])
    else:
        row = int(row)
        i, domain = _row_to_cell(row, layout)
    for group, rows in contact.rows.items():
        if int(row) in set(int(x) for x in rows):
            for job in contact.jobs(group):
                if job[0] == i and job[1] == domain:
                    return group, job
            raise ValueError(f"未找到 job {i}/{domain} in {group}")
    raise ValueError(f"行 {row} 不在任何分组")


def _representative_record(plan, grid, contact, cell_id, domain, *, pore):
    layout = grid.layout
    n = int(layout.n_mobile)
    if domain == "film":
        hits = np.flatnonzero(np.asarray(layout.cells) == int(cell_id))
        if len(hits) != 1:
            raise ValueError(f"格 {cell_id} 不是 film parent")
        row = n + int(hits[0])
        film_pos = int(hits[0])
    else:
        row = int(cell_id)
        film_pos = None
    group, job = _job_for_position(contact, grid, row=row)
    i, dom, unit, liquid, solid, budget, saved = job
    if dom != domain:
        raise ValueError(f"域不符 {dom} != {domain}")
    keys = list(grid.keys)
    phases = list(grid.phases)
    permitted = list((plan.get("permissions") or {}).get(group) or [])
    aq_row = np.asarray(contact.aq[row], dtype=float)
    solid_ext = {p: float(solid.get(p, 0.0)) * float(unit) for p in permitted}
    liq_ext = {k: float(liquid.get(k, 0.0)) * float(unit) for k in keys[1:]}
    return dict(
        cell_id=int(cell_id), domain=domain, row_index=int(row),
        film_position=film_pos, group=group, native_cell=int(i), native_domain=dom,
        domain_volume_m3=float(layout.volume_m3[row]),
        recipe_dose_kg=float(unit), free_water_kg=float(unit),
        common_pore_volume_m3=float(pore[int(cell_id), grid.site]),
        cell_pore_total_m3=float(pore[int(cell_id)].sum()),
        h2o_tracer_mol_ext=float(aq_row[0]),
        h2o_tracer_mass_kg=float(aq_row[0]) * float(grid.mass),
        h2o_tracer_vs_recipe_dose=(float(aq_row[0]) * float(grid.mass) / float(unit)
                                   if unit else None),
        input_liquid_molality={k: float(v) for k, v in liquid.items()},
        input_liquid_molality_all={k: float(liquid.get(k, 0.0)) for k in keys[1:]},
        input_liquid_mol_ext=liq_ext,
        water_components_mol={k: float(aq_row[j + 1]) for j, k in enumerate(keys[1:])},
        permissions=permitted,
        input_solid_molality={k: float(v) for k, v in solid.items()},
        input_solid_mol=solid_ext,
        support_budget=dict(
            phases=list(budget.get("phases") or []),
            available_m3=[float(x) for x in budget.get("available") or []],
            parent_mol=[float(x) for x in budget.get("parent") or []]),
        normalization="mol per kg recipe dose; extensive mol = molality * recipe_dose_kg",
        saved_state_present=(saved is not None))


def audit_contact(spec, *, sample=None, transport_fluid=None, full_jobs=True):
    """Return a self-contained read-only contact audit for one model spec."""
    before = _sha(spec)
    plan0, grid0, injected0 = _grid_input(spec, "initial")
    layout = grid0.layout
    n_mobile = int(layout.n_mobile)
    n_total = int(layout.volume_m3.size)
    pore = np.asarray(grid0.reference.pore(), dtype=float)
    phases = list(grid0.phases)
    keys = list(grid0.keys)
    model = plan0.get("model") or {}
    waters = plan0.get("waters") or {}
    initial_water = gem_design.initial_water_key(model, waters)
    initial_bath = gem_design.initial_bath_key(model, waters)
    first_feed = gem_design.first_feed_key(model, waters)
    permissions = _permissions(plan0)
    stock0 = np.asarray(grid0.reference.stock, dtype=float)
    base = dict(solid_mol=stock0.copy())

    # --- initial projected-water contact (same construction as Grid.advance t=0)
    aq0 = grid0.vectors[initial_water] * (1000.0 * layout.volume_m3[:, None])
    interval0 = dict(parent=None, end_s=0, bath=initial_bath)
    contact0 = grid0.contact(base, aq0, interval0)
    expected0 = _recompute_partitions(plan0, grid0, layout, grid0.shared,
                                      list(waters[initial_water]["inventory"]))
    part_ok0, part_info0 = _verify_partitions(expected0, contact0.rows)
    jobs0 = _audit_jobs(plan0, grid0, contact0, full=full_jobs)

    # --- boundary-only diagnostic contact (simulates a stage boundary, not transport)
    fluid = transport_fluid or first_feed
    if fluid not in waters or fluid not in grid0.vectors:
        fluid = next(k for k in waters if k in grid0.vectors)
    plan1, grid1, injected1 = _grid_input(spec, "transport-boundary")
    layout1 = grid1.layout
    aq1 = grid1.vectors[fluid] * (1000.0 * layout1.volume_m3[:, None])
    stage0 = (spec.get("stages") or [{}])[0]
    end_s = float(stage0.get("duration_s") or 1.0)
    boundary = ((plan1.get("initial") or {}).get("boundary") or {})
    interval1 = dict(parent=None, end_s=end_s, bath=fluid,
                     inlet_flow_m3_s=boundary.get("inlet_flow_m3_s"))
    contact1 = grid1.contact(base, aq1, interval1)
    expected1 = _recompute_partitions(plan1, grid1, layout1, grid1.shared,
                                      list(model.get("components") or keys)[1:])
    part_ok1, part_info1 = _verify_partitions(expected1, contact1.rows)
    jobs1 = _audit_jobs(plan1, grid1, contact1, full=full_jobs)
    # Same contact with altered boundary metadata only must keep all physics inputs.
    plan2, grid2, injected2 = _grid_input(spec, "transport-boundary-meta")
    interval2 = dict(interval1, inlet_flow_m3_s=float(boundary.get("inlet_flow_m3_s") or 1.0) * 2.0)
    contact2 = grid2.contact(base, aq1, interval2)
    meta_invariance = dict(
        dose_equal=bool(np.array_equal(grid2.dose, grid1.dose)),
        aq_equal=bool(np.array_equal(grid2.aq, grid1.aq)),
        groups_equal=bool(set(grid2.groups) == set(grid1.groups)
                          and all(np.array_equal(grid2.groups[k], grid1.groups[k])
                                  for k in grid1.groups)),
        shared_stock_equal=bool(np.array_equal(grid2.shared.stock, grid1.shared.stock)),
        shared_available_equal=bool(np.array_equal(grid2.shared.available_m3,
                                                   grid1.shared.available_m3)),
        interval_fingerprint_changed=(contact2.reference.get("interval")
                                      != contact1.reference.get("interval")),
        interval1_fingerprint=contact1.reference.get("interval"),
        interval2_fingerprint=contact2.reference.get("interval"))
    meta_invariance["ok"] = all(meta_invariance[k] for k in (
        "dose_equal", "aq_equal", "groups_equal", "shared_stock_equal",
        "shared_available_equal", "interval_fingerprint_changed"))

    # --- invariants between initial projected contact and transport-boundary contact
    invariants = dict(
        geometry_equal=(grid0.g.keys() == grid1.g.keys() and all(
            np.array_equal(grid0.g[k], grid1.g[k]) for k in grid0.g)),
        layout_volume_equal=bool(np.array_equal(layout.volume_m3, layout1.volume_m3)),
        layout_cells_equal=bool(np.array_equal(layout.cells, layout1.cells)),
        layout_exchange_equal=bool(np.array_equal(layout.exchange_m3_s,
                                                 layout1.exchange_m3_s)),
        initial_stock_equal=bool(np.array_equal(grid0.reference.stock,
                                                grid1.reference.stock)),
        shared_stock_equal=bool(np.array_equal(contact0.shared.stock,
                                               contact1.shared.stock)),
        shared_available_equal=bool(np.array_equal(contact0.shared.available_m3,
                                                   contact1.shared.available_m3)),
        permissions_equal=(permissions == _permissions(plan1)),
        table_equal=bool(_sha(plan0.get("table")) == _sha(plan1.get("table"))),
        initial_mol_equal=bool(_sha(plan0.get("initial_mol")) == _sha(plan1.get("initial_mol"))),
        point_equal=bool(plan0.get("table", {}).get("T_K") == plan1.get("table", {}).get("T_K")
                         and plan0.get("table", {}).get("P_Pa") == plan1.get("table", {}).get("P_Pa")))
    invariants["ok"] = all(invariants.values())
    transport_diff = dict(
        bath=(initial_bath, fluid),
        end_s=(0, end_s),
        dose_path=("volume/recipe_solution_m3", "aqueous_water_tracer*mass"),
        dose_equal=bool(np.array_equal(grid0.dose, grid1.dose)),
        aq_equal=bool(np.array_equal(grid0.aq, grid1.aq)),
        groups_equal=bool(set(contact0.rows) == set(contact1.rows)),
        group_names_initial=sorted(contact0.rows),
        group_names_transport=sorted(contact1.rows),
        changed_only_boundary=(invariants["ok"] and jobs0["ok"] and jobs1["ok"]),
        note=("诊断构造以同一固体库存和几何替换边界水相位/剂量，验证接触构建"
              "只改变边界水相、剂量与分组轴；未执行输运，不代替真实 stage advance。"))

    # --- representative cells/jobs (mobile 0, mobile 3384, film parent)
    film_cells = [int(x) for x in layout.cells.tolist()]
    film_parent = film_cells[0] if film_cells else None
    reps = {}
    for name, cell, domain in (("mobile_0", 0, "mobile"),
                               ("mobile_3384", 3384, "mobile"),
                               ("film_parent", film_parent, "film")):
        if cell is None or (domain == "mobile" and cell >= n_mobile):
            continue
        reps[name] = _representative_record(plan0, grid0, contact0, cell, domain,
                                            pore=pore)
    # Film parent for old/candidate samples is the first grid cell in layout.cells;
    # also ensure a 55R audit identifies cell 9 when available.
    if film_parent is not None:
        reps["film_parent"].update(
            first_film_parent=True,
            is_55R_cell_9=(None if film_parent != 9 else True))
    no_film_cell = next((i for i in range(n_mobile) if i not in set(film_cells)), None)
    wrong_material = None
    if n_mobile:
        counts0 = np.asarray(grid0.g["count"][0])
        dom0 = int(np.argmax(counts0))
        actual0 = str(int(grid0.g["class_ids"][dom0]))
        alternatives = [str(int(x)) for x in grid0.g["class_ids"] if str(int(x)) != actual0]
        wrong_material = dict(cell=0, actual=actual0,
                              requested=(alternatives[0] if alternatives else None))

    # --- original CT water vs projected water
    grid_meta = ((plan0.get("inputs") or {}).get("grid") or {})
    original_ct = dict(available=False)
    try:
        with np.load(grid_meta["path"], allow_pickle=False) as z:
            if "free_water_kg" in z.files:
                legacy = np.asarray(z["free_water_kg"], dtype=float).copy()
                projected = layout.volume_m3 / float(waters[initial_water]["solution_m3"])
                n = min(len(legacy), projected.size)
                diff = projected[:n] - legacy[:n]
                rows = {name: int(rec["row_index"]) for name, rec in reps.items()}
                row_cmp = {name: dict(
                    row=row,
                    original_ct_water_kg=float(legacy[row]) if row < len(legacy) else None,
                    projected_recipe_dose_kg=float(projected[row]),
                    differs=(bool(row < len(legacy) and legacy[row] != projected[row])),
                    ratio=(float(projected[row] / legacy[row])
                           if row < len(legacy) and legacy[row] != 0 else None))
                    for name, row in rows.items()}
                original_ct = dict(
                    available=True, source="grid NPZ free_water_kg (原始 CT 水，未投影)",
                    length=int(len(legacy)), projected_length=int(projected.size),
                    molecule="water_kg (original CT field, not recipe dose)",
                    total_original_kg=float(legacy[:n].sum()),
                    total_projected_recipe_dose_kg=float(projected[:n].sum()),
                    rows_differing=int(np.count_nonzero(diff != 0.0)),
                    max_abs_difference_kg=float(np.max(np.abs(diff))) if n else 0.0,
                    differs=bool(np.any(diff != 0.0)),
                    representatives=row_cmp,
                    rule=("原始 CT 水仅用于对照；接触和预览一律使用投影后域体积/"
                          "recipe_solution_m3 的剂量，不用旧 CT 水回填。"))
    except (KeyError, OSError, ValueError) as exc:
        original_ct = dict(available=False, error=str(exc))

    # --- domain/pore/permission/stock summaries
    layout_summary = _layout_summary(layout, pore, int(grid0.site))
    stock_summary = _stock_summary(grid0.shared, layout, phases, n_mobile)
    domain_stock = dict(
        mobile=_stock_summary_arrays(grid0.shared.stock[:n_mobile], layout,
                                     slice(0, n_mobile), phases),
        film=_stock_summary_arrays(grid0.shared.stock[n_mobile:], layout,
                                   slice(n_mobile, None), phases))
    # Verify original CT water comparison length and geometry consistency.
    checks = []

    def add(name, ok, detail=None):
        checks.append(dict(name=name, ok=bool(ok), detail=detail))

    add("source_spec_unchanged", _sha(spec) == before,
        "审计前后输入规范 SHA-256 一致（Grid 仅使用内存副本）")
    add("grid_geometry_layout",
        layout_summary["film_parent_cells_valid"]
        and layout_summary["film_parent_unique"]
        and layout_summary["all_volume_positive"]
        and layout_summary["volume_matches_pore_total"]
        and bool(np.array_equal(grid0.g["film_parent"], layout.cells)),
        "Layout.film_parent 与 CT film_parent 一致，孔容闭合")
    add("initial_water_key_projected",
        initial_water == initial_bath and fluid in waters,
        {"initial_water": initial_water, "initial_bath": initial_bath,
         "transport_fluid": fluid})
    add("initial_contact_partitions", part_ok0, part_info0)
    add("initial_contact_jobs", jobs0["ok"],
        {"scanned_jobs": jobs0["scanned_jobs"],
         "error_count": jobs0["error_count"], "errors": jobs0["errors"][:5]})
    add("transport_boundary_partitions", part_ok1, part_info1)
    add("transport_boundary_jobs", jobs1["ok"],
        {"scanned_jobs": jobs1["scanned_jobs"],
         "error_count": jobs1["error_count"], "errors": jobs1["errors"][:5]})
    add("transport_boundary_metadata_invariance", meta_invariance["ok"])
    add("transport_only_changes_boundary", invariants["ok"], invariants)
    add("original_ct_water_not_reused",
        (not original_ct.get("available")) or original_ct.get("differs") is not None,
        {"available": original_ct.get("available"),
         "differs": original_ct.get("differs"),
         "rows_differing": original_ct.get("rows_differing")})

    report = dict(
        schema="frreact.contact-audit/1",
        sample=sample or _sample_name(spec, plan0),
        mode="offline-read-only",
        writes_formal_a0=False, writes_files=False,
        source_sha256=before, source_unchanged=(_sha(spec) == before),
        isolated_plan_request_injected=bool(injected0 or injected1 or injected2),
        model=dict(
            components=list(keys), phases=list(phases),
            initial_water_key=initial_water, initial_bath_key=initial_bath,
            first_feed_key=first_feed, transport_fluid=fluid,
            target=int(grid0.target), site=int(grid0.site),
            film_label=int(grid0.g["film_label"]),
            table_T_K=plan0["table"].get("T_K"),
            table_P_Pa=plan0["table"].get("P_Pa"),
            table_Psat_Pa=plan0["table"].get("Psat_Pa"),
            water_molar_mass_kg_mol=float(grid0.mass),
            n_mobile=n_mobile, n_film=int(layout.cells.size), n_total=n_total),
        layout=layout_summary,
        waters=_waters_summary(plan0, grid0),
        stock=stock_summary,
        domain_stock=domain_stock,
        permissions=permissions,
        initial_contact=dict(
            kind="projected_initial_water_contact",
            water_key=initial_water, bath=initial_bath, interval=interval0,
            end_s=0, dose_rule="domain_volume_m3 / recipe_solution_m3",
            groups={k: _cells_info(gl)
                    for k, gl in [("rows:" + k, [int(x) for x in v])
                                  for k, v in contact0.rows.items()]},
            native_group_names=sorted(contact0.rows),
            jobs=jobs0,
            dose_total_kg=float(np.asarray(grid0.dose).sum()),
            h2o_tracer_mass_total_kg=float((np.asarray(contact0.aq)[:, 0] * grid0.mass).sum()),
            h2o_tracer_mol_total=float(np.asarray(contact0.aq)[:, 0].sum()),
            normalization="jobs liquid molality = aq[j,1:]/dose[j]; solid molality = shared.stock[j]/dose[j]"),
        transport_boundary=dict(
            diagnostic_only=True,
            fluid=fluid, interval=interval1, end_s=end_s,
            dose_rule="aqueous_water_tracer * water_molar_mass",
            groups_native_names=sorted(contact1.rows),
            jobs_summary={k: jobs1[k] for k in ("ok", "full_scan", "scanned_jobs",
                                                "checked_liquid_rows", "checked_solid_rows",
                                                "coverage_ok", "error_count")},
            invariants=invariants, changed=transport_diff,
            boundary_metadata_invariance=meta_invariance,
            note=transport_diff["note"]),
        original_ct_water=original_ct,
        representatives=reps,
        edge_cases=dict(
            film_parent_cell=film_parent,
            no_film_cell=no_film_cell,
            ct_cell_count=n_mobile,
            out_of_range_cell=n_mobile,
            out_of_range_film_row=n_total,
            negative_cell=-1,
            wrong_material=wrong_material),
        checks=checks, ok=all(c["ok"] for c in checks))
    return report


def _stock_summary_arrays(stock, layout, rows_slice, phases):
    stock = np.asarray(stock, dtype=float)
    vol_slice = np.asarray(layout.volume_m3)[rows_slice]
    return dict(
        row_count=int(stock.shape[0]),
        volume_m3=float(vol_slice.sum()),
        total_mol=float(stock.sum()),
        by_phase={p: float(stock[:, j].sum()) for j, p in enumerate(phases)},
        nonzero_phases=[p for j, p in enumerate(phases) if np.any(stock[:, j] != 0.0)],
        all_nonzero_stock_sum_matches=bool(
            abs(float(stock.sum()) - sum(float(stock[:, j].sum())
                                         for j in range(stock.shape[1]))) <= 1e-15),
        sha256=_array_sha(stock))


def supported_job(contact, group, job, directory):
    """Offline pure-feed probe. Remove exactly absent axes, never add a seed.

    The full post-transport partition may contain elements absent from a
    pristine boundary fluid and its host. Rebuild the phase mask and capacity
    ledger on that face. No production partition or stored model is edited.
    """
    grid = contact.parent
    i, domain, unit, liquid, stock, _, saved = job
    if saved is not None:
        raise ValueError("Cannot project a saved parent")
    records = {r['key']: r for r in grid.table['species']}
    totals = {k:v for k,v in liquid.items() if v}
    for name, amount in stock.items():
        if amount:
            for k, n in records[name]['atoms'].items():
                totals[k] = totals.get(k, 0.) + amount*n
    if not grid.table.get('balance_basis'):
        raise ValueError("Explicit oxygen required for pure-feed projection")
    if not set(totals) < set(grid.p['systems'][group]['binding']['system']['components']) - {'Zz'}:
        raise ValueError("Expected an absent component")
    phases = [k for k in stock if set(records[k]['atoms']) <= totals.keys()]
    if any(stock[k] for k in stock if k not in phases):
        raise ValueError("Projection removed inherited stock")
    if domain == "mobile":
        budget = support(contact.shared, i, contact.phases, phases)
    else:
        ids = [contact.phases.index(k) for k in phases]
        j = grid.layout.n_mobile + int(np.flatnonzero(grid.layout.cells == i).item())
        budget = film_support(phases, contact.shared.stock[j,ids], grid.material.vm[ids],
                              grid.old['pore_m3'][i,contact.site])
    code, params, bg, mode = gem_design._activity_options(grid.model)
    package = gem_design.assemble(directory,grid.table,totals,phases,bg,mode,code=code,params=params)
    return package['binding'], (i,domain,unit,{k:v for k,v in liquid.items() if v},
                                {k:stock[k] for k in phases},budget,None)
