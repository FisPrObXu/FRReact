"""Native-voxel Darcy adapter for the existing conservative pressure graph.

This is NOT LBM or a resolved free-fluid solver. Arrays are ZYX, vector
components and face rates are +XYZ, all physical quantities are SI. No file,
project, queue or checkpoint is modified here. Caller owns source/hash custody.
"""
from numbers import Integral, Real

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

BACKEND = 'voxel_darcy_network'
MAX_NATIVE_UNKNOWNS = 200_000
MAX_ESTIMATED_MEMORY_BYTES = 2 * 1024**3
ROLE_CODES = {'': 0, 'porous_continuum': 1, 'impermeable_solid': 2, 'free_fluid': 3}
CAPABILITIES = {
    'backend': BACKEND, 'lbm': False, 'resolved_free_fluid': False,
    'supported_roles': ['porous_continuum', 'impermeable_solid'],
    'solid_porosity': 0., 'spatial_permeability': True, 'spatial_porosity': True,
    'native_resolution_only': True, 'downsampling': False, 'anisotropic_tensor': False,
    'gravity': False, 'transient_storage': False, 'density_feedback': False,
    'boundary': 'opposed pressure faces; no-flow lateral and solid faces',
    'pressure_solver': 'tools.v200.variable_property_network.solve_network',
    'max_native_unknowns': MAX_NATIVE_UNKNOWNS,
    'max_estimated_memory_bytes': MAX_ESTIMATED_MEMORY_BYTES,
    'scientific_scope': 'ASSUMED_SCENARIO; numerical verification is not physical validation',
}


def _spacing(value):
    spacing = np.asarray(value, dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('spacing_xyz must contain three finite positive SI lengths')
    if not np.isfinite(np.prod(spacing)) or np.prod(spacing) <= 0:
        raise ValueError('voxel volume must be finite and positive')
    return spacing


def _scalar(value):
    if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        result = float(value)
        if np.isfinite(result):
            return result
    return float('nan')


def resource_estimate(shape, porous_voxels):
    """Conservative planning heuristic, NOT a measured sparse-factorization bound.

    Includes dense native result/working arrays, graph storage and a superlinear
    allowance for direct sparse fill. Ordering/topology can exceed this estimate.
    Never authorizes coarsening, and never blocks editing/build_fields previews.
    """
    n = int(porous_voxels)
    voxels = int(np.prod(shape, dtype=object))
    estimate = int(112 * voxels + 4096 * n + 128 * n**(4./3.))
    reasons = []
    if n > MAX_NATIVE_UNKNOWNS:
        reasons.append(f'native porous unknowns {n} exceed direct sparse limit {MAX_NATIVE_UNKNOWNS}')
    if estimate > MAX_ESTIMATED_MEMORY_BYTES:
        reasons.append(f'estimated memory {estimate} bytes exceeds budget {MAX_ESTIMATED_MEMORY_BYTES}')
    return dict(native_unknowns=n, maximum_native_unknowns=MAX_NATIVE_UNKNOWNS,
                estimated_memory_bytes=estimate, maximum_estimated_memory_bytes=MAX_ESTIMATED_MEMORY_BYTES,
                estimate_kind='planning heuristic; sparse fill is topology dependent, not a guarantee',
                solve_allowed=not reasons, blocked_reasons=reasons,
                remedy='Select a smaller native ROI; never downsample. Stable LBM only supports two porous slots.')


def build_fields(labels, mask, groups, spacing_xyz):
    """Return (six initialization arrays, JSON-safe preview summary).

    Missing/unsupported physical assignments are previewable with NaNs and an
    assigned_mask=False. Only observed in-mask classes block solving. Class IDs
    are retained verbatim; display metadata never changes material identity.
    Solid K may be omitted (the explicit impermeable role means exactly K=0),
    but phi must explicitly be zero. No storage-only solid or free-fluid proxy.
    """
    spacing = _spacing(spacing_xyz)
    labels = np.asarray(labels)
    mask = np.asarray(mask)
    if labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError('labels must be a nonnegative integer native ZYX volume')
    if mask.shape != labels.shape or not np.isin(mask, [0, 1]).all() or not np.any(mask):
        raise ValueError('mask must be a matching nonempty binary native ROI')
    mask = mask.astype(bool)
    if not isinstance(groups, list):
        raise ValueError('groups must be a list')
    mapping = {}
    for row in groups:
        if not isinstance(row, dict):
            raise ValueError('each group must be an object')
        cid = row.get('source_class_id')
        if not isinstance(cid, Integral) or isinstance(cid, (bool, np.bool_)) or cid < 0:
            raise ValueError('source_class_id must be a nonnegative integer')
        cid = int(cid)
        if cid in mapping:
            raise ValueError(f'duplicate source_class_id {cid}')
        mapping[cid] = row
    k = np.zeros(labels.shape, float)
    phi = np.zeros(labels.shape, float)
    role = np.zeros(labels.shape, np.uint8)
    assigned = np.zeros(labels.shape, bool)
    observed, counts = np.unique(labels[mask], return_counts=True)
    count_by_class = dict(zip(map(int, observed), map(int, counts)))
    rows, blocked = [], []
    for cid in sorted(set(mapping) | set(count_by_class)):
        row = mapping.get(cid, {})
        count = count_by_class.get(cid, 0)
        hit = mask & (labels == cid)
        name = row.get('hydraulic_role', '')
        reasons = []
        kval = _scalar(row.get('permeability_m2'))
        pval = _scalar(row.get('porosity_initial'))
        if name == 'porous_continuum':
            if not np.isfinite(kval) or kval <= 0:
                reasons.append('porous_continuum requires finite permeability_m2 > 0')
                kval = float('nan')
            if not np.isfinite(pval) or not 0 < pval <= 1:
                reasons.append('porous_continuum requires finite 0 < porosity_initial <= 1')
                pval = float('nan')
        elif name == 'impermeable_solid':
            if row.get('permeability_m2') is None:
                kval = 0.
            if not np.isfinite(kval) or kval != 0:
                reasons.append('impermeable_solid requires permeability_m2 = 0 or null')
            if not np.isfinite(pval) or pval != 0:
                reasons.append('impermeable_solid supports only explicit porosity_initial = 0; storage without flow is unsupported')
        elif name == 'free_fluid':
            reasons.append('free_fluid is unsupported by voxel Darcy; no large-K replacement or LBM claim')
        elif name == '':
            reasons.append('hydraulic_role is not assigned')
        else:
            reasons.append('unsupported hydraulic_role')
        if not np.isfinite(pval) or not 0 <= pval <= 1:
            pval = float('nan')
        if not np.isfinite(kval) or kval < 0:
            kval = float('nan')
        k[hit], phi[hit] = kval, pval
        role[hit] = ROLE_CODES.get(name, 0) if isinstance(name, str) else 0
        complete = not reasons
        assigned[hit] = complete
        state = 'UNUSED' if not count else ('READY' if complete else 'BLOCKED')
        record = dict(source_class_id=cid, voxel_count=count, hydraulic_role=name,
                      role_code=ROLE_CODES.get(name, 0) if isinstance(name, str) else 0,
                      permeability_m2=float(kval) if np.isfinite(kval) else None,
                      porosity_initial=float(pval) if np.isfinite(pval) else None,
                      parameter_source=row.get('parameter_source', ''), note=row.get('note', ''),
                      status=state, reasons=reasons if count else [],
                      water_volume_m3=float(count*pval*np.prod(spacing)) if np.isfinite(pval) else None,
                      solid_capacity_m3=float(count*(1-pval)*np.prod(spacing)) if np.isfinite(pval) else None)
        rows.append(record)
        if count and reasons:
            blocked.append(dict(source_class_id=cid, voxel_count=count, reasons=list(reasons)))
    known_phi = bool(np.isfinite(phi[mask]).all())
    volume = float(np.prod(spacing))
    fields = dict(labels=labels.copy(), sample_mask=mask.copy(), permeability_m2=k,
                  porosity_initial=phi, role_code=role, assigned_mask=assigned)
    porous = int(np.count_nonzero(mask & (role == 1)))
    summary = dict(backend=BACKEND, status='BLOCKED' if blocked else 'READY',
                   shape_zyx=list(labels.shape), spacing_xyz_m=spacing.tolist(),
                   sample_voxels=int(mask.sum()), assigned_voxels=int(assigned.sum()),
                   blocked_voxel_count=int(np.count_nonzero(mask & ~assigned)),
                   blocked_group_count=len(blocked), blocked_groups=blocked, groups=rows,
                   sample_volume_m3=float(mask.sum()*volume),
                   total_water_volume_m3=float(phi[mask].sum()*volume) if known_phi else None,
                   total_solid_capacity_m3=float((1-phi[mask]).sum()*volume) if known_phi else None,
                   mean_porosity=float(phi[mask].mean()) if known_phi else None,
                   role_codes=dict(ROLE_CODES), resource_estimate=resource_estimate(labels.shape, porous),
                   chemical_capacity_status='REBUILD_REQUIRED; old chemical stocks are not rescaled',
                   scientific_status='ASSUMED_SCENARIO')
    return fields, summary


def _validate_fields(fields):
    required = ('labels', 'sample_mask', 'permeability_m2', 'porosity_initial', 'role_code', 'assigned_mask')
    if any(key not in fields for key in required):
        raise ValueError('incomplete hydraulic initialization fields')
    data = {key: np.asarray(fields[key]) for key in required}
    labels = data['labels']
    if labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer) or np.any(labels < 0):
        raise ValueError('invalid native labels')
    if any(value.shape != labels.shape for value in data.values()):
        raise ValueError('hydraulic initialization shapes differ')
    if any(not np.isin(data[key], [0, 1]).all() for key in ('sample_mask', 'assigned_mask')):
        raise ValueError('initialization masks must be binary')
    mask = data['sample_mask'].astype(bool)
    role, k, phi = (data[key] for key in ('role_code', 'permeability_m2', 'porosity_initial'))
    if not mask.any() or not np.all(data['assigned_mask'][mask]) or not np.isin(role[mask], [1, 2]).all():
        raise ValueError('blocked or unsupported hydraulic groups; complete class assignments before solving')
    active = mask & (role == 1)
    solid = mask & (role == 2)
    if not np.all(np.isfinite(k[active]) & (k[active] > 0)):
        raise ValueError('porous permeability must be finite and positive')
    if not np.all(np.isfinite(phi[active]) & (phi[active] > 0) & (phi[active] <= 1)):
        raise ValueError('porous porosity must satisfy 0 < phi <= 1')
    if np.any(k[solid] != 0) or np.any(phi[solid] != 0):
        raise ValueError('solid must have K=0 and phi=0; storage-only solid is unsupported')
    return data, mask, active


def _readback(data, mask):
    records = []
    for cid in np.unique(data['labels'][mask]):
        hit = mask & (data['labels'] == cid)
        flat = int(np.flatnonzero(hit)[0])
        at = np.unravel_index(flat, hit.shape)
        kval, phi = (data[key][hit] for key in ('permeability_m2', 'porosity_initial'))
        records.append(dict(source_class_id=int(cid), voxel_count=int(hit.sum()),
            representative_zyx=list(map(int, at)), role_code=int(data['role_code'][at]),
            permeability_m2=float(data['permeability_m2'][at]), porosity_initial=float(data['porosity_initial'][at]),
            permeability_range_m2=[float(kval.min()), float(kval.max())],
            porosity_range=[float(phi.min()), float(phi.max())]))
    return records


def solve_fields(fields, spacing_xyz, settings, *, pressure_ordering=None):
    """Return (initialization + result arrays, JSON-safe hydraulic summary).

    Qx_m3_s/Qy_m3_s/Qz_m3_s have one extra entry on their respective
    X/Y/Z axis and are conservative signed rates, not velocities. Cell Darcy
    velocity averages the two opposed face rates divided by gross face area;
    pore_velocity_m_s = darcy_velocity_m_s / phi on porous cells. Inactive
    velocities/rates are zero and inactive pressure is NaN. A sealed component
    is assigned a zero pressure gauge, a single-end component that end's gauge;
    both have exact zero flux and are never counted as a spanning path.
    """
    spacing = _spacing(spacing_xyz)
    data, mask, active = _validate_fields(fields)
    if not isinstance(settings, dict) or settings.get('axis') not in ('x', 'y', 'z'):
        raise ValueError('settings.axis must be x, y or z')
    values = {key: _scalar(settings.get(key)) for key in ('delta_p_Pa', 'mu_Pa_s', 'rho_kg_m3')}
    if any(not np.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError('delta_p_Pa, mu_Pa_s and rho_kg_m3 must be finite positive SI values')
    axis = settings['axis']
    ai = 'xyz'.index(axis)
    dim = 2-ai
    dp, mu = values['delta_p_Pa'], values['mu_Pa_s']
    n = int(active.sum())
    budget = resource_estimate(active.shape, n)
    if not budget['solve_allowed']:
        raise ValueError('; '.join(budget['blocked_reasons']) + '. ' + budget['remedy'])
    k = data['permeability_m2']
    ids = np.full(active.shape, -1, dtype=np.int64)
    ids[active] = np.arange(n)
    edges, a_parts, b_parts, g_parts, probes = [], [], [], [], []
    for i, name in enumerate('xyz'):
        d = 2-i
        left = [slice(None)]*3
        right = left.copy()
        middle = left.copy()
        left[d], right[d], middle[d] = slice(None, -1), slice(1, None), slice(1, -1)
        left, right, middle = tuple(left), tuple(right), tuple(middle)
        hit = active[left] & active[right]
        a, b = ids[left][hit], ids[right][hit]
        kl, kr = k[left][hit], k[right][hit]
        # Stable harmonic mean, avoiding a product of extreme K values.
        lo, hi = np.minimum(kl, kr), np.maximum(kl, kr)
        area = float(np.prod(np.delete(spacing, i)))
        g = (2*lo/(1+lo/hi)) * (area/spacing[i]/mu)
        if not np.isfinite(g).all() or np.any(g <= 0):
            raise ValueError('face conductance overflow/underflow; review SI K, spacing and viscosity')
        edges.append((i, middle, hit, a, b, g))
        a_parts.append(a); b_parts.append(b); g_parts.append(g)
        cl, cr = data['labels'][left][hit], data['labels'][right][hit]
        if len(g):
            pairs = np.column_stack((cl, cr))
            _, indices = np.unique(pairs, axis=0, return_index=True)
            for j in indices:
                probes.append(dict(kind='interior', axis=name, class_a=int(cl[j]), class_b=int(cr[j]),
                    K_a_m2=float(kl[j]), K_b_m2=float(kr[j]), distance_m=float(spacing[i]),
                    area_m2=area, conductance_m3_Pa_s=float(g[j]),
                    formula='A / (mu * (dx/(2*K_a) + dx/(2*K_b)))'))
    a, b, g = (np.concatenate(parts) for parts in (a_parts, b_parts, g_parts))
    graph = sparse.coo_matrix((np.ones(2*len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
    nc, component = connected_components(graph, directed=False) if n else (0, np.empty(0, int))
    low_ids = np.take(ids, 0, axis=dim)
    high_ids = np.take(ids, -1, axis=dim)
    low_ids = low_ids[low_ids >= 0]
    high_ids = high_ids[high_ids >= 0]
    low_touch, high_touch = np.zeros(nc, bool), np.zeros(nc, bool)
    low_touch[component[low_ids]] = True
    high_touch[component[high_ids]] = True
    span = low_touch & high_touch
    flowing = span[component]
    pressure = np.zeros(n)
    pressure[low_touch[component] & ~high_touch[component]] = dp
    indices = np.flatnonzero(flowing)
    remap = np.full(n, -1, dtype=np.int64)
    remap[indices] = np.arange(len(indices))
    spanning_edge = flowing[a] & flowing[b]
    conns = [np.column_stack((remap[a[spanning_edge]], remap[b[spanning_edge]]))]
    conduct = [g[spanning_edge]]
    boundary_data = []
    face_area = float(np.prod(np.delete(spacing, ai)))
    for side, plane in (('low', 0), ('high', -1)):
        sl = [slice(None)]*3
        sl[dim] = plane
        sl = tuple(sl)
        face_ids = ids[sl]
        hit = face_ids >= 0
        hit[hit] &= flowing[face_ids[hit]]
        cells = face_ids[hit]
        kk = k[sl][hit]
        gg = kk * (2*face_area/spacing[ai]/mu)
        if not np.isfinite(gg).all() or np.any(gg <= 0):
            raise ValueError('boundary conductance overflow/underflow')
        ghost = len(indices) + (side == 'high')
        here = np.column_stack((np.full(len(cells), ghost), remap[cells])) if side == 'low' else np.column_stack((remap[cells], np.full(len(cells), ghost)))
        conns.append(here); conduct.append(gg)
        boundary_data.append((side, sl, hit, gg))
        classes = data['labels'][sl][hit]
        _, reps = np.unique(classes, return_index=True)
        for j in reps:
            probes.append(dict(kind='boundary_'+side, axis=axis, source_class_id=int(classes[j]),
                K_a_m2=float(kk[j]), distance_m=float(spacing[ai]/2), area_m2=face_area,
                conductance_m3_Pa_s=float(gg[j]), formula='K_cell * A / (mu * dx/2)'))
    faces = []
    for i in range(3):
        shape = list(active.shape); shape[2-i] += 1
        faces.append(np.zeros(shape))
    energy, power, relative_local = 0., 0., 0.
    if len(indices):
        from tools.v200.variable_property_network import solve_network
        conn = np.concatenate(conns).astype(np.int64)
        gg = np.concatenate(conduct)
        prescribed = np.zeros(len(indices)+2)
        prescribed[-2] = dp
        fixed = np.zeros(len(prescribed), bool); fixed[-2:] = True
        solved_p, q, net = solve_network(conn, gg, fixed, prescribed, np.zeros(len(conn)),
                                         pressure_ordering=pressure_ordering)
        pressure[indices] = solved_p[:-2]
        cursor = 0
        for i, middle, hit, aa, bb, _ in edges:
            selected = flowing[aa] & flowing[bb]
            local_q = np.zeros(len(aa))
            local_q[selected] = q[cursor:cursor+int(selected.sum())]
            faces[i][middle][hit] = local_q
            cursor += int(selected.sum())
        for side, sl, hit, _ in boundary_data:
            size = int(hit.sum())
            faces[ai][sl][hit] = q[cursor:cursor+size]
            cursor += size
        energy = float(np.sum(q*(solved_p[conn[:, 0]]-solved_p[conn[:, 1]])))
        power = float(dp*net[-2])
        relative_local = float(np.max(abs(net[:-2]), initial=0)/max(abs(net[-2]), 1e-300))
    pgrid = np.full(active.shape, np.nan); pgrid[active] = pressure
    velocity = np.zeros((*active.shape, 3))
    for i, face in enumerate(faces):
        lo = [slice(None)]*3; hi = lo.copy()
        lo[2-i], hi[2-i] = slice(None, -1), slice(1, None)
        area = float(np.prod(np.delete(spacing, i)))
        velocity[..., i] = (face[tuple(lo)]+face[tuple(hi)])/(2*area)
    velocity[~active] = 0.
    pore_velocity = np.zeros_like(velocity)
    pore_velocity[active] = velocity[active]/data['porosity_initial'][active, None]
    divergence = sum(np.diff(face, axis=2-i) for i, face in enumerate(faces))
    qin = float(np.take(faces[ai], 0, axis=dim).sum())
    qout = float(np.take(faces[ai], -1, axis=dim).sum())
    scale = max(abs(qin), abs(qout), 1e-300)
    global_error = abs(qin-qout)/scale
    energy_error = abs(energy-power)/max(abs(power), 1e-300)
    relative_cell = float(abs(divergence).max(initial=0)/scale)
    passed = max(relative_local, relative_cell, global_error, energy_error) <= 1e-8
    if len(indices) and (qin <= 0 or qout <= 0):
        passed = False
    if not np.isfinite(pgrid[active]).all() or not np.isfinite(velocity).all() or not np.isfinite(pore_velocity).all():
        raise ValueError('nonfinite hydraulic output')
    if not passed:
        raise ValueError('pressure graph failed local/global flux or energy balance')
    output = {key: value.copy() for key, value in data.items()}
    through = np.zeros(active.shape, bool); through[active] = flowing
    output.update(pressure_Pa=pgrid, darcy_velocity_m_s=velocity, pore_velocity_m_s=pore_velocity,
                  hydraulic_active_mask=active, through_flow_mask=through,
                  **{'Q'+name+'_m3_s':face for name, face in zip('xyz', faces)})
    voxel = float(np.prod(spacing))
    total_area = float(np.take(mask, 0, axis=dim).sum()*face_area)
    length = float(active.shape[dim]*spacing[ai])
    phi = data['porosity_initial']
    summary = dict(backend=BACKEND, status='COMPLETED' if len(indices) else 'NO_SPAN',
        scientific_status='ASSUMED_SCENARIO; not LBM, core K or experimental validation',
        settings=dict(axis=axis, **values), shape_zyx=list(active.shape), spacing_xyz_m=spacing.tolist(),
        boundary_conditions=dict(inlet_pressure_Pa=dp, outlet_pressure_Pa=0., lateral='no_flow', solid='no_flow',
                                 pressure_location='outer voxel-support faces, half-cell to centers'),
        units=dict(permeability='m2', pressure='Pa gauge', velocity='m/s', face_rate='m3/s', length='m'),
        density_semantics='rho is recorded for SI provenance; no gravity/density feedback in this volume-flow solve',
        velocity_semantics='Darcy superficial velocity; pore velocity = Darcy velocity / phi; no extra phi in face Q',
        Qin_m3_s=qin, Qout_m3_s=qout, relative_mass_residual=global_error,
        maximum_relative_interior_residual=relative_local, maximum_relative_cell_net=relative_cell,
        maximum_abs_cell_net_m3_s=float(abs(divergence).max(initial=0)),
        energy_closure_relative=energy_error, dissipation_W=energy, boundary_power_W=power,
        effective_K_m2=(.5*(qin+qout)*mu*length/(total_area*dp)) if total_area else None,
        length_m=length, gross_inlet_sample_area_m2=total_area,
        K_scope='conditional native voxel Darcy window; inlet valid ROI support area, full voxel-support length',
        total_water_volume_m3=float(phi[mask].sum()*voxel),
        total_solid_capacity_m3=float((1-phi[mask]).sum()*voxel), mean_porosity=float(phi[mask].mean()),
        native_unknowns=n, solved_unknowns=int(len(indices)), boundary_ghost_nodes=2 if len(indices) else 0,
        component_count=int(nc), spanning_components=int(span.sum()),
        sealed_components=int((~low_touch & ~high_touch).sum()),
        single_end_components=int(np.logical_xor(low_touch, high_touch).sum()),
        nonspanning_pressure_convention='sealed: 0 Pa gauge; single end: that boundary pressure; exact zero flux',
        initialization_readback=_readback(data, mask), conductance_readback=probes,
        internal_conductance_formula='harmonic(K_left,K_right) * face_area / (mu * center_distance)',
        boundary_conductance_formula='K_cell * face_area / (mu * half_cell_length)',
        resource_estimate=budget, numerical_checks_passed=passed,
        chemical_capacity_status='REBUILD_REQUIRED; old chemical stocks are not rescaled')
    return output, summary
