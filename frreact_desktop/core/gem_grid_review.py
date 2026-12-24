"""Read-only nested CT input comparison. No new grid is registered or solved."""
from hashlib import sha256

import numpy as np

from geochemistry.v250 import gem_design
from geochemistry.v250.ct_common_support import NativeSites, CommonSites
from geochemistry.v250.ct_throats import Aperture, LOCAL_COMPONENT_POLICY
from geochemistry.v250.gem_ct import _discharge_axis, _grid_zyx
from geochemistry.v250.gem_system import fingerprint, require
from geochemistry.v250.interface_domains import Layout, wall_area


def _pool(values, shape, ratio):
    """Sum extensive child values in C-order ZYX, preserving trailing axes."""
    a = np.asarray(values)
    blocks = tuple(k for width in shape for k in (width, ratio))
    return a.reshape(blocks + a.shape[1:]).sum(axis=(1, 3, 5)).reshape((-1,) + a.shape[1:])


def _same(expected, actual, name):
    require(expected.shape == actual.shape and
            np.allclose(expected, actual, rtol=1.e-13, atol=0.), 'CT 网格对照不一致 · ' + name)


def _half_counts(keys, labels, target, factor):
    """Place each retained half-face at its actual target voxel, on either grid."""
    voxels = keys // 6
    axis = (keys % 6) // 2
    stride = np.array([labels.shape[1]*labels.shape[2], labels.shape[2], 1])
    index = voxels + (keys % 2) * stride[axis]
    require(np.all(labels.ravel()[index] == target), 'CT 半面与膜水靶区不一致')
    shape = tuple(n // factor for n in labels.shape)
    coords = np.unravel_index(index, labels.shape)
    owners = np.ravel_multi_index(tuple(c // factor for c in coords), shape)
    return np.bincount(owners, minlength=int(np.prod(shape)))


def _project(labels, factor, ids, porosity, roles, target, spacing, axis, shift, film):
    shape = tuple(n // factor for n in labels.shape)
    blocks = tuple(k for width in shape for k in (width, factor))
    counts = np.column_stack([(labels == k).reshape(blocks).sum(axis=(1, 3, 5)).ravel() for k in ids])
    require(np.all(counts.sum(axis=1) == factor**3), 'CT 标签未完整映射')
    unit = float(spacing.prod())
    volume = counts * unit
    raw = volume * porosity
    solid = volume * (1. - porosity)
    active = solid * (roles == 'rock')
    require(active.sum() > 0, 'CT 无可达原岩体积')
    share = active / active.sum()
    pore = raw - shift * (active if np.ndim(shift) else share)
    require(np.all(pore >= 0) and np.all(pore.sum(1) > 0), 'CT 投影后孔容不足')
    resolved = ids[np.isin(roles, ('pore', 'fill'))]
    walls = ids[np.isin(roles, ('rock', 'dense'))]
    area = wall_area(labels, factor, spacing, target, walls)
    site = list(ids).index(target)
    layout = Layout.create(pore.sum(1), pore[:, site], area, **film)
    capacity = np.zeros_like(area)
    capacity[layout.cells] = layout.volume_m3[layout.n_mobile:]
    aperture = Aperture.compile(labels, factor, ids, resolved, target, axis=axis,
                                policy=LOCAL_COMPONENT_POLICY, record_native_ports=True)
    require(np.all(aperture.throat_count + aperture.body_count <= counts[:, site]),
            'CT 喉道与孔体重复计入')
    fields = dict(count=counts, solid_m3=solid, pore_m3=raw, projected_pore_m3=pore,
                  rock_fraction=share, resolved_through_m3=unit * aperture.through_count,
                  wall_area_m2=area, film_m3=capacity, throat_m3=aperture.throat_count * unit,
                  selected_body_m3=aperture.body_count * unit)
    report = dict(shape_zyx=list(shape), factor=factor, mobile_cells=layout.n_mobile,
                  film_cells=len(layout.cells), spacing_zyx_m=(spacing * factor).tolist(),
                  pore_m3=float(raw.sum()), projected_pore_m3=float(pore.sum()),
                  active_m3=float(active.sum()), isolated_m3=float(solid[:, roles == 'dense'].sum()),
                  wall_area_m2=float(area.sum()), wet_area_m2=float(layout.area_m2.sum()),
                  mobile_m3=float(layout.volume_m3[:layout.n_mobile].sum()),
                  film_m3=float(capacity.sum()), exchange_m3_s=float(layout.exchange_m3_s.sum()),
                  throat_m3=float(fields['throat_m3'].sum()),
                  selected_body_m3=float(fields['selected_body_m3'].sum()),
                  ports_sha256=aperture.port_sha256())
    sites = NativeSites.recover(labels, factor, resolved, target, aperture)
    ports = sites.ports
    require(np.array_equal(_half_counts(ports, labels, target, factor), aperture.throat_count),
            'CT 半面与孔喉体积不一致')
    return fields, report, sites


def review(spec, plan, ratio):
    """Compare a validated plan against native CT labels, never a resampled label map."""
    require(type(ratio) is int and ratio >= 2, '加密倍率须为大于 1 的整数')
    source = spec.get('ct_source') or {}
    require('native_shape_zyx' in source and 'labels' in plan.get('inputs', {}),
            '网格加密预检需要原始 CT 标签和已编译的 GEMS 反应格')

    shape = _grid_zyx(spec)
    native = tuple(source['native_shape_zyx'])
    factor = plan['physical']['grid'].get('factor')
    require(type(factor) is int and tuple(n * factor for n in shape) == native and
            list(shape) == plan['model']['shape_zyx'], 'CT 原始尺寸与反应格不一致')
    require(factor % ratio == 0 and factor // ratio >= 3,
            '加密后每个方向须整分原反应格，且每格至少保留 3 个原始体素')
    frame = source['coordinate_frame']
    spacing = np.asarray(frame['spacing_m_xyz'], float)[::-1]
    require(frame['axis_order'] == 'ZYX' and spacing.shape == (3,) and
            np.isfinite(spacing).all() and (spacing > 0).all(), 'CT 空间坐标无效')
    files = plan['inputs']
    initial = plan['initial']
    coordinates = plan['physical']['grid'].get('native_coordinates') or {}
    require(coordinates.get('axis_order') == 'ZYX' and coordinates.get('length_unit') == 'm' and
            np.array_equal(coordinates.get('origin'), frame.get('origin_m_xyz', [0., 0., 0.])) and
            np.array_equal(coordinates.get('direction'), frame.get('direction', np.eye(3))) and
            np.array_equal(coordinates.get('spacing'), frame['spacing_m_xyz']) and
            np.array_equal(coordinates.get('shape_zyx'), native), 'CT 坐标框架与原生格不一致')
    materials = spec['materials']
    ids = np.asarray([int(row['label']) for row in materials])
    declared = [row['material_kind'] for row in materials]
    registered = initial['roles']
    if isinstance(registered, dict):
        registered = [registered[str(i)] for i in ids]
    roles = np.asarray(['dense' if kind == 'rock' and row.get('hydraulic_domain') == '不可达' else kind
                        for kind, row in zip(declared, materials, strict=True)])
    porosity = np.asarray([row['porosity'] for row in materials])
    require(ids.size > 0 and ids.min() >= 0 and ids.max() <= 255 and np.all(np.diff(ids) > 0) and set(ids) == set(map(int, source['class_voxel_counts']))
            and declared == registered and set(roles) <= {'pore','fill','rock','dense'}
            and np.all((porosity >= 0) & (porosity <= 1)), 'CT 类别、孔隙率或材料定义不一致')
    with np.load(files['grid']['path'], allow_pickle=False) as saved:
        target = int(saved['film_label'])
        require(np.array_equal(saved['class_ids'], ids) and
                np.array_equal(saved['shape_zyx'], shape) and
                np.isclose(float(saved['voxel_m3']), spacing.prod(), rtol=1e-13, atol=0.),
                '原生格标签、维度或体素体积不一致')
        require(target in ids, '膜水标签不在原始 CT 类别中')
        site = list(ids).index(target)
        require(roles[site] == 'fill' and porosity[site] == 1., '膜水靶区必须为重开的充填区')
    require([int(row['label']) for row in materials if row.get('restricted_precipitation_phases')] == [target],
            '膜水沉淀权限与目标标签不一致')
    geom, mapped, material = gem_design.geometry(plan)
    slots = np.array([int(initial['label_to_slot'][str(i)]) for i in ids])
    labels = np.fromfile(files['labels']['path'], dtype=np.uint8).reshape(native)
    lookup = np.zeros(256, dtype=int)
    lookup[ids] = slots
    require(len(set(slots)) == len(slots) and np.array_equal(lookup[labels], mapped) and
            slots[site] == int(geom['film_label']), 'CT 标签与投影槽位不一致')
    del mapped
    names = list(geom['phase'])
    stock = np.asarray([plan['initial_mol'][name] for name in names])
    shift = float(geom['vm_m3_mol'] @ stock - plan['reference_solid_m3'])
    if 'class_stock_mol' in plan['model']:
        # Re-evaluate each original class independently. The finer projection
        # uses the same relative volume change per class as the native grid.
        totals = np.array([[plan['model']['class_stock_mol'][str(i)][k] for k in names] for i in ids])
        capacity = (geom['solid_m3'] * geom['rock']).sum(axis=0)
        capacity = capacity[[material.ids.index(str(s)) for s in slots]]
        shift = np.divide(totals @ geom['vm_m3_mol'] - capacity, capacity,
                          out=np.zeros_like(capacity), where=capacity>0)
    axis = _discharge_axis(initial['boundary'])
    film = initial['film_settings']
    args = ids, porosity, roles, target, spacing, axis, shift, film
    parent, before, old_sites = _project(labels, factor, *args)
    require(np.isclose(before['pore_m3'], spec['pore_volume_m3'], rtol=1.e-13, atol=0.), '模型原始孔容不符')
    require(before['ports_sha256'] == initial['ports_sha256'], '原始孔喉标识不一致')
    with np.load(files['grid']['path'], allow_pickle=False) as saved:
        for key in ('count','solid_m3','pore_m3','rock_fraction','wall_area_m2',
                    'resolved_through_m3','throat_m3','selected_body_m3'):
            _same(saved[key], parent[key], key)
        require(np.array_equal(saved['film_parent'], np.flatnonzero(parent['film_m3'])),
                '膜水位置与现有格不符')
    columns = [material.ids.index(str(s)) for s in slots]
    _same(material.pore()[:, columns], parent['projected_pore_m3'], '投影孔容')
    _same(geom['rock_fraction'][:, columns], parent['rock_fraction'], '原岩分配')
    _same(geom['count'][:, columns], parent['count'], '标签映射')
    fine, after, new_sites = _project(labels, factor // ratio, *args)
    pooled = {k: _pool(v, shape, ratio) for k, v in fine.items()}
    for k in ('count','solid_m3','pore_m3','rock_fraction','projected_pore_m3','resolved_through_m3'):
        _same(parent[k], pooled[k], k)
    share = pooled['rock_fraction'].sum(axis=1)
    if 'class_stock_mol' in plan['model']:
        assigned = np.zeros_like(geom['initial_mol'])
        for j,label in enumerate(ids):
            v = pooled['solid_m3'][:,j]
            if v.sum()>0:
                row = plan['model']['class_stock_mol'][str(label)]
                assigned += (v/v.sum())[:,None]*np.array([row[k] for k in names])
        _same(geom['initial_mol'], assigned, '逐类逐格矿物库存')
    else:
        _same(geom['initial_mol'], share[:, None] * stock, '逐格矿物库存')
    _same(share.sum() * stock, stock, '矿物总量')
    require(all(int(parent['count'][:, j].sum()) == source['class_voxel_counts'][str(i)]
                for j,i in enumerate(ids)), '原始 CT 标签计数不一致')
    for key in ('wall_area_m2','film_m3'):
        require(np.all(pooled[key] <= parent[key] * (1. + 1.e-13)), '细格壁面或膜水超出原格')
    # Match the finest admissible film, including its pore/water caps. Only
    # pool existing support, never assign neighbouring rock to a new contact.
    water = parent['projected_pore_m3']
    common_area = pooled['film_m3'] / film['thickness_m']
    common = Layout.create(water.sum(1), water[:,site], common_area, **film)
    restricted = np.zeros_like(common_area)
    restricted[common.cells] = common.volume_m3[common.n_mobile:]
    _same(pooled['film_m3'], restricted, '共有膜水')
    _same(np.asarray(after['exchange_m3_s']), np.asarray(common.exchange_m3_s.sum()), '共有交换量')
    _same(np.asarray(after['wet_area_m2']), np.asarray(common.area_m2.sum()), '共有湿面积')
    paired = CommonSites.match(labels, old_sites, new_sites, spacing)
    fine_water = fine['projected_pore_m3']
    wet_parent, wet_child = paired.layouts(factor, fine_water.sum(1), fine_water[:,site], film)
    matched = paired.summary(wet_parent, wet_child, spacing.prod())
    old_ports, new_ports = old_sites.ports, new_sites.ports
    retained = np.intersect1d(old_ports, new_ports, assume_unique=True)
    old_counts = _half_counts(retained, labels, target, factor)
    new_counts = _half_counts(retained, labels, target, factor // ratio)
    require(np.array_equal(old_counts, _pool(new_counts, shape, ratio)),
            '共有 CT 半面回投位置不一致')
    lost = int(old_ports.size - retained.size)
    added = int(new_ports.size - retained.size)
    differences = {}
    for key in ('wall_area_m2','film_m3','throat_m3','selected_body_m3'):
        a, b = parent[key], pooled[key]
        differences[key] = dict(changed_parents=int((~np.isclose(a,b,rtol=1.e-13,atol=0.)).sum()),
                                fine_minus_original=float((b-a).sum()), l1=float(abs(b-a).sum()))
    changed = (matched['common_body_voxels']*spacing.prod() < before['selected_body_m3']*(1.-1.e-13)
               or matched['common_body_voxels']*spacing.prod() < after['selected_body_m3']*(1.-1.e-13))
    changed = changed or any(v['changed_parents'] for v in differences.values()) or lost or added
    return dict(schema='frreact.ct-grid-review/1', domain_size_zyx_m=(spacing * native).tolist(),
                boundary=initial['boundary'], film_settings=film,
                isolated_mol=initial.get('held_isolated_mol', {}), refinement=ratio,
                scope='input_projection_only', writes_files=False, solved=False, needs_review=bool(changed),
                label_to_slot=initial['label_to_slot'], film_label=target, film_slot=int(slots[site]),
                labels_sha256=files['labels']['sha256'], grid_sha256=files['grid']['sha256'],
                plan_sha256=fingerprint(plan), original=before, refined=after,
                projected_stock_mol=dict(zip(names,stock.tolist(),strict=True)),
                parent_differences=differences, paired_support=matched,
                native_half_faces=dict(shared=int(retained.size), lost=lost, added=added,
                                       shared_volume_m3=float(retained.size * spacing.prod()),
                                       shared_sha256=sha256(retained.astype('<i8').tobytes()).hexdigest()),
                common_film=dict(parents=len(common.cells), area_m2=float(common.area_m2.sum()),
                                 volume_m3=float(restricted.sum()), exchange_m3_s=float(common.exchange_m3_s.sum())))
