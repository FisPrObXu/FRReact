"""Compile an ordinary CT model from explicit inputs and a registered source.

The generic path builds immutable, content-addressed artifacts from the chosen
CT labels, material rules, recipes and a registered thermodynamic source.  A
new build either publishes a deterministic package or leaves the previously
valid package untouched; nothing is overwritten in place.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from uuid import uuid4
import zipfile

import numpy as np

from geochemistry.v250 import gem_ct as gct
from geochemistry.v250 import gem_design as gd
from geochemistry.v250.gem_ct import _discharge_axis
from geochemistry.v250.gem_decisions import activity_contract
from geochemistry.v250.gem_system import fingerprint, require
from geochemistry.v250.ct_verification_store import hashfile, load
from .geo_request import VAR_DIR, encode
from . import gem_source_registry as registry
from . import material_rules

ROOT = VAR_DIR/'requests/gem-ct-generic'
OBJECTS = ROOT/'objects'
SYSTEMS = ROOT/'systems'
STAGING = ROOT/'staging'

SOLID_STATES = ('equilibrium', 'dissolve_only', 'precipitate_only')
INITIAL_STATE = {'observed_void': 'existing_pore', 'reopened': 'complete_removal',
                 'partial_removal': 'partial_removal', 'retained': 'retained_rock'}
DEFAULT_FEEDBACK = {
    'mode': 'class-material', 'diffusion_m2_s': 1e-9, 'dispersivity_m': 1e-6,
    'rq_factor': 1.0,
    'water_storage': {
        'mode': 'connected_compressible', 'bulk_modulus_Pa': 2e9,
        'minimum_pressure_Pa': 9e6, 'native_solution_update': 'targeted',
        'newton_iteration_limit': 20, 'permeability_exponent': 3.0,
        'reaction_pressure_order': 'after_reaction', 'relative_mass_tolerance': 2e-11,
    },
}
DEFAULT_HYDRAULICS = {
    'axis': 'x', 'backend': 'petsc', 'boundary': 'fixed_head_closed_sides',
    'delta_p_Pa': 1e4, 'density_kg_m3': 1000.0, 'viscosity_Pa_s': .001,
    'rtol': 8e-11,
}
DEFAULT_FILM = {
    'diffusivity_m2_s': 1e-14, 'distance_m': 1e-5,
    'max_water_fraction': 0.25, 'thickness_m': 1e-6,
}


def _merge(base, extra):
    out = deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _native(value):
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _json(value):
    return encode(_native(value))


def _npz(arrays):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for key in sorted(arrays):
            data = io.BytesIO()
            np.lib.format.write_array(data, np.asarray(arrays[key]), allow_pickle=False)
            info = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, data.getvalue())
    return out.getvalue()


def _remove_tree(path):
    path = Path(path)
    if not path.exists():
        return
    for directory, dirs, files in os.walk(path, topdown=False):
        for name in files:
            (Path(directory)/name).unlink(missing_ok=True)
        for name in dirs:
            try:
                (Path(directory)/name).rmdir()
            except OSError:
                pass
    try:
        path.rmdir()
    except OSError:
        pass


class _Build:
    """Track files created by one attempt so a failure leaves no partial publish."""

    def __init__(self):
        self.files = []
        self.dirs = []
        self.systems = []

    def object(self, kind, extension, blob):
        digest = sha256(blob).hexdigest()
        folder = OBJECTS/kind/digest[:2]
        path = folder/(digest + '.' + extension)
        if path.exists():
            require(not path.is_symlink() and path.is_file()
                    and path.read_bytes() == blob,
                    f'内容寻址对象冲突 {kind}/{digest}')
            return dict(path=str(path), sha256=digest)
        ROOT.mkdir(parents=True, exist_ok=True)
        made = []
        cursor = folder
        while not cursor.exists() and cursor != ROOT:
            made.append(cursor)
            cursor = cursor.parent
        for directory in reversed(made):
            directory.mkdir(exist_ok=True)
            self.dirs.append(directory)
        folder.mkdir(parents=True, exist_ok=True)
        temp = folder/('tmp-' + uuid4().hex)
        with temp.open('xb') as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            try:
                os.link(temp, path)
                self.files.append(path)
            except FileExistsError:
                require(not path.is_symlink() and path.is_file()
                        and path.read_bytes() == blob,
                        f'内容寻址对象冲突 {kind}/{digest}')
        finally:
            temp.unlink(missing_ok=True)
        return dict(path=str(path), sha256=digest)

    def rollback(self):
        for directory in reversed(self.systems):
            _remove_tree(directory)
        for path in reversed(self.files):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        for directory in reversed(self.dirs):
            try:
                directory.rmdir()
            except OSError:
                pass


def _directory_matches(left, right):
    left, right = Path(left), Path(right)
    names = lambda root: sorted(str(p.relative_to(root)) for p in root.rglob('*')
                                if p.is_file())
    if names(left) != names(right):
        return False
    return all((left/name).read_bytes() == (right/name).read_bytes() for name in names(left))


def _reflect_binding(binding, stage, final):
    out = deepcopy(binding)
    entry = Path(out['entry']).resolve()
    stage, final = Path(stage).resolve(), Path(final).resolve()
    require(entry.is_relative_to(stage), '原生体系清单不在暂存目录')
    out['entry'] = str(final/entry.relative_to(stage))
    return out


def _resolve_source(spec, explicit=None):
    candidate = explicit
    plan = spec.get('gem_ct') or {}
    if candidate is None:
        candidate = (plan.get('inputs') or {}).get('source')
    if candidate is None:
        candidate = spec.get('gem_source')
    if candidate is None:
        candidate = spec.get('data_source')
    if isinstance(candidate, str):
        path = Path(candidate).expanduser()
        if path.is_file():
            candidate = dict(path=str(path))
        else:
            rows = [row for row in registry.discover_templates()
                    if candidate in (row['source_id'], row['source_name'])]
            require(len(rows) == 1, '请选择唯一的已登记热力学数据源')
            candidate = rows[0]
    if isinstance(candidate, dict):
        path = candidate.get('path')
        if path:
            if not Path(path).is_file():
                raise ValueError('标准表文件缺失 ' + Path(path).name)
            ref = dict(path=path)
            if candidate.get('sha256'):
                ref['sha256'] = candidate['sha256']
            return registry.resolve_ct_source(ref, require_supported=True)
        identity = candidate.get('id') or candidate.get('source_id')
        digest = candidate.get('fingerprint') or candidate.get('sha256')
        rows = []
        for row in registry.discover_templates():
            if identity and row['source_id'] != identity:
                continue
            if digest and digest not in (row['sha256'], row['table'].get('sha256')):
                continue
            rows.append(row)
        require(len(rows) == 1, '找不到唯一匹配的已登记热力学数据源')
        candidate = rows[0]
    if candidate is None:
        rows = [row for row in registry.discover_templates() if row['supported']]
        require(len(rows) == 1, '请选择已登记的 CT 热力学数据源')
        candidate = rows[0]
    return registry.resolve_ct_source(
        dict(path=candidate['path'], sha256=candidate['sha256']),
        require_supported=True)


def _check_point_source(resolved, table, celsius, pascal):
    window = registry.tp_window(resolved['capabilities'])
    require(window is not None, '数据源未登记 CT 温压编译窗口')
    t0, t1, p0, p1 = window
    require(t0 <= celsius <= t1 and p0 <= pascal <= p1,
            f'温压点超出已登记 CT 编译窗口 {t0:g}–{t1:g} °C，{p0/1e6:g}–{p1/1e6:g} MPa')
    require(table.get('database') == resolved['table'].get('database')
            and table.get('sha256') == resolved['table'].get('sha256')
            and table.get('version') == resolved['table'].get('version'),
            '数据源模板与当前温压表身份不符')
    fields = ('label', 'atoms', 'charge', 'mass_kg_mol', 'state', 'model')
    original = {r['key']: r for r in resolved['table']['species']}
    current = {r['key']: r for r in table['species']}
    require(original.keys() == current.keys(), '数据源模板与当前温压表物种清单不符')
    for key in original:
        require(all(original[key].get(k) == current[key].get(k) for k in fields),
                '数据源模板与当前温压表物种身份不一致 ' + key)


def _table_solids(table):
    solids = {r['key']: r for r in table['species'] if r.get('state') == 'Solid'}
    require(solids, '数据源没有固相')
    return solids


def _normalize_materials(spec, ct, table):
    solids = _table_solids(table)
    counts = ct.get('class_voxel_counts') or {}
    rows = spec.get('materials')
    require(isinstance(rows, list) and rows, 'CT 模型缺少材料分区')
    labels = [str(row.get('label')) for row in rows]
    require(len(set(labels)) == len(labels) and set(labels) == set(counts)
            and all(v.isdigit() and int(v) > 0 for v in labels),
            '材料分类与 CT 标签不一致')
    rows = sorted((deepcopy(row) for row in rows), key=lambda row: int(row['label']))
    for row in rows:
        label = row['label'] = str(row['label'])
        kind = row.get('material_kind')
        require(kind in ('pore', 'fill', 'rock', 'dense'),
                f'区 {label} 的材料类型无效')
        phi = row.get('porosity')
        require(type(phi) in (int, float) and np.isfinite(phi) and 0 < phi <= 1,
                f'区 {label} 孔隙率须为 (0, 1] 内有限数')
        require(isinstance(row.get('name'), str) and row['name'].strip(),
                f'区 {label} 缺少名称')
        require(isinstance(row.get('interpretation'), str)
                and row['interpretation'].strip(), f'区 {label} 缺少物理解释')
        require(row.get('hydraulic_domain') in ('可达', '不可达'),
                f'区 {label} 化学接触设置无效')
        flow = row.get('flow_enabled')
        require(type(flow) is bool, f'区 {label} 导流开关须为布尔值')
        k = row.get('permeability_m2')
        require(type(k) in (int, float) and np.isfinite(k) and k >= 0,
                f'区 {label} 渗透率非法')
        throat = row.get('throat_fraction')
        require(type(throat) in (int, float) and np.isfinite(throat)
                and 0 <= throat <= phi, f'区 {label} 孔喉容量非法')
        exp = row.get('permeability_exponent')
        if exp is not None:
            require(type(exp) in (int, float) and np.isfinite(exp) and exp > 0,
                    f'区 {label} 渗透率反馈指数须为正')
        restricted = row.get('restricted_precipitation_phases') or []
        require(isinstance(restricted, list) and len(set(restricted)) == len(restricted)
                and all(isinstance(p, str) and p for p in restricted),
                f'区 {label} 限域沉淀相非法')
        row['restricted_precipitation_phases'] = list(restricted)
        if kind in ('pore', 'fill'):
            require(phi == 1, f'区 {label} 完全孔隙区须孔隙率为 1')
            require(row.get('initial_state') in ('observed_void', 'reopened'),
                    f'区 {label} 完全孔隙区初态无效')
            require(flow and row['hydraulic_domain'] == '可达',
                    f'区 {label} 完全孔隙区须可达并开启导流')
            require(not row.get('solid_mineral_fractions'),
                    f'区 {label} 完全孔隙区不能有固相分数')
            row['solid_mineral_fractions'] = {}
        elif kind in ('rock', 'dense'):
            require(row.get('initial_state') == 'retained',
                    f'区 {label} 须为保留固体初态')
            fractions = row.get('solid_mineral_fractions')
            require(isinstance(fractions, dict) and fractions,
                    f'区 {label} 缺少固相体积分数')
            require(all(type(v) in (int, float) and np.isfinite(v) and 0 <= v <= 1
                        for v in fractions.values())
                    and abs(sum(fractions.values()) - 1) <= 1e-8,
                    f'区 {label} 固相体积分数之和须为 1')
            require(all(p in solids for p in fractions),
                    f'区 {label} 固相含未知矿相')
        row['permeability_exponent'] = exp
    targets = [row for row in rows if row['restricted_precipitation_phases']]
    require(len(targets) == 1, 'CT 模型须仅有一个孔喉限域沉淀目标区')
    target = targets[0]
    require(target['material_kind'] == 'fill' and target['initial_state'] == 'reopened'
            and target['porosity'] == 1 and target['flow_enabled']
            and target['hydraulic_domain'] == '可达', '孔喉沉淀目标须为可达的完全去充填区')
    restricted = target['restricted_precipitation_phases']
    require(all(p in solids for p in restricted), '孔喉沉淀相不在数据源中')
    model = spec.get('model') if isinstance(spec.get('model'), dict) else {}
    declared = model.get('film_phases', spec.get('film_phases'))
    if declared is None:
        film = list(restricted)
    else:
        require(isinstance(declared, (list, tuple)) and len(declared) == len(set(declared))
                and declared and set(declared) == set(restricted),
                '孔喉相声明与分区限域清单不一致')
        film = list(declared)
    return rows, target, film


def _normalize_minerals(spec, table, film, sample=None):
    solids = _table_solids(table)
    rows = spec.get('minerals')
    p = f'样品 {sample} · ' if sample else ''
    require(isinstance(rows, list) and rows, p + '矿相清单 · minerals 缺少矿相清单')
    names = []
    result = []
    for item in rows:
        require(isinstance(item, dict) and isinstance(item.get('name'), str)
                and item['name'].strip(), p + '矿相清单 · minerals.name 矿相名为空')
        name = item['name']
        require(name not in names, p + f'矿相 {name} · minerals.name 矿相名重复')
        require(name in solids, p + f'矿相 {name} · database_phase 矿相不在数据源中')
        names.append(name)
    require(all(p_ in names for p_ in film),
            p + '矿相清单 · film_phases 孔喉相必须属于模型矿相')
    require(len(names) > len(film), p + '矿相清单 · minerals 模型须至少包含一个原岩矿相')
    valence = table.get('valence') or {}
    for item in rows:
        name = item['name']
        solid = solids[name]
        atoms = solid.get('atoms') or {}
        missing = sorted(k for k in atoms if k != 'O' and k not in valence)
        oxy = sum(float(valence.get(k, 0.0))*n for k, n in atoms.items() if k != 'O')
        expected_o = 0.5*(oxy - float(solid.get('charge') or 0.0))
        actual_o = float(atoms.get('O', 0.0))
        if missing or (not table.get('balance_basis') and abs(expected_o - actual_o) > 1e-9):
            detail = (f"缺少 valence 元素 {'、'.join(missing)}" if missing else
                      f"valence 元素 {'、'.join(sorted(k for k in atoms if k != 'O'))} "
                      f"要求 atoms.O={expected_o:g}，记录为 {actual_o:g}")
            require(False, f'{p}矿相 {name} · valence 固定价态不相容：{detail}')
        permission = item.get('permission')
        require(permission in SOLID_STATES,
                f'{p}矿相 {name} · permission 反应权限无效')
        if name in film:
            require(permission == 'equilibrium',
                    f'{p}矿相 {name} · permission 孔喉相 {name} 必须参与平衡')
        require(item.get('finite') is True,
                f'{p}矿相 {name} · finite 矿相 {name} 需要有限库存')
        inventory = item.get('inventory_mol')
        if name in film:
            require(inventory in (None, 0),
                    f'{p}矿相 {name} · inventory_mol 孔喉相从零库存开始')
        elif permission == 'precipitate_only':
            require(inventory in (None, 0),
                    f'{p}矿相 {name} · inventory_mol 仅沉淀候选相须从零库存开始，不得使用种晶')
        elif inventory is not None:
            require(type(inventory) in (int, float) and np.isfinite(inventory)
                    and inventory >= 0, f'{p}矿相 {name} · inventory_mol 初始库存非法')
        row = deepcopy(item)
        row.update(name=name, permission=permission, finite=True,
                   database_phase=solids[name]['label'],
                   molar_volume_m3_mol=solids[name]['V_m3_mol'],
                   role=item.get('role') or (
                       '平衡相' if permission == 'equilibrium'
                       else '仅溶解相' if permission == 'dissolve_only'
                       else '仅沉淀相'))
        if row['inventory_mol'] is not None:
            row['inventory_mol'] = float(row['inventory_mol'])
        result.append(row)
    by_name = {m['name']: m for m in result}
    order = [k for k in names if k not in film] + list(film)
    return [by_name[k] for k in order], order


def _default_rule(kind, accessible, phase, flexible, film, target, target_phase,
                  permission='equilibrium'):
    precipitation = permission in ('equilibrium', 'precipitate_only')
    dissolution = permission in ('equilibrium', 'dissolve_only')
    if kind == 'pore':
        site = (dict(priority=1, weight=1.0)
                if precipitation and phase in flexible and phase not in film else None)
        return dict(dissolve=dissolution and accessible, volume=False, site=site)
    if kind == 'fill':
        if target:
            site = (dict(priority=0, weight=1.0) if precipitation and phase in film
                    else dict(priority=1, weight=1.0)
                    if precipitation and phase in flexible else None)
        else:
            site = (dict(priority=1, weight=1.0)
                    if precipitation and phase in flexible and phase not in film else None)
        return dict(dissolve=dissolution and accessible, volume=target, site=site)
    if kind == 'rock' and accessible:
        site = (None if phase in film or not precipitation
                else dict(priority=0, weight=1.0))
        return dict(dissolve=dissolution, volume=True, site=site)
    return dict(dissolve=False, volume=False, site=None)


def _normalize_rules(spec, rows, target, film, names, permissions):
    model = spec.get('model') if isinstance(spec.get('model'), dict) else {}
    declared_flexible = model.get('flexible_phases', spec.get('flexible_phases'))
    film_set = set(film)
    nonfilm = [k for k in names if k not in film_set]
    minerals = {k: {'permission': permissions.get(k, 'equilibrium')} for k in names}
    if all('phase_rules' not in row for row in rows):
        flexible = set(declared_flexible) if declared_flexible is not None else set(nonfilm)
        require(flexible <= set(nonfilm) and len(flexible) == len(set(flexible)),
                '弹性沉淀相清单无效')
        for row in rows:
            row['phase_rules'] = {
                phase: _default_rule(row['material_kind'],
                                     row['hydraulic_domain'] == '可达',
                                     phase, flexible, film_set, row is target, phase,
                                     permissions.get(phase, 'equilibrium'))
                for phase in names}
        return sorted(flexible)
    require(all('phase_rules' in row for row in rows),
            '分区反应权限不完整：部分区缺少 phase_rules')
    for row in rows:
        rules = row['phase_rules']
        require(isinstance(rules, dict) and set(rules) == set(names),
                f"区 {row['label']} 矿相清单已变化，请核对分区反应权限")
        material_rules.check_rules(row, minerals)
        kind = row['material_kind']
        accessible = row['hydraulic_domain'] == '可达'
        for phase, rule in rules.items():
            site = rule['site']
            permission = permissions.get(phase, 'equilibrium')
            if permission == 'precipitate_only':
                require(not rule['dissolve'],
                        f"区 {row['label']} · {phase} · dissolve 仅沉淀候选相不能启用溶解")
            elif permission == 'dissolve_only':
                require(site is None,
                        f"区 {row['label']} · {phase} · site 仅溶解相不能设置沉淀位置")
            if kind in ('pore', 'fill'):
                require(accessible, f"区 {row['label']} 完全孔隙区须可达")
                if phase in film_set:
                    require(site is not None if row is target else site is None,
                            f"区 {row['label']} 孔喉相 {phase} 只能属于目标区")
                if row is target and phase in film_set:
                    require(rule['volume'] and rule['dissolve'],
                            f"区 {row['label']} · {phase} 孔喉相须启用溶解与孔容反馈")
                if phase not in film_set and permission == 'dissolve_only':
                    require(rule['dissolve'],
                            f"区 {row['label']} · {phase} · dissolve 仅溶解相须启用溶解")
            elif kind == 'rock' and accessible:
                if permission == 'precipitate_only':
                    require(rule['volume'] and not rule['dissolve'] and site is not None,
                            f"区 {row['label']} · {phase} 可达原岩仅沉淀候选相须启用孔容反馈与沉淀位置且不得溶解")
                elif permission == 'dissolve_only':
                    require(rule['volume'] and rule['dissolve'] and site is None,
                            f"区 {row['label']} · {phase} 可达原岩仅溶解相须启用溶解与孔容反馈且不得设置沉淀位置")
                else:
                    require(rule['volume'] and rule['dissolve'],
                            f"区 {row['label']} · {phase} 可达原岩须启用溶解与孔容反馈")
                if phase in film_set:
                    require(site is None,
                            f"区 {row['label']} 孔喉相 {phase} 不能在原岩沉淀")
            else:
                require(site is None and not rule['dissolve'] and not rule['volume'],
                        f"区 {row['label']} 不可达或致密区不能设置反应权限")
        if row is target:
            for phase in film:
                require(rules[phase]['site'] is not None and rules[phase]['volume'],
                        f'孔喉沉淀相 {phase} 缺少目标区位置或孔容反馈')
    inferred = set()
    for row in rows:
        if row['material_kind'] in ('pore', 'fill'):
            inferred.update(phase for phase in nonfilm
                            if row['phase_rules'][phase]['site'] is not None)
    if declared_flexible is not None:
        require(isinstance(declared_flexible, (list, tuple))
                and len(set(declared_flexible)) == len(declared_flexible)
                and set(declared_flexible) == inferred,
                '弹性沉淀相清单与分区反应权限不一致')
        flexible = set(declared_flexible)
    else:
        flexible = inferred
    for row in rows:
        if row['material_kind'] in ('pore', 'fill'):
            sites = {phase for phase, rule in row['phase_rules'].items()
                     if rule['site'] is not None}
            restricted = set(row['restricted_precipitation_phases'])
            require(sites - restricted == set(flexible),
                    f"区 {row['label']} 非原岩沉淀权限与弹性相不一致")
    rocks = [row for row in rows if row['material_kind'] == 'rock'
             and row['hydraulic_domain'] == '可达']
    require(rocks, 'CT 模型须有可达原岩区')
    for row in rocks[1:]:
        require(row['phase_rules'] == rocks[0]['phase_rules'],
                '可达原岩区须具有相同的沉淀权限与孔容反馈')
    return sorted(flexible)


def _stock(rows, minerals, names, table, film, counts, voxel):
    solids = _table_solids(table)
    film_set = set(film)
    nonfilm = [k for k in names if k not in film_set]
    minerals_by = {m['name']: m for m in minerals}
    accessible = [row for row in rows if row['material_kind'] == 'rock'
                  and row['hydraulic_domain'] == '可达']
    isolated = [row for row in rows if row['material_kind'] == 'dense'
                or (row['material_kind'] == 'rock' and row['hydraulic_domain'] == '不可达')]
    precipitate_only = {m['name'] for m in minerals if m['permission'] == 'precipitate_only'}
    for row in rows:
        require(set(row['solid_mineral_fractions']) <= set(nonfilm),
                f"区 {row['label']} 固相清单含未知相或孔喉相")
        bad = sorted(k for k, value in row['solid_mineral_fractions'].items()
                     if k in precipitate_only and value)
        if bad:
            raise ValueError(
                f"区 {row['label']}（{row.get('material_kind')}/{row.get('hydraulic_domain')}）"
                f" · {bad[0]} · solid_mineral_fractions 仅沉淀候选相不得含初始库存份额")
    bulk = {row['label']: int(counts[row['label']])*voxel*(1-row['porosity'])
            for row in rows}

    def derive(selected):
        out = {k: 0.0 for k in names}
        for row in selected:
            for phase, fraction in row['solid_mineral_fractions'].items():
                out[phase] += bulk[row['label']]*fraction/solids[phase]['V_m3_mol']
        return out

    for k in precipitate_only:
        require(minerals_by[k]['inventory_mol'] in (None, 0),
                f'矿相 {k} · inventory_mol 仅沉淀候选相须从零库存开始，不得使用种晶')
    provided = {k: (0.0 if k in precipitate_only
                    and minerals_by[k]['inventory_mol'] is None
                    else minerals_by[k]['inventory_mol']) for k in nonfilm}
    any_set = any(v is not None for v in provided.values())
    if any_set:
        require(all(v is not None for v in provided.values()),
                '矿相初始库存须同时给出或同时留空')
        total_volume = sum(provided[k]*solids[k]['V_m3_mol'] for k in nonfilm)
        require(total_volume > 0, '可达原岩库存为空')
        accessible_amounts = {k: float(provided[k]) for k in nonfilm}
        fractions = {k: provided[k]*solids[k]['V_m3_mol']/total_volume
                     for k in nonfilm if provided[k] > 0}
        for row in accessible:
            row['solid_mineral_fractions'] = dict(fractions)
    else:
        derived = derive(accessible)
        accessible_amounts = {k: float(derived[k]) for k in nonfilm}
        require(sum(accessible_amounts.values()) > 0, '可达原岩库存为空')
    for k in film:
        accessible_amounts[k] = 0.0
    isolated_amounts = derive(isolated)
    isolated_amounts.update({k: 0.0 for k in film})
    for m in minerals:
        m['inventory_mol'] = float(accessible_amounts[m['name']])
    return accessible, isolated, accessible_amounts, isolated_amounts


def _recipes(spec, table):
    valence = table.get('valence') or {}
    solutions = spec.get('solutions')
    require(isinstance(solutions, dict) and solutions, 'CT 模型缺少进液配方')

    def clean_recipe(name, recipe):
        require(isinstance(recipe, dict), f'配方 {name} 格式无效')
        require(recipe.get('unit') == 'mol/kgw', 'CT 进液浓度单位必须为 mol/kgw')
        composition = recipe.get('composition')
        require(isinstance(composition, dict) and composition, f'配方 {name} 缺少组分')
        clean = {}
        for el, value in composition.items():
            require(isinstance(el, str) and el and el in valence,
                    f'配方 {name} 的元素 {el} 不在数据源中')
            require(type(value) in (int, float) and np.isfinite(value) and value >= 0,
                    f'配方 {name} 组分 {el} 数值非法')
            if value > 0:
                clean[el] = float(value)
        require(clean.get('H', 0) > 0, f'配方 {name} 缺少正氢组分')
        require(clean.get('Cl', 0) > 0, f'配方 {name} 缺少正氯组分（H/THelgeson NaCl 水相要求）')
        if table.get('balance_basis'):
            require(clean.get('O',0)>0 and 'Ti' not in clean,
                    f'配方 {name} 需要显式 O，Ti 只能由固相提供')
        row = deepcopy(recipe)
        row.update(name=name, unit='mol/kgw', composition=clean,
                   source=recipe.get('source', name))
        row.setdefault('lab', recipe.get('lab'))
        return row

    result = {key: clean_recipe(key, recipe) for key, recipe in solutions.items()}
    fluid = spec.get('fluid')
    require(isinstance(fluid, dict) and isinstance(fluid.get('name'), str)
            and fluid['name'], 'CT 模型缺少初始水')
    fname = fluid['name']
    if fname in result:
        composition = fluid.get('composition')
        require(isinstance(composition, dict), '初始水缺少组分')
        clean = {}
        for el, value in composition.items():
            require(el in valence, f'初始水的元素 {el} 不在数据源中')
            require(type(value) in (int, float) and np.isfinite(value) and value >= 0,
                    f'初始水组分 {el} 数值非法')
            if value > 0:
                clean[el] = float(value)
        require(clean.get('H', 0) > 0, f'配方 {fname} 缺少正氢组分')
        require(clean.get('Cl', 0) > 0, f'配方 {fname} 缺少正氯组分（H/THelgeson NaCl 水相要求）')
        require(clean == result[fname]['composition'], '初始水与配方不一致')
        require(fluid.get('unit', 'mol/kgw') == 'mol/kgw', 'CT 进液浓度单位必须为 mol/kgw')
    else:
        result[fname] = clean_recipe(fname, dict(fluid, unit=fluid.get('unit')))
    fluid = deepcopy(result[fname])
    stages = spec.get('stages')
    require(isinstance(stages, list) and stages, 'CT 模型缺少阶段计划')
    normalized = []
    for index, stage in enumerate(stages, 1):
        require(isinstance(stage, dict) and stage.get('fluid') in result,
                f'阶段 {index} 进液配方不存在')
        duration = stage.get('duration_s')
        require(type(duration) in (int, float) and np.isfinite(duration) and duration > 0,
                f'阶段 {index} 历时非法')
        temp = stage.get('temperature_C', spec.get('temperature_C'))
        require(type(temp) in (int, float) and np.isfinite(temp) and temp > -273.15,
                f'阶段 {index} 温度非法')
        row = deepcopy(stage)
        row['temperature_C'] = float(temp)
        if 'pressure_Pa' in stage:
            pressure = stage['pressure_Pa']
            require(type(pressure) in (int, float) and np.isfinite(pressure)
                    and pressure > 0, f'阶段 {index} 压力非法')
            row['pressure_Pa'] = float(pressure)
        if stage.get('transport_steps') is not None:
            require(type(stage['transport_steps']) is int and stage['transport_steps'] > 0,
                    f'阶段 {index} 输运步数非法')
        normalized.append(row)
    return result, fluid, normalized


def _boundary(spec):
    from .authoring import inlet_area
    boundary = spec.get('boundary')
    require(isinstance(boundary, dict), 'CT 模型缺少边界条件')
    require(boundary.get('mode') == 'discharge', 'CT 原生模型仅支持定流量驱动')
    inlet, outlet = boundary.get('inlet'), boundary.get('outlet')
    require(isinstance(inlet, str) and len(inlet) == 2 and inlet[0] in 'xyz'
            and inlet[1] in '+-', '入口面定义无效')
    require(outlet == inlet[0] + ('+' if inlet[1] == '-' else '-'),
            '入口和出口必须为相对的两个面')
    area = inlet_area(spec)
    require(isinstance(area, (int, float)) and np.isfinite(area) and area > 0,
            '无法计算入口面积')
    q, d = boundary.get('inlet_flow_m3_s'), boundary.get('darcy_m_s')
    if d is not None:
        require(type(d) in (int, float) and np.isfinite(d) and d > 0,
                'Darcy 通量须为正有限值')
        require(q is None or np.isclose(q, d*area, rtol=1e-12, atol=0),
                '入口流量与 Darcy 通量不一致')
        q = d*area
    require(type(q) in (int, float) and np.isfinite(q) and q > 0,
            '入口流量须为正有限值')
    out = deepcopy(boundary)
    out['inlet_flow_m3_s'] = float(q)
    if d is not None:
        out['darcy_m_s'] = float(d)
    return out, float(area), inlet[0]


def _normalize(spec, labels, explicit_source):
    ct_original = deepcopy(spec.get('ct_source') or {})
    sample = (spec.get('sample') or spec.get('specimen')
              or ct_original.get('sample_id') or ct_original.get('roi_id'))
    sample_label = sample or '未知样品'
    require(ct_original.get('structure_status') == 'verified', 'CT 结构包尚未核验')
    counts = ct_original.get('class_voxel_counts') or {}
    native = ct_original.get('native_shape_zyx')
    require(isinstance(native, list) and len(native) == 3
            and all(type(v) in (int, np.integer) and int(v) > 0 for v in native),
            'CT 原生尺寸无效')
    native = [int(v) for v in native]
    require(tuple(labels.shape) == tuple(native), 'CT 标签尺寸与结构包不符')
    require(labels.dtype == np.uint8, 'CT 标签须为 uint8')
    frame = ct_original.get('coordinate_frame') or {}
    spacing = frame.get('spacing_m_xyz')
    require(isinstance(spacing, list) and len(spacing) == 3
            and all(type(v) in (int, float) and np.isfinite(v) and v > 0 for v in spacing),
            'CT 体素尺寸无效')
    grid = spec.get('grid')
    require(isinstance(grid, dict), 'CT 反应网格未设置')
    dims = [grid.get(k) for k in ('nz', 'ny', 'nx')]
    require(all(type(v) in (int, np.integer) and int(v) > 0 for v in dims),
            'CT 反应网格无效')
    dims = [int(v) for v in dims]
    from .authoring import ct_grid_issue
    problem = ct_grid_issue(native, grid)
    require(not problem, problem)
    factors = {n//d for n, d in zip(native, dims)}
    require(set(map(str, np.unique(labels).tolist())) == set(counts.keys()),
            'CT 标签类别与绑定计数不符')
    for key, value in counts.items():
        require(int(np.count_nonzero(labels == int(key))) == int(value),
                f'CT 类别 {key} 体素数不符')
    temperature, pressure = spec.get('temperature_C'), spec.get('pressure_Pa')
    require(type(temperature) in (int, float) and np.isfinite(temperature)
            and temperature > -273.15,
            f'样品 {sample_label} · 初始状态 · temperature_C CT 初始温度非法')
    require(type(pressure) in (int, float) and np.isfinite(pressure) and pressure > 0,
            f'样品 {sample_label} · 初始状态 · pressure_Pa CT 初始压力非法')
    resolved = _resolve_source(spec, explicit_source)
    try:
        _check_point_source(resolved, resolved['table'], float(temperature), float(pressure))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise ValueError(
            f'样品 {sample_label} · 初始状态 · temperature_C/pressure_Pa · {exc}') from exc
    table = resolved['table']
    try:
        rows, target, film = _normalize_materials(spec, ct_original, table)
    except ValueError as exc:
        if str(exc).startswith('样品 '):
            raise
        raise ValueError(f'样品 {sample_label} · 材料配置 · {exc}') from exc
    minerals, names = _normalize_minerals(spec, table, film, sample_label)
    film = [k for k in names if k in set(film)]
    permissions = {m['name']: m['permission'] for m in minerals}
    try:
        flexible = _normalize_rules(spec, rows, target, film, names, permissions)
    except ValueError as exc:
        if str(exc).startswith('样品 '):
            raise
        raise ValueError(f'样品 {sample_label} · 分区权限 · {exc}') from exc
    try:
        recipes, fluid, stages = _recipes(spec, table)
    except ValueError as exc:
        if str(exc).startswith('样品 '):
            raise
        raise ValueError(f'样品 {sample_label} · 进液配方 · {exc}') from exc
    boundary, area, axis = _boundary(spec)
    require(_discharge_axis(boundary) == 'zyx'.index(axis), '边界入口轴不一致')
    background = spec.get('background') or (spec.get('model') or {}).get('background') or 'NaCl'
    mode = spec.get('mode') or (spec.get('model') or {}).get('mode') or 'SIA'
    activity_contract(background, mode)
    require(not (spec.get('gas') or {}).get('enabled', False)
            and not ((spec.get('model') or {}).get('gas') or {}).get('enabled', False),
            '单液相 CT 不允许独立气相')
    require(spec.get('hydraulic_feedback') in (None, 'dynamic'),
            'CT 模型需要动态水力反馈')
    feedback = _merge(DEFAULT_FEEDBACK, spec.get('feedback') or {})
    require(feedback['mode'] == 'class-material', 'CT 模型需要类别反馈模式')
    if spec.get('kinetics') is not None:
        require(isinstance(spec['kinetics'], dict), '动力学设置无效')
    kinetics = deepcopy(spec.get('kinetics')) if spec.get('kinetics') is not None else {
        'mode': 'local-equilibrium', 'rate_law': 'none'}
    film_settings = deepcopy(spec.get('film_settings')
                             or (spec.get('initial') or {}).get('film_settings')
                             or DEFAULT_FILM)
    require(isinstance(film_settings, dict), '孔喉膜设置无效')
    for key in ('diffusivity_m2_s', 'distance_m', 'thickness_m'):
        require(type(film_settings.get(key)) in (int, float)
                and np.isfinite(film_settings[key]) and film_settings[key] > 0,
                '孔喉膜参数非法')
    require(type(film_settings.get('max_water_fraction')) in (int, float)
            and 0 < film_settings['max_water_fraction'] <= 1, '孔喉膜水比例非法')
    mpi = spec.get('mpi') or {}
    if not isinstance(mpi, dict):
        mpi = {}
    ranks = mpi.get('mpi_ranks', 1)
    groups = mpi.get('component_groups', 1)
    require(type(ranks) is int and ranks > 0 and type(groups) is int and groups > 0
            and not ranks % groups, 'MPI 进程或组分分组无效')
    require(isinstance(sample, str) and sample, 'CT 样品身份缺失')
    voxel = float(np.prod(np.asarray(spacing, float)))
    return dict(
        ct=ct_original, native=native, dims=dims, factor=next(iter(factors)),
        spacing=list(spacing), voxel=voxel, resolved=resolved, rows=rows,
        target=target, film=film, flexible=flexible, minerals=minerals,
        permissions=permissions, names=names, recipes=recipes, fluid=fluid, stages=stages,
        boundary=boundary, area=area, axis=axis, background=background,
        mode=mode, feedback=feedback, kinetics=kinetics,
        film_settings=film_settings, ranks=ranks, groups=groups,
        sample=sample, temperature=float(temperature), pressure=float(pressure))


def _geometry_rows(norm):
    """Complete active-phase rules for the geometry snapshot and template."""
    film = set(norm['film'])
    candidates = list(norm['names'])
    active = dict(zip(norm['names'], norm['minerals']))
    rows = []
    for row in norm['rows']:
        g_row = deepcopy(row)
        rules = {}
        for phase in candidates:
            rules[phase] = deepcopy(row['phase_rules'][phase])
        g_row['phase_rules'] = rules
        rows.append(g_row)
    return rows, candidates


def _prepare(norm, labels):
    geom_model = dict(
        boundary=deepcopy(norm['boundary']),
        ct_source=dict(deepcopy(norm['ct']),
                       coordinate_frame=dict(deepcopy(norm['ct']['coordinate_frame']),
                                             axis_order='ZYX')),
        grid=dict(nz=norm['dims'][0], ny=norm['dims'][1], nx=norm['dims'][2]),
        pore_volume_m3=float(sum(int(norm['ct']['class_voxel_counts'][row['label']])
                                 * norm['voxel']*row['porosity']
                                 for row in norm['rows'])),
        materials=[], film_phases=list(norm['film']),
        flexible_phases=list(norm['flexible']))
    for row in norm['rows']:
        g_row = deepcopy(row)
        if g_row['material_kind'] == 'rock' and g_row['hydraulic_domain'] == '不可达':
            g_row['material_kind'] = 'dense'
        g_row['phase_rules'] = {k: deepcopy(row['phase_rules'][k]) for k in norm['names']}
        geom_model['materials'].append(g_row)
    geom = gct.prepare_geometry(labels, geom_model, film=norm['film_settings'])
    geom['flexible_phases'] = list(norm['flexible'])
    return geom


def _ledger(norm, geom, table, accessible, isolated, access_amounts, iso_amounts,
            feed):
    solids = _table_solids(table)
    names = norm['names']
    film = set(norm['film'])
    active_volume = float((geom['solid_m3']*geom['rock']).sum())
    isolated_volume = float((geom['solid_m3']*geom['isolated']).sum())
    require(active_volume > 0, 'CT 模型没有可达原岩体积')
    vm = np.array([solids[k]['V_m3_mol'] for k in names], dtype=float)
    prior = np.array([access_amounts[k] for k in names], dtype=float)
    old_active = active_volume
    new_active = float(vm @ prior)

    def atoms(amounts):
        elements = sorted({e for k, n in amounts.items() if n
                           for e in solids[k]['atoms']})
        return {e: float(sum(n*float(solids[k]['atoms'].get(e, 0.0))
                             for k, n in amounts.items())) for e in elements}

    dry = float(sum(access_amounts[k]*float(solids[k]['mass_kg_mol']) for k in names)
                + sum(iso_amounts[k]*float(solids[k]['mass_kg_mol']) for k in names))
    require(dry > 0, '原岩干质量为空')
    water_volume = float(np.sum(geom['pore_m3']))
    solvent_kg = water_volume*float(feed['free_water_kg_m3'])
    require(solvent_kg > 0, 'CT 初始水质量非法')
    mapped = {k: float(access_amounts[k]) for k in names if k not in film}
    require(any(v > 0 for v in mapped.values()), '原岩库存为空')
    return dict(
        WR=solvent_kg/dry,
        contact_mol_per_kgw={k: v/solvent_kg for k, v in mapped.items()},
        delta_active_pct=100.0*(new_active/old_active - 1.0),
        dry_kg=dry, mapped_atoms_mol=atoms(access_amounts),
        mapped_mol=mapped, new_active_m3=new_active,
        old_active_m3=old_active,
        omitted_atoms_mol={}, omitted_mol={},
        pools=dict(
            accessible=dict(atoms_mol=atoms(access_amounts),
                            original_mol={k: float(access_amounts[k]) for k in names},
                            volume_m3=active_volume),
            isolated=dict(atoms_mol=atoms(iso_amounts),
                          original_mol={k: float(iso_amounts[k]) for k in names},
                          volume_m3=isolated_volume)),
        sample=norm['sample'], solvent_kg=solvent_kg, sha256={})


def _feed(norm, table, waters, draft_only):
    if draft_only:
        initial = norm['recipes'][norm['fluid']['name']]
        h2o = gd.water_species(table)
        density = 1000.0
        solution_m3 = 1.0/density
        free_water_mol = solution_m3/(float(h2o['mass_kg_mol']) if density == 0 else 1.0)
        # Use a clean 1 kg water basis so draft hydration stays explicit.
        free_water_mol = 1.0/float(h2o['mass_kg_mol'])
        solution_m3 = free_water_mol*float(h2o['mass_kg_mol'])/density
        inventory = dict(initial['composition'])
        solvent_kg = 1.0
        return dict(mol_per_m3={k: v*1000.0 for k, v in inventory.items()},
                    free_water_kg_m3=1000.0), inventory
    initial = waters[norm['fluid']['name']]
    inventory = {k: float(v) for k, v in initial['inventory'].items()}
    require(inventory and all(v > 0 for v in inventory.values()), '初始水组分非法')
    solution_m3, free_water_mol = initial.get('solution_m3'), initial.get('free_water_mol')
    require(type(solution_m3) in (int, float) and solution_m3 > 0
            and type(free_water_mol) in (int, float) and free_water_mol > 0,
            '初始水溶液体积或水摩尔量非法')
    h2o = gd.water_species(table)
    kg_per_m3 = free_water_mol*float(h2o['mass_kg_mol'])/solution_m3
    return dict(mol_per_m3={k: v*kg_per_m3 for k, v in inventory.items()},
                free_water_kg_m3=kg_per_m3), inventory


def _totals(norm, table, access_amounts):
    solids = _table_solids(table)
    totals = {}
    for recipe in norm['recipes'].values():
        for el, value in recipe['composition'].items():
            totals[el] = max(totals.get(el, 0.0), float(value))
    for name, amount in access_amounts.items():
        if amount:
            for el, n in solids[name]['atoms'].items():
                if el != 'O' or table.get('balance_basis'):
                    totals[el] = totals.get(el, 0.0) + amount*float(n)
    require(totals.get('H', 0) > 0, '总组分缺少氢')
    require(all(np.isfinite(v) and v > 0 for v in totals.values()), '总组分数值非法')
    return totals


def _configs(norm, table, geom_rows, candidates, slots, target_index, totals,
             phases, dissolution_only, waters, draft_only):
    solids = _table_solids(table)
    film = set(norm['film'])
    # Reduced runtime configuration, matching the compiled CT contract.
    classes = {}
    for row in norm['rows']:
        classes[slots[row['label']]] = dict(
            role=row.get('interpretation') or row['name'],
            phi=float(row['porosity']),
            K_m2=float(row['permeability_m2'] if row['flow_enabled'] else 0.),
            material=dict(initial_state=INITIAL_STATE.get(row['initial_state'], 'retained_rock'),
                          permeability_exponent=row.get('permeability_exponent')))
    precip = {phase: {} for phase in phases}
    for phase in phases:
        for row in geom_rows:
            site = row['phase_rules'][phase]['site']
            if site is not None:
                precip[phase][slots[row['label']]] = deepcopy(site)
    hydraulics = dict(DEFAULT_HYDRAULICS)
    hydraulics['axis'] = norm['axis']
    hydraulics['absolute_pressure_Pa'] = norm['pressure']
    if not draft_only and waters:
        hydraulics.update(gd.hydraulic_reference(table, waters[norm['fluid']['name']]))
    runtime = dict(
        classes=classes, hydraulics=hydraulics, feedback=deepcopy(norm['feedback']),
        class_model=dict(precipitation=precip))
    # Full template configuration over all candidate solids.
    full_classes = {}
    for row in geom_rows:
        accessible = row['hydraulic_domain'] == '可达'
        rules = row['phase_rules']
        full_classes[slots[row['label']]] = dict(
            role=row.get('interpretation') or row['name'],
            phi=float(row['porosity']),
            K_m2=float(row['permeability_m2'] if row['flow_enabled'] else 0.),
            solid_volume_fractions=deepcopy(row['solid_mineral_fractions']),
            material=dict(
                initial_state=INITIAL_STATE.get(row['initial_state'], 'retained_rock'),
                name=row['name'],
                removed_fraction=1.0 if row['initial_state'] == 'reopened' else 0.0,
                permeability_exponent=row.get('permeability_exponent'),
                accessible=accessible,
                reactive_phases=[p for p in candidates
                                 if rules[p]['site'] is not None or rules[p]['dissolve']],
                volume_phases=[p for p in candidates
                               if rules[p]['volume'] and accessible]))
    template_precip = {phase: {} for phase in candidates}
    for phase in candidates:
        for row in geom_rows:
            site = row['phase_rules'][phase]['site']
            if site is not None:
                template_precip[phase][slots[row['label']]] = deepcopy(site)
    chemistry = dict(
        database=table.get('database'), equilibrium_phases=list(candidates),
        mineral_order=list(candidates), phase_profile='declared',
        database_phase_volumes={
            k: {'molar_volume_cm3_mol': solids[k]['V_m3_mol']*1e6,
                'source': norm['resolved']['source_name']} for k in candidates},
        factor=1, equilibrium_scaling='diagonal',
        initial_liquid_relaxation_s=0.0 if draft_only else 0.4,
        initial_fluid=norm['fluid']['name'],
        fluids={k: dict(name=k, source=v.get('source', k),
                        composition=deepcopy(v['composition']))
                for k, v in norm['recipes'].items()},
        events=deepcopy(norm['stages']), dissolve_only_phases=list(dissolution_only),
        shared_face_transport='directed', updates_per_event=2)
    template_config = dict(
        classes=full_classes,
        class_model=dict(
            precipitation=template_precip,
            capacity_limited_precipitation={p: 'wetted_target' for p in norm['film']},
            schema='frreact.class-material/1', chemistry='reactive',
            hydraulics='evolving', charge_policy='frreact.charge-z2/1'),
        chemistry=chemistry, schema='frreact.class-material/1', layer='generic-ct',
        inventory_source='declared', classification_version='generic-ct/1',
        resources=dict(archive_native_failure=True, chemistry_backend='mpi',
                       workers=1, ranks=norm['ranks']),
        hydraulics=deepcopy(hydraulics), feedback=deepcopy(norm['feedback']))
    model = dict(
        water_molar_mass_kg=float(gd.water_species(table)['mass_kg_mol']),
        ct_throat=dict(convention='local-component-v1'))
    parameters = dict(
        config=template_config, aliases={}, components=['water_tracer']+sorted(totals),
        recipes=[dict(id=k, composition=deepcopy(v['composition']),
                      source=v.get('source', k))
                 for k, v in norm['recipes'].items()],
        grid=dict(
            shape_zyx=list(norm['dims']),
            native_coordinates=dict(
                axis_order='ZYX', length_unit='m', shape_zyx=list(norm['native']),
                spacing=list(norm['spacing']),
                origin=norm['ct']['coordinate_frame'].get('origin_m_xyz', [0., 0., 0.]),
                direction=norm['ct']['coordinate_frame'].get(
                    'direction', np.eye(3).tolist())),
            factor=norm['factor'], mineral_order=list(candidates),
            hydraulic=dict(axis=norm['axis'], backend='PETSc',
                           flow_run='ct-class-darcy-reference'),
            phase_molar_volume_cm3_mol={k: solids[k]['V_m3_mol']*1e6 for k in candidates},
            database_phase_volumes={
                k: {'molar_volume_cm3_mol': solids[k]['V_m3_mol']*1e6,
                    'source': norm['resolved']['source_name']} for k in candidates},
            basis_database=table.get('database')),
        matched_grid=dict(common_shape_zyx=list(norm['dims']),
                          component_order=sorted(totals),
                          feed=norm['fluid']['name'], temperature_C=norm['temperature'],
                          target_inlet_m3_s=norm['boundary']['inlet_flow_m3_s']),
        target=target_index,
        target_inlet_m3_s=float(norm['boundary']['inlet_flow_m3_s']),
        database=table.get('database'), charges=dict(policy='declared'),
        vectors=dict(A0=norm['fluid']['name']))
    return runtime, dict(schema='frreact.a0-input/1',
                         database_sha256=table.get('sha256'),
                         parameters=parameters, model=model)


def _grid_arrays(geom, projection, dims):
    keys = ('shape_zyx', 'class_ids', 'class_roles', 'voxel_m3', 'count', 'rock',
            'isolated', 'pore_m3', 'mobile_by_class_m3', 'mobile_m3', 'film_m3',
            'film_parent', 'film_label', 'wall_area_m2', 'wet_area_m2',
            'exchange_m3_s', 'resolved_through_m3', 'throat_m3',
            'selected_body_m3', 'solid_m3')
    arrays = {key: np.asarray(geom[key]) for key in keys}
    arrays['shape_zyx'] = np.asarray(dims, dtype=int)
    arrays['port_sha256'] = np.array(str(geom['port_sha256']))
    for key, value in projection.items():
        if key in ('phase', 'water_components'):
            arrays[key] = np.asarray([str(x) for x in value])
        else:
            arrays[key] = np.asarray(value)
    return arrays


def _build_core(spec, labels, *, draft_only=False, explicit_source=None):
    build = _Build()
    stage_dir = None
    try:
        norm = _normalize(spec, labels, explicit_source)
        resolved, table0 = norm['resolved'], norm['resolved']['table']
        stage_dir = STAGING/uuid4().hex if not draft_only else None
        waters = None
        if not draft_only:
            table = gd.point(Path(resolved['path']), norm['temperature'],
                             norm['pressure'], capability=resolved['capabilities'])
            try:
                _check_point_source(resolved, table, norm['temperature'],
                                    norm['pressure'])
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                raise ValueError(
                    f"样品 {norm['sample']} · 初始状态 · temperature_C/pressure_Pa · {exc}"
                ) from exc
            dest = stage_dir/'systems'
            waters = {}
            for key, recipe in norm['recipes'].items():
                assay = dict(inventory=dict(recipe['composition']),
                             source=recipe.get('source', key),
                             lab=recipe.get('lab'))
                waters[key] = gd.solution(dest/('feed-'+key), table, assay,
                                          norm['background'])
        else:
            table = table0
        # Mineral molar volumes follow the evaluated table.
        solids = _table_solids(table)
        for m in norm['minerals']:
            m['database_phase'] = solids[m['name']]['label']
            m['molar_volume_m3_mol'] = solids[m['name']]['V_m3_mol']
        # Stock, geometry, projection.
        try:
            access_rows, iso_rows, access_amounts, iso_amounts = _stock(
                norm['rows'], norm['minerals'], norm['names'], table, norm['film'],
                norm['ct']['class_voxel_counts'], norm['voxel'])
        except ValueError as exc:
            if str(exc).startswith('样品 '):
                raise
            raise ValueError(f"样品 {norm['sample']} · 库存配置 · {exc}") from exc
        # Sync explicit mineral inventories after stock normalisation.
        for m in norm['minerals']:
            m['inventory_mol'] = float(access_amounts[m['name']])
        geom_rows, candidates = _geometry_rows(norm)
        geom = _prepare(norm, labels)
        feed, initial_inventory = _feed(norm, table, waters, draft_only)
        rock = _ledger(norm, geom, table, None, None, access_amounts,
                       iso_amounts, feed)
        # Class-slot mapping and target index follow sorted raw labels.
        slots = {row['label']: str(i+1) for i, row in enumerate(norm['rows'])}
        target_index = int(slots[norm['target']['label']])-1
        projection = gct.project_stocks(geom, rock=rock, table=table, feed=feed)
        phases = list(norm['names'])
        dissolution_only = [m['name'] for m in norm['minerals']
                            if m['permission'] == 'dissolve_only']
        precipitate_only = [m['name'] for m in norm['minerals']
                            if m['permission'] == 'precipitate_only']
        phase_permissions = {m['name']: m['permission'] for m in norm['minerals']}
        if not draft_only and precipitate_only:
            raise ValueError(
                f"样品 {norm['sample']} · 矿相 {precipitate_only[0]} · permission "
                '仅沉淀相在当前原生 CT 算子中没有独立库存保护（原生仅支持 '
                '-dissolve_only），已拒绝正式 CT 构建；请在模型编辑器改为平衡相/'
                '仅溶解相，或仅在单格预览使用')
        totals = _totals(norm, table, access_amounts)
        components = ['water_tracer'] + sorted(totals)
        runtime_config, template = _configs(
            norm, table, geom_rows, candidates, slots, target_index, totals,
            phases, dissolution_only, waters, draft_only)
        # Artifacts.
        labels_ref = build.object('labels', 'raw',
                                  np.asarray(labels, dtype=np.uint8).tobytes())
        grid_bytes = _npz(_grid_arrays(geom, projection, norm['dims']))
        grid_ref = build.object('grid', 'npz', grid_bytes)
        source_ref = dict(path=resolved['path'], sha256=resolved['sha256'])
        base_name = spec.get('name') or spec.get('specimen') or norm['sample']
        display_name = (base_name if str(base_name).endswith(' · GEMS3K')
                        else str(base_name) + ' · GEMS3K')
        snapshot = deepcopy(spec)
        # Generated outputs and prior package bindings are never authored model
        # inputs; excluding them keeps geometry identity stable across rebuilds.
        for generated in ('gem_ct', 'gem_system', 'gem_phase_map',
                          'modeling_decisions', 'class_inventory_mol'):
            snapshot.pop(generated, None)
        snapshot.update(
            name=display_name,
            chemistry_engine='GEMS3K', transport_backend='PETSc',
            database_id='', temperature_C=norm['temperature'],
            pressure_Pa=float(table['P_Pa'] if not draft_only else norm['pressure']),
            ct_source=deepcopy(norm['ct']), materials=deepcopy(geom_rows),
            minerals=deepcopy(norm['minerals']), solutions=deepcopy(norm['recipes']),
            fluid=deepcopy(norm['fluid']), stages=deepcopy(norm['stages']),
            grid={k: int(v) for k, v in zip(('nz', 'ny', 'nx'), norm['dims'])},
            boundary=deepcopy(norm['boundary']),
            hydraulic_feedback='dynamic', kinetics=deepcopy(norm['kinetics']),
            gas={'enabled': False},
            mpi=dict(mpi_ranks=norm['ranks'], component_groups=norm['groups']))
        geometry_bytes = _json(dict(
            schema='frreact.model-geometry/1',
            identity=dict(sample_id=norm['sample'],
                          roi_id=norm['ct'].get('roi_id')),
            sample_id=norm['sample'], project_id=spec.get('project_id'),
            model=snapshot, ct_source=deepcopy(norm['ct']),
            grid=snapshot['grid'], physics={},
            software_version='generic-ct', desktop_version='generic-ct',
            resources={}, solver={}))
        geometry_ref = build.object('geometry', 'json', geometry_bytes)
        template_ref = build.object('template', 'json', _json(template))
        rock_ref = build.object('rock', 'json', _json(rock))
        initial = dict(
            sample=norm['sample'], roi=norm['ct'].get('roi_id'),
            film_settings=deepcopy(norm['film_settings']),
            ports_sha256=str(geom['port_sha256']), label_to_slot=slots,
            held_isolated_mol={k: float(iso_amounts[k]) for k in norm['names']},
            omitted_accessible_mol={}, dry_kg=rock['dry_kg'],
            spacing_m=list(norm['spacing']),
            roles={row['label']: row['material_kind'] for row in norm['rows']},
            boundary=deepcopy(norm['boundary']), film_phases=list(norm['film']),
            grid_sha256=grid_ref['sha256'],
            ct_array_sha256=labels_ref['sha256'],
            source_template_sha256=template_ref['sha256'],
            precursor_mol=dict(rock['mapped_mol']), clock_s=0)
        initial_ref = build.object('initial', 'json', _json(initial))
        model = dict(
            chemistry_engine='GEMS3K', transport_backend='PETSc',
            scope='CT_PRODUCTION', sample=norm['sample'],
            specimen=spec.get('specimen') or spec.get('name') or norm['sample'],
            source_run=(spec.get('source_run') or norm['ct'].get('source_run')
                        or norm['ct'].get('run_id') or norm['ct'].get('sample_id')
                        or norm['ct'].get('roi_id') or norm['sample']),
            grid=grid_ref['sha256'], shape_zyx=list(norm['dims']),
            native_shape_zyx=list(norm['native']), ranks=norm['ranks'],
            phases=phases, dissolution_only=dissolution_only,
            precipitate_only=precipitate_only, phase_permissions=phase_permissions,
            components=components, background=norm['background'], mode=norm['mode'],
            roi=norm['ct'].get('roi_id'), area_m2=norm['area'], system=None,
            source_id=resolved['source_id'], source_name=resolved['source_name'],
            source_branch=resolved['branch'], source_fingerprint=resolved['fingerprint'],
            source_capabilities=deepcopy(resolved['capabilities']),
            generic_grid=True, generic_ct=True, film_phases=list(norm['film']),
            flexible_phases=list(norm['flexible']), phase_aliases={},
            initial_water=norm['fluid']['name'],
            initial_bath=norm['fluid']['name'],
            first_feed=norm['stages'][0]['fluid'],
            body_ids=sorted([slots[row['label']] for row in norm['rows']
                             if row['material_kind'] == 'rock'
                             and row['hydraulic_domain'] == '可达'], key=int))
        numeric = spec.get('numerics')
        if numeric is None:
            numeric = (spec.get('gem_ct') or {}).get('model', {}).get('numerics')
        if numeric is not None:
            from geochemistry.v250 import gem_numerics
            if gem_numerics.bounded(dict(numerics=numeric)):
                model['numerics'] = numeric
        rule_sources = (spec.get('gem_ct') or {}).get('model', {}).get(
            'phase_rule_sources')
        if rule_sources is not None:
            require(isinstance(rule_sources, dict)
                    and all(isinstance(a, str) and a and isinstance(b, str)
                            and b and a != b for a, b in rule_sources.items()),
                    '候选相规则来源映射无效')
            kept = {k: v for k, v in rule_sources.items() if k in phases}
            require(all(v in phases for v in kept.values()),
                    '候选相规则来源须保留在相表中')
            if kept:
                model['phase_rule_sources'] = deepcopy(kept)
        inputs = dict(grid=grid_ref, initial=initial_ref, rock=rock_ref,
                      source=source_ref, template=template_ref, labels=labels_ref,
                      geometry=geometry_ref)
        physical = dict(
            target=target_index,
            grid=dict(
                native_coordinates=dict(
                    axis_order='ZYX', length_unit='m',
                    shape_zyx=list(norm['native']), spacing=list(norm['spacing']),
                    origin=norm['ct']['coordinate_frame'].get('origin_m_xyz', [0., 0., 0.]),
                    direction=norm['ct']['coordinate_frame'].get(
                        'direction', np.eye(3).tolist())),
                factor=norm['factor'], shape_zyx=list(norm['dims']),
                hydraulic=dict(axis=norm['axis'], backend='PETSc',
                               flow_run='ct-class-darcy-reference')),
            config=deepcopy(runtime_config))
        if draft_only:
            plan_waters = {
                key: dict(inventory=dict(recipe['composition']),
                          source=recipe.get('source', key), lab=recipe.get('lab'))
                for key, recipe in norm['recipes'].items()}
        else:
            plan_waters = waters
        plan = dict(
            schema='frreact.gem-ct/1', model=model, inputs=inputs,
            initial=initial, table=table, physical=physical,
            initial_mol={m['name']: float(access_amounts[m['name']])
                         for m in norm['minerals']},
            reference_solid_m3=rock['old_active_m3'],
            steps=int(spec.get('steps', 16)), waters=plan_waters,
            template_totals=deepcopy(totals),
            flow=dict(transport=(spec.get('flow') or {}).get(
                'transport', 'superlu-dist-local'),
                resources=dict(component_groups=norm['groups'])))
        if not draft_only:
            dest = stage_dir/'systems'
            package = gd.assemble(dest/'model', table, totals, phases,
                                  norm['background'], norm['mode'])
            binding = package['binding']
            plan['model']['system'] = binding['sha256']
            gd.compile_systems(plan, dest)
            signature = fingerprint(dict(
                source=resolved['sha256'], template=template_ref['sha256'],
                geometry=geometry_ref['sha256'], grid=grid_ref['sha256'],
                labels=labels_ref['sha256'], table=table['sha256'],
                T_K=table['T_K'], P_Pa=table['P_Pa'], phases=phases,
                components=components, background=norm['background'],
                mode=norm['mode'], film=norm['film'], flexible=norm['flexible'],
                boundary=norm['boundary'], initial_mol=plan['initial_mol'],
                permissions=phase_permissions, precipitate_only=precipitate_only,
                phase_rule_sources=model.get('phase_rule_sources') or {},
                phase_rules={row['label']: {k: deepcopy(row['phase_rules'][k])
                                             for k in phases}
                             for row in geom_rows},
                recipes=norm['recipes'], fluid=norm['fluid'],
                stages=norm['stages'], film_settings=norm['film_settings'],
                kinetics=norm['kinetics'], target=target_index,
                config=runtime_config, feedback=norm['feedback'],
                steps=plan['steps']))
            final = SYSTEMS/signature
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                require(not final.is_symlink() and final.is_dir(),
                        '原生体系目标不是目录')
                require(_directory_matches(dest, final),
                        '相同签名的原生体系内容冲突，拒绝覆盖')
            else:
                os.rename(dest, final)
                build.systems.append(final)
            for pkg in plan['systems'].values():
                pkg['binding'] = _reflect_binding(pkg['binding'], dest, final)
            binding = _reflect_binding(binding, dest, final)
            spec['gem_system'] = binding
            spec['gem_phase_map'] = dict(
                system_sha256=binding['sha256'],
                entries={m['name']: dict(
                    phase=solids[m['name']]['label'],
                    species=solids[m['name']]['label'], role=m['permission'],
                    basis=f"{resolved['source_name']} {table['sha256']}")
                    for m in norm['minerals']})
            gd.verify(plan)
        # Sync authored spec.
        out = deepcopy(spec)
        out.update(
            name=display_name,
            chemistry_engine='GEMS3K', transport_backend='PETSc', database_id='',
            temperature_C=norm['temperature'],
            pressure_Pa=float(table['P_Pa'] if not draft_only else norm['pressure']),
            boundary=deepcopy(norm['boundary']),
            ct_source=deepcopy(norm['ct']), solutions=deepcopy(norm['recipes']),
            fluid=deepcopy(norm['fluid']), stages=deepcopy(norm['stages']),
            minerals=deepcopy(norm['minerals']),
            materials=deepcopy(norm['rows']),
            hydraulic_feedback='dynamic', kinetics=deepcopy(norm['kinetics']),
            gas={'enabled': False},
            mpi=dict(mpi_ranks=norm['ranks'], component_groups=norm['groups']),
            grid=deepcopy(snapshot['grid']), gem_ct=plan)
        if draft_only:
            out['gem_system'] = None
            out['gem_phase_map'] = dict(
                system_sha256=None,
                entries={m['name']: dict(
                    phase=solids[m['name']]['label'],
                    species=solids[m['name']]['label'], role=m['permission'],
                    basis=f"{resolved['source_name']} {table['sha256']}")
                    for m in norm['minerals']})
        else:
            out['gem_system'] = spec['gem_system']
            out['gem_phase_map'] = spec['gem_phase_map']
        # Class inventory follows rock_fraction shares over accessible classes.
        shares = np.asarray(projection['rock_fraction']).sum(axis=0)
        share_by_label = {str(int(cid)): float(shares[j])
                          for j, cid in enumerate(np.asarray(geom['class_ids']))}
        class_inventory = {}
        for row in out['materials']:
            share = share_by_label.get(row['label'], 0.0)
            class_inventory[row['label']] = {
                k: float(plan['initial_mol'][k])*share for k in phases}
            # Keep only active-phase rules in the authored snapshot.
            row['phase_rules'] = {k: deepcopy(row['phase_rules'][k]) for k in phases}
        out['class_inventory_mol'] = class_inventory
        return out, build
    except BaseException:
        build.rollback()
        raise
    finally:
        if stage_dir is not None:
            _remove_tree(stage_dir)


def _reflect_tree(value, stage, final):
    """Rewrite every native binding manifest entry after a staged move."""
    if isinstance(value, dict):
        if isinstance(value.get('entry'), str):
            entry = Path(value['entry']).resolve()
            stage, final = Path(stage).resolve(), Path(final).resolve()
            if entry.is_relative_to(stage):
                value['entry'] = str(final / entry.relative_to(stage))
        for key in list(value):
            if key != 'entry':
                value[key] = _reflect_tree(value[key], stage, final)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _reflect_tree(item, stage, final)
    return value


def ensure_stage_point(plan, key, t, p, points_dir=None):
    """Compile one absent generic stage package once, failing closed on stale artifacts."""
    from geochemistry.v250 import gem_conditions
    points = plan.setdefault('points', {})
    if key in points:
        gem_conditions.verify_point(plan, key, t, p)
        return points[key]
    root = Path(points_dir) if points_dir is not None else SYSTEMS / 'points'
    final = root / key
    if final.exists():
        raise ValueError('过期或未登记的阶段温压包已存在 ' + key)
    created_parent = not final.parent.exists()
    final.parent.mkdir(parents=True, exist_ok=True)
    stage = final.parent / ('.stage-' + key + '-' + uuid4().hex)
    stage.mkdir(parents=True)
    published = False
    try:
        candidate = gem_conditions.compile_point(plan, t, p, stage)
        probe = dict(plan, points={key: candidate})
        gem_conditions.verify_point(probe, key, t, p)
        _reflect_tree(candidate, stage, final)
        if final.exists():
            raise ValueError('阶段温压包发布时目标已存在 ' + key)
        os.rename(stage, final)
        published = True
        points[key] = candidate
        gem_conditions.verify_point(plan, key, t, p)
        return candidate
    except BaseException:
        if stage.exists():
            _remove_tree(stage)
        if published:
            _remove_tree(final)
            points.pop(key, None)
        if created_parent and final.parent.is_dir() and not any(final.parent.iterdir()):
            final.parent.rmdir()
        raise


def _stage_points(spec, *, old_points=None):
    """Compile changed-T/P stage packages into isolated generic storage.

    Existing valid packages are reused only after full re-verification.  New
    packages are built in staging, verified, and only then published; a failure
    leaves prior valid packages untouched.
    """
    from geochemistry.v250 import gem_conditions
    plan = spec['gem_ct']
    model = plan['model']
    points_dir = SYSTEMS / 'points'
    required = []
    for index, stage in enumerate(spec['stages'], 1):
        t = stage.get('temperature_C', spec['temperature_C'])
        p = stage.get('pressure_Pa', spec['pressure_Pa'])
        if (t, p) == (spec['temperature_C'], spec['pressure_Pa']):
            continue
        try:
            require(type(t) in (int, float) and np.isfinite(t)
                    and type(p) in (int, float) and np.isfinite(p)
                    and t > -273.15 and p > 0, '温压不完整')
            key = gem_conditions.point_key(plan, float(t), float(p))
            required.append((index, stage.get('fluid'), key, float(t), float(p)))
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise ValueError(f"样品 {model['sample']} · 阶段 {index} · {stage.get('fluid')} 温压体系生成失败 {exc}") from exc
    if not required:
        plan.pop('points', None)
        return []
    old_points = old_points if isinstance(old_points, dict) else {}
    compiled = {}
    staged = []
    published = []
    created_points_dir = False
    try:
        for index, bath, key, t, p in required:
            if key in compiled:
                continue
            try:
                if key in old_points:
                    candidate = deepcopy(old_points[key])
                    probe = dict(plan, points={key: candidate})
                    gem_conditions.verify_point(probe, key, t, p)
                    compiled[key] = candidate
                    continue
                final = points_dir / key
                if final.exists():
                    raise ValueError('过期或未登记的阶段温压包已存在 ' + key)
                if not points_dir.exists():
                    created_points_dir = True
                final.parent.mkdir(parents=True, exist_ok=True)
                stage = final.parent / ('.stage-' + key + '-' + uuid4().hex)
                stage.mkdir(parents=True)
                staged.append((stage, final, key, t, p))
                candidate = gem_conditions.compile_point(plan, t, p, stage)
                probe = dict(plan, points={key: candidate})
                gem_conditions.verify_point(probe, key, t, p)
                _reflect_tree(candidate, stage, final)
                compiled[key] = candidate
            except (ValueError, RuntimeError, OSError, KeyError) as exc:
                raise ValueError(f"样品 {model['sample']} · 阶段 {index} · {bath} 温压体系生成失败 {exc}") from exc
        for stage, final, key, t, p in staged:
            if final.exists():
                raise ValueError('阶段温压包发布时目标已存在 ' + key)
            os.rename(stage, final)
            published.append(final)
        plan['points'] = {key: compiled[key] for _, _, key, _, _ in required}
        plan['points'] = dict(plan['points'])
        for _, _, key, t, p in required:
            gem_conditions.verify_point(plan, key, t, p)
        return list(published)
    except BaseException:
        for stage, final, key, t, p in staged:
            _remove_tree(stage)
        for final in published:
            _remove_tree(final)
        if created_points_dir and points_dir.is_dir() and not any(points_dir.iterdir()):
            points_dir.rmdir()
        raise


def regenerate(draft, axes, selected, background, mode, *, numerics=None):
    """Rebuild a generic CT native package from its verified draft inputs."""
    from .gem_preflight import verify_ct_source
    activity_contract(background, mode)
    spec = deepcopy(draft)
    require(isinstance(spec.get('gem_ct'), dict)
            and (spec['gem_ct'].get('model') or {}).get('generic_ct')
            and (spec['gem_ct'].get('model') or {}).get('generic_grid'),
            '仅通用 CT 模型使用通用重新生成')
    plan = spec['gem_ct']
    model = plan['model']
    sample = model.get('sample') or spec.get('sample') or spec.get('specimen') or '未知样品'
    require(not (spec.get('gas') or {}).get('enabled', False)
            and not (model.get('gas') or {}).get('enabled', False),
            '单液相 CT 不允许独立气相。含气体系可用原生清单核对。')
    verify_ct_source(plan)
    source = deepcopy(plan['inputs']['source'])
    table = plan['table']
    rows = {r['key']: r for r in table['species']}
    spec['background'] = background
    spec['mode'] = mode
    spec['gas'] = {'enabled': False}
    from . import brothers as _brothers
    phases = _brothers.restore_candidates(spec, selected)
    film = _brothers._film_phases(plan)
    require(all(k in phases for k in film) and len(phases) > len(film),
            f'样品 {sample} · 模型矿相 · film_phases 保留孔喉沉淀相和至少一个原岩相')
    selected_set = set(phases)
    selected_nonfilm = selected_set - set(film)
    for item in spec['minerals']:
        name = item['name']
        require(name in rows,
                f'样品 {sample} · 矿相 {name} · 端元不在数据源中')
        permission = item.get('permission')
        require(permission in SOLID_STATES,
                f'样品 {sample} · 矿相 {name} · permission 反应权限无效')
        amount = item.get('inventory_mol')
        if name in film:
            require(permission == 'equilibrium',
                    f'样品 {sample} · 矿相 {name} · permission 孔喉相须参与平衡')
            require(amount in (None, 0), f'样品 {sample} · 矿相 {name} 孔喉相从零库存开始')
            item['inventory_mol'] = 0.0
        elif permission == 'precipitate_only':
            require(amount in (None, 0),
                    f'样品 {sample} · 矿相 {name} · inventory_mol '
                    '仅沉淀候选相须从零库存开始，不得使用种晶')
            item['inventory_mol'] = 0.0
        else:
            require(type(amount) in (int, float) and np.isfinite(amount) and amount >= 0,
                    f'样品 {sample} · 矿相 {name} · inventory_mol 初始库存非法')
            item['inventory_mol'] = float(amount)
    initial = plan.get('initial') or {}
    for field in ('held_isolated_mol', 'omitted_accessible_mol'):
        held = initial.get(field) or {}
        bad = sorted(k for k, value in held.items()
                     if value and k not in selected_set)
        require(not bad,
                f'样品 {sample} · 矿相 {bad[0] if bad else ""} · {field} '
                '不可移除具有固有库存的端元 ' + ', '.join(bad))
    for row in spec['materials']:
        rules = row.get('phase_rules')
        require(isinstance(rules, dict),
                f"样品 {sample} · 区 {row.get('label')} · phase_rules 分区反应权限不完整")
        missing = [k for k in phases if k not in rules]
        require(not missing,
                f"样品 {sample} · 区 {row.get('label')} · phase_rules 缺少候选相规则 "
                + ', '.join(missing))
        row['phase_rules'] = {k: deepcopy(rules[k]) for k in phases}
        fractions = row.get('solid_mineral_fractions') or {}
        bad = sorted(k for k, value in fractions.items()
                     if value and k not in selected_nonfilm)
        require(not bad,
                f'样品 {sample} · 区 {row.get("label")} · '
                f'{bad[0] if bad else ""} · solid_mineral_fractions '
                '不可移除含固相份额的端元 ' + ', '.join(bad))
        permissions = {m['name']: m['permission'] for m in spec['minerals']}
        seeded = sorted(k for k, value in fractions.items()
                        if value and permissions.get(k) == 'precipitate_only')
        require(not seeded,
                f"样品 {sample} · 区 {row.get('label')} · {seeded[0] if seeded else ''} · "
                'solid_mineral_fractions 仅沉淀候选相不得含初始库存份额')
        row['solid_mineral_fractions'] = {
            k: float(value) for k, value in fractions.items()
            if k in selected_nonfilm and value}
    model.update(phases=phases, background=background, mode=mode,
                 dissolution_only=[m['name'] for m in spec['minerals']
                                   if m['permission'] == 'dissolve_only'],
                 precipitate_only=[m['name'] for m in spec['minerals']
                                   if m['permission'] == 'precipitate_only'],
                 phase_permissions={m['name']: m['permission']
                                    for m in spec['minerals']})
    fluids = list(spec.get('solutions', {}).values())
    fluid = spec.get('fluid') or {}
    if fluid.get('name') not in (spec.get('solutions') or {}):
        fluids.append(fluid)
    totals = {}
    for recipe in fluids:
        formulation = recipe.get('name') or 'fluid'
        composition = recipe.get('composition')
        require(isinstance(composition, dict) and composition,
                f'样品 {sample} · 配方 {formulation} · composition 进液配方缺少组分')
        for el, value in composition.items():
            require(type(value) in (int, float) and np.isfinite(value) and value >= 0,
                    f'样品 {sample} · 配方 {formulation} · composition.{el} 数值非法')
            if value > 0:
                totals[el] = max(totals.get(el, 0.0), float(value))
    for item in spec['minerals']:
        amount = float(item.get('inventory_mol') or 0.0)
        if amount:
            for el, n in rows[item['name']]['atoms'].items():
                if el != 'O' or table.get('balance_basis'):
                    totals[el] = totals.get(el, 0.0) + amount * float(n)
    require(totals and totals.get('H', 0) > 0, f'样品 {sample} · 总组分缺少氢')
    require(all(np.isfinite(v) and v > 0 for v in totals.values()),
            f'样品 {sample} · 总组分数值非法')
    axes = list(axes)
    require(len(axes) == len(set(axes))
            and all(isinstance(el, str) and el and el != 'water_tracer' for el in axes),
            f'样品 {sample} · model.components 独立组分选择无效')
    missing_axes = sorted(set(totals) - set(axes))
    extra_axes = sorted(set(axes) - set(totals))
    require(not missing_axes and not extra_axes,
            f'样品 {sample} · model.components '
            f'缺 {", ".join(missing_axes) or "无"} 多 {", ".join(extra_axes) or "无"}；'
            '独立组分须覆盖原岩和三段供液。同步调整库存、流体及端元后再生成。')
    for recipe in fluids:
        formulation = recipe.get('name') or 'fluid'
        missing = sorted(set(recipe['composition']) - set(axes))
        require(not missing,
                f'样品 {sample} · 配方 {formulation} · composition 缺 {", ".join(missing)}；'
                '独立组分须覆盖原岩和三段供液。同步调整库存、流体及端元后再生成。')
    model['components'] = ['water_tracer'] + sorted(totals)
    plan['template_totals'] = totals
    from geochemistry.v250 import gem_numerics
    control = numerics if numerics is not None else (
        model.get('numerics', spec.get('numerics')))
    if control is not None:
        if gem_numerics.bounded(dict(numerics=control)):
            model['numerics'] = control
            spec['numerics'] = control
        else:
            model.pop('numerics', None)
            spec.pop('numerics', None)
    labels_ref = (plan.get('inputs') or {}).get('labels') or {}
    native = (spec.get('ct_source') or {}).get('native_shape_zyx')
    require(isinstance(labels_ref.get('path'), str) and isinstance(labels_ref.get('sha256'), str)
            and isinstance(native, list) and len(native) == 3,
            f'样品 {sample} · inputs.labels CT 标签来源无效')
    label_path = Path(labels_ref['path'])
    try:
        blob = label_path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f'样品 {sample} · inputs.labels CT 标签文件缺失 ' + label_path.name) from exc
    require(sha256(blob).hexdigest() == labels_ref['sha256']
            and labels_ref['sha256'] == plan.get('initial', {}).get('ct_array_sha256'),
            f'样品 {sample} · inputs.labels CT 标签摘要已变化')
    labels = np.frombuffer(blob, dtype=np.uint8).reshape(tuple(int(v) for v in native))
    old_points = deepcopy((draft.get('gem_ct') or {}).get('points') or {})
    out, build = _build_core(spec, labels, draft_only=False, explicit_source=source)
    published_points = []
    try:
        published_points = _stage_points(out, old_points=old_points)
        verify_ct_source(out['gem_ct'])
        _brothers.validate_binding(out)
        from . import modeling_decisions as md
        previous = draft.get('modeling_decisions') if isinstance(
            draft.get('modeling_decisions'), dict) else {}
        out.pop('modeling_decisions', None)
        resolved = md.default_decisions(out)
        resolved['elements'] = list(axes)
        resolved['endmembers'] = list(phases)
        resolved['selection_modes'] = dict(resolved.get('selection_modes') or {})
        resolved['selection_modes']['elements'] = 'explicit'
        resolved['selection_modes']['endmembers'] = 'explicit'
        resolved['native_valid'] = True
        resolved['invalidated_native'] = []
        resolved['workspace'] = deepcopy(previous.get('workspace') or {})
        resolved['rebuilt_from'] = dict(axes=list(axes), endmembers=list(phases),
                                        background=background, mode=mode)
        out['modeling_decisions'] = resolved
        checked = md.check_modeling_issues(out)
        require(checked.get('ok') and checked.get('dispatchable'),
                '重新生成后的建模决策未通过校验: ' + '；'.join(
                    x.get('message', '') for x in (checked.get('errors') or [])[:4]))
    except BaseException:
        for path in published_points:
            _remove_tree(path)
        points_dir = SYSTEMS / 'points'
        if points_dir.is_dir() and not any(points_dir.iterdir()):
            points_dir.rmdir()
        build.rollback()
        raise
    return out


def verified_labels(spec, cat, project_id):
    """Read the selected CT import only after checking its receipt and archive."""
    from .ct_archive import current_receipt
    from .authoring import checked_labels
    ct = spec.get('ct_source')
    require(isinstance(ct, dict), 'CT 模型缺少结构包来源')
    field = cat.get_field_set(ct.get('field_set_id'))
    require(field and field['format'] == 'raw', '找不到已选 CT 结构包，请返回样品重新绑定')
    run = cat.get_run(field['run_id'])
    require(run and run['sample_id'] == ct.get('sample_id')
            and run['project_id'] == project_id,
            'CT 导入记录属于其他样品或项目，请返回样品核对')
    meta = json.loads(field['meta_json'])
    receipt = current_receipt(meta.get('structure_import') or {})
    raw = meta.get('arrays', {}).get('rock_phase_labels') or {}
    require(receipt.get('status') == 'verified'
            and receipt.get('archive_sha256') == ct.get('archive_sha256')
            and receipt.get('coordinate_frame') == ct.get('coordinate_frame'),
            'CT 导入收据、坐标或原始标签与样品不符，请重新核对结构包')
    require(raw.get('dtype') == 'uint8'
            and raw.get('counts') == ct.get('class_voxel_counts'),
            'CT 标签数与绑定记录不符')
    container = Path(meta.get('container', ''))
    require(container.is_file(), '已选 CT 结构包文件缺失，请返回样品恢复原文件')
    labels = checked_labels(spec, meta)
    prior = ((spec.get('gem_ct') or {}).get('inputs') or {}).get('labels', {}).get('sha256')
    require(prior is None or prior == raw.get('sha256'),
            '已保存 CT 标签与当前结构包不一致，请重新生成模型')
    return labels


def from_ct(spec, cat, project_id, *, draft_only=False, source=None):
    """Compile an ordinary CT model from its verified structure and authored inputs."""
    labels = verified_labels(spec, cat, project_id)
    fresh = deepcopy(spec)
    # Drafts and native rebuilds use the verified selected import verbatim.
    fresh['ct_source'] = deepcopy(spec['ct_source'])
    out, _build = _build_core(fresh, labels, draft_only=draft_only,
                              explicit_source=source)
    return out
