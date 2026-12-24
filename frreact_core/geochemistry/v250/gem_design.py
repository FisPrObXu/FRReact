"""Compile a single-liquid CT model from explicit assays, minerals and class rules."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from copy import deepcopy

import numpy as np

from .gem_aqueous import build_liquid
from .gem_decisions import (activity_contract, verify_model_activity,
                            native_ipm_activity, native_ipm_gas)
from .gem_system import parse as _parse_ipm
from .gem_ct_batch import Audit
from .gem_node import GemNode
from .gem_system import register, fingerprint, require, verified, check_tp
from .ct_verification_store import hashfile, load
from .ct_inlet import put
from .gem_ct_feedback import material_from_projection

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT/'var/runtime/chemistry/gems3k'
GAS = ('g','f')


def generic_model(model):
    """Identify plans that select an explicit source-specific fluid binding."""
    return bool(isinstance(model, dict) and (
        model.get('generic_ct') or model.get('generic_grid')
        or model.get('source_capabilities')))


def water_species(table):
    """Return the single canonical native water DC record, failing closed."""
    rows = [r for r in (table or {}).get('species') or []
            if isinstance(r, dict) and r.get('key') == 'H2O(aq)']
    require(len(rows) == 1, '标准表必须恰含一个 H2O(aq) 水物种')
    row = rows[0]
    require(row.get('state') == 'Aqueous', 'H2O(aq) 必须为水相物种')
    require(row.get('charge') == 0, 'H2O(aq) 电荷必须为零')
    atoms = row.get('atoms')
    require(isinstance(atoms, dict) and set(atoms) == {'H', 'O'}
            and atoms.get('H') == 2 and atoms.get('O') == 1,
            'H2O(aq) 原子组成必须为 H2O')
    mass = row.get('mass_kg_mol')
    require(type(mass) in (int, float) and math.isfinite(mass) and mass > 0,
            'H2O(aq) 摩尔质量无效')
    return row


def _fluid_key(model, key, waters, label):
    require(isinstance(key, str) and key,
            f'CT 模型缺少显式 {label} 键')
    if waters is not None:
        require(isinstance(waters, dict) and key in waters,
                f'CT 模型 {label} 未在水域配方中定义: {key}')
    return key


def initial_water_key(model, waters=None):
    """Resolve initial water; registered CT models must declare it explicitly."""
    if generic_model(model):
        key = _fluid_key(model, model.get('initial_water'), waters, 'initial_water')
        bath = _fluid_key(model, model.get('initial_bath'), waters, 'initial_bath')
        require(key == bath, 'CT 模型 initial_water 与 initial_bath 不一致')
        return key
    key = model.get('initial_water', model.get('initial_bath', 'W'))
    require(isinstance(key, str) and key, 'CT 模型初始水键无效')
    return key


def initial_bath_key(model, waters=None):
    """Resolve the initial bath label; legacy plans retain their W fallback."""
    if generic_model(model):
        return initial_water_key(model, waters)
    key = model.get('initial_bath', model.get('initial_water', 'W'))
    require(isinstance(key, str) and key, 'CT 模型初始浴键无效')
    return key


def first_feed_key(model, waters=None):
    """Resolve the first injected feed; legacy plans retain their G default."""
    if generic_model(model):
        return _fluid_key(model, model.get('first_feed'), waters, 'first_feed')
    key = model.get('first_feed', 'G')
    require(isinstance(key, str) and key, 'CT 模型首阶段进液键无效')
    return key


AQUEOUS_INITIALIZATION = 'aqueous-only-v1'


def aqueous_initialization(plan):
    """An absent key identifies a legacy request. Never reinterpret its A0."""
    if 'initialization' not in plan:
        return False
    require(plan['initialization'] == AQUEOUS_INITIALIZATION, 'Unknown CT initialization')
    return True


SOLID_PERMISSIONS = ('equilibrium', 'dissolve_only', 'precipitate_only')


def model_permissions(model):
    """Return validated per-phase permissions, preserving legacy plans."""
    phases = model.get('phases') or []
    declared = model.get('phase_permissions')
    if declared is None:
        dissolved = set(model.get('dissolution_only') or ())
        result = {k: ('dissolve_only' if k in dissolved else 'equilibrium')
                  for k in phases}
        return result
    require(isinstance(declared, dict) and set(declared) == set(phases)
            and all(v in SOLID_PERMISSIONS for v in declared.values()),
            'CT 模型矿相反应权限无效')
    require(set(model.get('dissolution_only') or ())
            == {k for k, v in declared.items() if v == 'dissolve_only'},
            'CT 模型仅溶解相清单与相权限不一致')
    require(set(model.get('precipitate_only') or ())
            == {k for k, v in declared.items() if v == 'precipitate_only'},
            'CT 模型仅沉淀相清单与相权限不一致')
    return dict(declared)


def require_ct_permissions(model):
    """Fail closed where the native CT operator cannot protect new precipitate."""
    permissions = model_permissions(model)
    blocked = sorted(k for k, v in permissions.items()
                     if v == 'precipitate_only')
    require(not blocked,
            'CT 模型 · 矿相 ' + (blocked[0] if blocked else '') +
            ' · permission 仅沉淀相在当前原生 CT 算子中没有独立库存保护'
            '（原生仅支持 -dissolve_only），禁止发布正式输运包；'
            '请在模型编辑器改为平衡相/仅溶解相，或仅在单格预览使用')
    return permissions


def validate_generic_model(plan):
    """Validate explicit fluid keys, film declaration and water DC identity."""
    model = plan['model']
    require(isinstance(model.get('phases'), list) and model['phases']
            and all(isinstance(k, str) and k for k in model['phases'])
            and len(set(model['phases'])) == len(model['phases']),
            'Invalid CT phases')
    waters = plan.get('waters')
    require(isinstance(waters, dict) and waters, 'CT 模型缺少水域配方')
    water_species(plan.get('table') or {})
    initial = initial_water_key(model, waters)
    initial_bath_key(model, waters)
    first_feed_key(model, waters)
    _, film = film_and_stock_phases(plan)
    model_permissions(model)
    declared = (plan.get('initial') or {}).get('film_phases')
    if declared is not None:
        require(isinstance(declared, list) and declared == film,
                'CT 模型与初始对象的孔喉相不一致')
    require(initial in waters, 'CT 模型初始水未定义')
    return True


def _capability_window(capability):
    if isinstance(capability, (list, tuple)) and len(capability) == 4:
        return tuple(float(x) for x in capability)
    node = capability
    if isinstance(node, dict):
        if isinstance(node.get('capabilities'), dict):
            node = node['capabilities'].get('ct_projection', node)
        elif isinstance(node.get('ct_projection'), dict) and 'temperature_window_C' not in node:
            node = node['ct_projection']
        try:
            tw = node['temperature_window_C']
            pw = node['pressure_window_Pa']
            if len(tw) != 2 or len(pw) != 2:
                raise KeyError
            return (float(tw[0]), float(tw[1]), float(pw[0]), float(pw[1]))
        except (KeyError, TypeError, ValueError, IndexError):
            raise ValueError('数据源能力缺少 CT 温压编译窗口') from None
    raise ValueError('数据源能力缺少 CT 温压编译窗口')


def point(source, celsius, pascal, *, capability=None):
    """Keep the thermodynamic library separate from PETSc and TNode."""
    from frreact_desktop.core import gem_source_registry as registry
    # Validate the registered canonical template rather than trusting a file
    # merely because a caller supplied a path.
    resolved = registry.resolve_ct_source(
        source if isinstance(source, dict) else dict(path=str(source)),
        require_supported=capability is None)
    source = Path(resolved['path'])
    if capability is None:
        capability = resolved['capabilities']
    elif isinstance(capability, dict) and isinstance(resolved.get('capabilities'), dict):
        # A caller may cache the window in a saved model, but it must still
        # agree with the capability record bound to the source actually read.
        if capability != resolved['capabilities']:
            require(False, '数据源能力登记已变更，保存的编译能力与当前来源不符')
    t0, t1, p0, p1 = _capability_window(capability)
    if not (t0 <= float(celsius) <= t1 and p0 <= float(pascal) <= p1):
        raise ValueError('温压点超出已登记 CT 编译窗口')
    env = ROOT/'var/development/GEM-R1/third-party/rkt/env/lib'
    run = subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('standard_state.py')),
                          str(celsius),str(pascal),'--window',
                          repr(t0),repr(t1),repr(p0),repr(p1)], input=source.read_bytes(),
                         env=dict(os.environ, LD_LIBRARY_PATH=str(env),
                                  PYTHONPATH=str(env/'python3.12/site-packages')),
                         capture_output=True)
    require(not run.returncode, run.stderr.decode()[-1000:])
    return json.loads(run.stdout)


def record_audit(table, probes=None, *, limits=None):
    """Run the isolated raw-record coverage probe for a registered source table."""
    env = ROOT/'var/development/GEM-R1/third-party/rkt/env/lib'
    args = [sys.executable, '-B', str(Path(__file__).with_name('standard_state.py')),
            '--record-audit']
    if limits is not None:
        if isinstance(limits, dict):
            from frreact_desktop.core.gem_source_registry import tp_window
            window = tp_window(limits)
        else:
            window = tuple(float(x) for x in limits)
        if window is None or len(window) != 4:
            raise ValueError('数据源缺少已登记 CT 温压窗口')
        args += ['--window', *[repr(x) for x in window]]
    if probes:
        args += ['--probes-json', json.dumps(list(probes))]
    run = subprocess.run(args, input=json.dumps(table).encode(),
                         env=dict(os.environ, LD_LIBRARY_PATH=str(env),
                                  PYTHONPATH=str(env/'python3.12/site-packages')),
                         capture_output=True)
    require(not run.returncode, run.stderr.decode()[-1000:])
    return json.loads(run.stdout)


def _activity_options(model):
    code = (model.get('activity_code') or model.get('aqueous_code')
            or model.get('aqueous_model') or 'H')
    if isinstance(code, dict):
        params = code.get('params', code.get('parameters'))
        code = code.get('code', 'H')
    else:
        params = model.get('activity_params',
                           model.get('activity_parameters',
                                     model.get('aqueous_params')))
    contract = activity_contract(model.get('background'), model.get('mode'),
                                 code=code, params=params)
    effective = contract['effective']
    return (effective['code'], effective['params'], effective['background'],
            effective['mode'])


def assemble(dest, table, totals, phases, background=None, mode='SIA', *,
             code='H', params=None, convergence=None):
    contract = activity_contract(background, mode, code=code, params=params)
    effective = contract['effective']
    template = register(RUNTIME/'series1/series1-dat.lst','GEMS3K series1 IPM controls')
    supplied = effective['params'] if (code != 'H' or params is not None) else None
    binding = build_liquid(template,dest,table,totals,phases,
                           background=effective['background'],convergence=convergence,
                           code=effective['code'],params=supplied,
                           mode=effective['mode'])
    binding['mode'] = effective['mode']
    binding['activity_code'] = effective['code']
    binding['activity_params'] = list(effective['params'])
    with GemNode(binding) as native:
        Audit(binding,native.dump(),table)
        # Match the stored DCH Celsius axis and check_node's conversion.
        check_tp(binding['system'], round(table['T_K']-273.15, 10), table['P_Pa'])
        return dict(binding=binding,identity=native.identity)


def solution(dest, table, assay, background=None, mode='SIA', *,
             code='H', params=None):
    inventory = assay['inventory']
    package = assemble(dest,table,inventory,[],background,mode,
                       code=code,params=params)
    with GemNode(package['binding']) as node:
        trial = node.dump()
        result,stats = node.solve(trial)
        audit = Audit(package['binding'],trial,table)
        audit.check(trial,result,1.)
        volume = result['vPS'][0]
        water = result['xPA'][0]
        mass = result['mPS'][0]
        solvent = water*audit.mass[audit.n-1]
        require(volume>0 and solvent>0 and mass>solvent,'Invalid feed quantities')
        return dict(inventory=inventory,source=assay['source'],lab=assay['lab'],
                    system=package['binding']['sha256'],pH=result['pH'],ionic_strength=result['IS'],
                    solution_m3=volume,free_water_mol=water,density_kg_m3=mass/volume,
                    chloride_mol_kg=inventory['Cl']/solvent,solute_g_kg=1000*(1-solvent/mass),
                    charge_mol_eq=result['bPS'][-1],native=result)


def hydraulic_reference(table, water):
    from chemicals.viscosity import mu_IAPWS
    # USGS WSP 2321 App D, eq D3. Constant W chloride-equivalent NaCl proxy.
    t = table['T_K']-273.15
    m = water['chloride_mol_kg']
    require(10<=t<=350 and 0<=m<=5 and 1e5<=table['P_Pa']<=5e7,'Outside brine proxy')
    mu = mu_IAPWS(table['T_K'],table['denW'][0])
    factor = 1+.0816*m+.0122*m*m+.000128*m**3+.000629*t*(1-math.exp(-.7*m))
    return dict(absolute_pressure_Pa=table['P_Pa'], density_kg_m3=water['density_kg_m3'],
                viscosity_Pa_s=mu*factor)


def film_and_stock_phases(plan):
    """Resolve declared film phases; old plans keep their historical trailing pair."""
    model = plan['model']
    phases = list(model.get('phases') or [])
    declared = model.get('film_phases')
    if declared is None:
        if generic_model(model):
            require(False, 'Invalid film phases for CT model')
        # Historical projections append the two film phases after rock phases.
        declared = phases[-2:] if len(phases) >= 2 else []
    require(isinstance(declared, (list, tuple))
            and all(isinstance(k, str) and k for k in declared),
            'Invalid film phases for CT model')
    declared = list(declared)
    if generic_model(model):
        require(declared, 'Invalid film phases for CT model')
    require(len(set(declared))==len(declared) and set(declared)<=set(phases)
            and len(phases)-len(declared) >= 1,
            'Invalid film phases for CT model')
    stock = [k for k in phases if k not in declared]
    require(stock + declared == phases, 'Invalid film phases for CT model')
    return stock, declared


def class_projection(plan, geom, names, vm):
    """Distribute finite class totals over that class only, using native solid volumes."""
    model = plan['model']
    allocation = model['class_stock_mol']
    slots = plan['initial']['label_to_slot']
    ids = list(map(str, geom['class_ids']))
    require(isinstance(allocation, dict) and set(allocation)==set(slots)
            and len(set(slots.values()))==len(slots), 'Invalid CT class inventory labels')
    totals = np.zeros((len(ids),len(names)))
    for label, values in allocation.items():
        require(set(values)==set(model['phases']) and str(slots[label]) in ids
                and all(type(v) in (int,float) and np.isfinite(v) and v>=0
                        and (k in names or v==0) for k,v in values.items()),
                'Invalid CT class inventory '+label)
        totals[ids.index(str(slots[label]))] = [values[k] for k in names]
    solid = geom['solid_m3'] * geom['rock']
    capacity = solid.sum(axis=0)
    require(np.isclose(capacity.sum(),plan['reference_solid_m3'],rtol=1e-12,atol=0)
            and set(model['body_ids'])=={k for k,r in zip(ids,geom['rock']) if r}
            and np.array_equal(capacity>0,totals.sum(1)>0)
            and np.allclose(totals.sum(0),[plan['initial_mol'][k] for k in names],rtol=1e-13,atol=0),
            'CT class inventory does not close against reactive volume and phase totals')
    shares = np.divide(solid,capacity,out=np.zeros_like(solid),where=capacity>0)
    stock = shares[:,:,None]*totals[None,:,:]
    # Revalue exactly the same moles at each T/P. No inter-class pore borrowing.
    pore = geom['pore_m3'] - shares * (totals@vm-capacity)
    require(np.all(pore[solid>0]>0),'CT class inventory exceeds the local solid capacity')
    return stock,pore


def geometry(plan):
    a = plan['initial']
    files = plan['inputs']
    with np.load(files['grid']['path'], allow_pickle=False) as z:
        g = {k:z[k] for k in ('class_ids','shape_zyx','film_label','voxel_m3','count','pore_m3',
             'rock_fraction','wall_area_m2','film_parent','throat_m3','solid_m3','rock','isolated')}
    # Resolve the native shape from the plan or from coarse shape x factor.
    coarse = tuple(int(x) for x in np.asarray(g['shape_zyx']).tolist())
    grid_cfg = (plan.get('physical') or {}).get('grid') or {}
    model_decl = plan.get('model') or {}
    if 'factor' in grid_cfg:
        factor = grid_cfg['factor']
    elif model_decl.get('generic_ct') or model_decl.get('generic_grid') or model_decl.get('source_capabilities'):
        require(False, 'Missing CT grid factor')
    else:
        factor = 12
    require(type(factor) is int and factor >= 1, 'Invalid CT grid factor')
    native = ((plan.get('model') or {}).get('native_shape_zyx')
              or plan.get('native_shape_zyx')
              or tuple(n * int(factor) for n in coarse))
    native = tuple(int(x) for x in native)
    require(len(native)==3 and all(x > 0 for x in native),'Invalid native CT shape')
    require(all(n == int(f) * int(c) for n, c, f in
                zip(native, coarse, (factor, factor, factor))),'Invalid native CT grid factor')
    model_shape = (plan.get('model') or {}).get('shape_zyx')
    if model_shape is not None:
        require([int(x) for x in model_shape] == list(coarse),'Invalid CT model shape')
    if grid_cfg.get('shape_zyx') is not None:
        require([int(x) for x in grid_cfg['shape_zyx']] == list(coarse),
                'Invalid CT grid shape')
    labels = np.fromfile(files['labels']['path'],dtype=np.uint8).reshape(native)
    slots = [int(a['label_to_slot'][str(i)]) for i in g['class_ids']]
    if slots != g['class_ids'].tolist():
        lookup = np.zeros(256,dtype=np.uint8)
        lookup[g['class_ids']] = slots
        labels = lookup[labels]
        require(labels.min()>0 and len(set(slots))==len(slots),'Invalid CT label mapping')
        g['film_label'] = lookup[int(g['film_label'])]
        new_ids = np.arange(1,len(plan['physical']['config']['classes'])+1)
        require(set(slots) <= set(new_ids.tolist()),'Invalid CT class mapping')
        g['class_ids'] = new_ids
        for k in ('count','rock_fraction','pore_m3','solid_m3','rock','isolated'):
            x = g[k]
            g[k] = np.zeros((*x.shape[:-1],len(g['class_ids'])),dtype=x.dtype)
            g[k][...,np.array(slots)-1] = x
    stock_names, film_names = film_and_stock_phases(plan)
    rows = {r['key']:r for r in plan['table']['species']}
    vm = np.array([rows[k].get('V_geometry_m3_mol',rows[k]['V_m3_mol']) for k in stock_names])
    stock = np.array([plan['initial_mol'][k] for k in stock_names])
    require((stock>=0).all() and np.isfinite(stock).all(),'Illegal inventory')
    diff = vm@stock - plan['reference_solid_m3']
    pore = g['pore_m3']-diff*g['rock_fraction']
    initial = g['rock_fraction'].sum(1)[:,None]*stock
    if a.get('retain_dissolution_axes'):
        require('class_stock_mol' in model_decl and a['retain_dissolution_axes']==model_decl['dissolution_only'],
                'Inconsistent dissolution-only stock axes')
    if 'class_stock_mol' in model_decl:
        g['class_stock_mol'],pore = class_projection(plan,g,stock_names,vm)
        initial = g['class_stock_mol'].sum(1)
    require((pore>=0).all() and (pore.sum(1)>0).all(),'Insufficient precursor pore volume')
    g.update(phase=np.array(stock_names),vm_m3_mol=vm,initial_mol=initial,
             projected_pore_m3=pore)
    model = plan['model']
    permissions = require_ct_permissions(model)
    aliases = model.get('phase_aliases')
    if aliases is None:
        aliases = {}
    material = material_from_projection(g,plan['table'],plan['physical']['config'],aliases=aliases,
                                       dissolution_only=model['dissolution_only'],
                                       film_phases=film_names,
                                       body_ids=model.get('body_ids'),
                                       permissions=permissions)
    require(material.ids[plan['physical']['target']]==str(int(g['film_label'])),'Wrong film slot')
    return g,labels,material


def groups(material, layout, shared, initial, table, axes):
    """A group shares a genuine DCH. Zero element axes never receive filler amounts."""
    phases = list(material.phases)
    atoms = {r['key']:set(r['atoms'])-{'O'} for r in table['species']}
    n = layout.n_mobile
    result = {}
    # Preserve the native phase set across depletion. The finite upper
    # bound remains exactly zero for each exhausted dissolution-only stock.
    fixed = initial.get('retain_dissolution_axes', ())
    if fixed:
        original = material.initial_stock.sum(axis=1)
        columns = [phases.index(k) for k in fixed]
    for j,x in enumerate(shared.stock):
        wet = set(axes)
        if table.get('balance_basis'):
            wet.discard('Ti')
        inventory = {phases[k] for k in np.flatnonzero(x)}
        if fixed and j<n:
            inventory.update(phases[i] for i in columns if original[j,i]>0 and atoms[phases[i]]<=wet)
        for k in inventory:
            wet.update(atoms[k])
        allowed = (set(initial['film_phases']) if j>=n else
                   {phases[k] for k in np.flatnonzero(shared.precipitate[j,0])})
        names = tuple(k for k in phases if k in inventory or (k in allowed and atoms[k]<=wet))
        key = ('film' if j>=n else 'mobile',tuple(sorted(wet)),names)
        result.setdefault(key,[]).append(j)
    return result


def partition_name(key):
    return key[0]+'-'+fingerprint(key)[:16]


def verify(plan):
    aqueous_initialization(plan)
    if 'mineral_kinetics' in plan:
        from .gem_rates import policy
        policy(plan)
    model = plan['model']
    grid = (plan.get('physical') or {}).get('grid') or {}
    if grid.get('shape_zyx') is not None:
        shape = [int(x) for x in grid['shape_zyx']]
    else:
        shape = [grid.get(k) for k in ('nz','ny','nx')]
    shape_ok = (isinstance(model.get('shape_zyx'),list) and len(model['shape_zyx'])==3
                and all(type(n) is int and n > 0 for n in model['shape_zyx'])
                and model['shape_zyx'] == shape
                and (grid.get('shape_zyx') is None
                     or [int(x) for x in grid.get('shape_zyx')] == model['shape_zyx']))
    ranks_ok = type(model.get('ranks')) is int and model['ranks'] > 0
    if not generic_model(model):
        # Historical plans retain their exact fixed 25^3/30-rank contract.
        shape_ok = shape_ok and model.get('shape_zyx') == [25]*3
        ranks_ok = ranks_ok and model.get('ranks') == 30
    require(plan['schema']=='frreact.gem-ct/1' and model['scope']=='CT_PRODUCTION'
            and model['chemistry_engine']=='GEMS3K' and model['transport_backend']=='PETSc'
            and shape_ok and ranks_ok,'Invalid CT task')
    if generic_model(model):
        validate_generic_model(plan)
    require_ct_permissions(model)
    contract = verify_model_activity(model)
    effective = contract['effective']
    # If the source records a compiler capability, verify the current point
    # lies in that registered window rather than a global constant.
    caps = model.get('source_capabilities')
    if isinstance(caps, dict):
        from frreact_desktop.core.gem_source_registry import tp_window
        window = tp_window(caps)
        if window is not None:
            t = plan['table']['T_K']-273.15
            p = plan['table']['P_Pa']
            t0,t1,p0,p1 = window
            require(t0 <= t <= t1 and p0 <= p <= p1,
                    'CT model temperature/pressure outside registered source capability')
    for k,item in plan['inputs'].items():
        require(hashfile(Path(item['path']))==item['sha256'],'Changed CT input '+k)
    for group,pkg in plan['systems'].items():
        system,payload = verified(pkg['binding'])
        ipm = _parse_ipm(payload['ipm'],'ipm')[1]
        native = native_ipm_activity(ipm)
        require(native_ipm_gas(ipm) is None,
                'SUPCRTBL 单液相体系出现了未登记气相/流体相: '+group)
        require(native['code'] == effective['code']
                and native['background'] == effective['background']
                and pkg['binding'].get('mode') == effective['mode'],
                '原生分区活度模型/背景与模型决策不符: '+group)
        require(max(abs(float(a)-float(b)) for a,b in zip(native['PMc'][:5], effective['params'])) <= 1e-4,
                '原生分区活度参数与模型决策不符: '+group)
        check_tp(system,plan['table']['T_K']-273.15,plan['table']['P_Pa'])
        with GemNode(pkg['binding']) as node:
            require(node.identity==pkg['identity'],'Changed native system '+group)
            Audit(pkg['binding'],node.dump(),plan['table'])
    return plan


def compile_systems(plan, directory):
    from .interface_domains import Layout
    from .capacity_extension import ReactionOwners
    require_ct_permissions(plan['model'])
    g,labels,material = geometry(plan)
    initial = plan['initial']
    target = int(g['film_label'])
    site = plan['physical']['target']
    pore = material.pore()
    layout = Layout.create(pore.sum(1),pore[:,site],g['wall_area_m2'],**initial['film_settings'])
    require(np.array_equal(g['film_parent'],layout.cells),'Changed film parents')
    shared = ReactionOwners.from_material(material,layout,target).shared_body_capacity()
    model = plan['model']
    acode, aparams, abackground, amode = _activity_options(model)
    table = plan['table']
    full = model['components'][1:]
    water_key = initial_water_key(model, plan.get('waters'))
    aqueous = plan['waters'][water_key]['inventory']
    packages = plan['systems'] = {}
    masks = plan['permissions'] = {}
    for inputs in (aqueous,full):
        for key,indices in groups(material,layout,shared,initial,table,inputs).items():
            name = partition_name(key)
            if name in packages:
                continue
            masks[name] = list(key[2])
            totals = {k:plan['template_totals'][k] for k in key[1]}
            packages[name] = assemble(directory/name,table,totals,key[2],
                                      abackground,amode,
                                      code=acode,params=aparams)
    plan['volume'] = dict(original_pore_m3=g['pore_m3'].sum(),projected_pore_m3=pore.sum(),
                         retained_fraction=pore.sum()/g['pore_m3'].sum(),film_cells=len(layout.cells))
    return verify(plan)
