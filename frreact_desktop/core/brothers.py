"""Provenance of the five CT models. Only pre-equilibration inputs are consumed."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from geochemistry.v250 import gem_design as gd
from geochemistry.v250.gem_decisions import activity_contract
from geochemistry.v250.gem_system import fingerprint,require
from geochemistry.v250.ct_verification_store import load,hashfile
from .geo_request import STUDY,VAR_DIR,store,encode

SAMPLES = {}  # A host may register its own input collection.
ALIASES = {'Alunite':'Alunite(K)','Natroalunite':'Alunite(Na)',
           'Microcline':'K-Feldspar','Clinochlore,ordered':'Chlorite(Cca-2)',
           'Montmorillonite-Na':'Smectite(MX80)','Beidellite-Mg':'Smectite(MX80)',
           'Enstatite':'Enstatite(alpha)','Ferrosilite':'Ferrosilite(alpha)','Muscovite':'Illite(IMt2)'}


def _model_aliases(model):
    """Use explicit aliases; generic models never inherit legacy fixed names."""
    aliases = model.get('phase_aliases')
    if aliases is None:
        return {} if gd.generic_model(model) else ALIASES
    require(isinstance(aliases, dict)
            and all(isinstance(k, str) and k and isinstance(v, str) and v
                    for k, v in aliases.items()),
            '原生相别名映射无效')
    return dict(aliases)


def _check_native_labels(rows, phases, sample=None):
    prefix = ("" if sample is None
              else f"样品 {sample} · ")
    seen = {}
    for key in phases:
        require(key in rows, prefix + '相键不在数据源中 ' + key)
        label = rows[key].get('label')
        require(isinstance(label, str) and label,
                prefix + f"相键 {key} 缺少原生短名")
        prior = seen.get(label)
        require(prior is None,
                prefix + f"原生短名冲突 {key} 与 {prior} 共用 {label}")
        seen[label] = key
ROOT = VAR_DIR/'requests/gem-ct'
DATA = STUDY/'analysis/GEM-R1-conditions'
WATER = DATA.parent/'GEM-R1-water'
DAY = 86400
YEAR = 31557600
FLUID = dict(G='G_S010',W='W_Ron11_background',N='N_S140')


def reference(path):
    return dict(path=str(path),sha256=hashfile(path))


def build(sample, *, draft_only=False):
    """Read CT and recipe inputs. Editor drafts deliberately lack any native binding."""
    name,run,t,mpa = SAMPLES[sample]
    inputs = dict(grid=DATA/'initial'/(sample+'.npz'),initial=DATA/'initial'/(sample+'.json'),
                  rock=WATER/'native'/(sample+'-300.json'),source=WATER/'table-300.json')
    initial = load(inputs['initial'])
    key = initial['source_geometry_request']
    directory = VAR_DIR/'experiments/mineral16-di-en-fs'/key
    inputs.update(template=directory/'initial/input/a0-input.json',labels=directory/'initial/input/labels.uint8.raw',
                  geometry=directory/(key+'.json'))
    for k in FLUID:
        inputs[k] = DATA/'native'/(k+'-25-solvent-pH.json')
    inputs = {k:reference(v) for k,v in inputs.items()}
    require(inputs['grid']['sha256']==initial['grid_sha256'] and inputs['geometry']['sha256']==key
            and inputs['labels']['sha256']==initial['ct_array_sha256']
            and inputs['template']['sha256']==initial['source_template_sha256']
            and initial['sample']==sample and initial['clock_s']==0,'Source CT mismatch')
    rock = load(Path(inputs['rock']['path']))
    require(rock['mapped_mol']==initial['precursor_mol'],'Changed P projection')
    spec = load(directory/(key+'.json'))['model']
    require(spec['ct_source']['roi_id']==initial['roi'],'ROI mismatch')
    source = Path(inputs['source']['path'])
    table = load(source) if draft_only else gd.point(source,t,mpa*1e6)
    phases = [r['key'] for r in table['species'] if r['state']=='Solid' and r['key'] not in ('Halite','Anhydrite')]
    # The hydrous micas and clay endmembers compete at the same rock sites.
    phases += ['Anhydrite','Halite']
    amounts = {k:rock['mapped_mol'].get(k,0.) for k in phases}
    rows = {r['key']:r for r in table['species']}
    dest = ROOT/'systems'/fingerprint([inputs,table,phases])
    waters = {k:load(Path(inputs[k]['path'])) for k in FLUID}
    if not draft_only:
        waters = {k:gd.solution(dest/('feed-'+k),table,w,'NaCl') for k,w in waters.items()}
    totals = dict(waters['G']['inventory'])
    for k,x in amounts.items():
        if x:
            for el,n in rows[k]['atoms'].items():
                if el!='O' or table.get('balance_basis'):
                    totals[el] = totals.get(el,0.)+x*n
    binding = None if draft_only else gd.assemble(dest/'model',table,totals,phases)['binding']
    param = load(directory/'initial/input/a0-input.json')['parameters']
    config = param['config']
    rules = config['class_model']['precipitation']
    new_rules = {k:rules[ALIASES.get(k,k)] for k in phases}
    physical = dict(target=param['target'],grid={k:param['grid'][k] for k in
        ('native_coordinates','factor','shape_zyx','hydraulic')},config=dict(
        classes={k:dict(role=v['role'],phi=v['phi'],K_m2=v['K_m2'],
            material={f:v['material'][f] for f in ('initial_state','permeability_exponent')})
            for k,v in config['classes'].items()},
        hydraulics=dict(config['hydraulics']) if draft_only else
            dict(config['hydraulics'],**gd.hydraulic_reference(table,waters['W'])),
        feedback=config['feedback'],class_model=dict(precipitation=new_rules)))
    boundary = deepcopy(initial['boundary'])
    area = 300**2*np.prod(initial['spacing_m'][1:])
    q = 1.1811143061365145e-8
    require(np.isclose(boundary['inlet_flow_m3_s'],q*area,rtol=1e-12,atol=0),'CT area mismatch')
    boundary.update(inlet_flow_m3_s=q*area,darcy_m_s=q)
    site = str(physical['target']+1)
    meta = {k:initial[k] for k in ('sample','roi','film_settings','ports_sha256','label_to_slot',
        'held_isolated_mol','omitted_accessible_mol','dry_kg','spacing_m','roles')}
    meta.update(boundary=boundary,film_phases=[k for k in phases if site in new_rules[k]])
    model = dict(chemistry_engine='GEMS3K',transport_backend='PETSc',scope='CT_PRODUCTION',
        sample=sample,specimen=name,source_run=run,grid=initial['grid_sha256'],shape_zyx=[25]*3,
        ranks=30,phases=phases,dissolution_only=[],components=['water_tracer']+sorted(totals),
        background='NaCl',mode='SIA',roi=meta['roi'],area_m2=area,system=binding and binding['sha256'])
    plan = dict(schema='frreact.gem-ct/1',model=model,inputs=inputs,initial=meta,table=table,
        physical=physical,initial_mol=amounts,reference_solid_m3=rock['old_active_m3'],steps=16,
        waters=waters,template_totals=totals,flow=dict(transport='superlu-dist-local',resources=dict(component_groups=5)))
    if not draft_only:
        gd.compile_systems(plan,dest)
    entries = {k:dict(phase=rows[k]['label'],species=rows[k]['label'],role='equilibrium',
                      basis='SUPCRTBL '+table['sha256']) for k in phases}
    spec.update(name=name+' · GEMS3K',chemistry_engine='GEMS3K',transport_backend='PETSc',database_id='',
                temperature_C=t,pressure_Pa=mpa*1e6 if draft_only else table['P_Pa'],gem_system=binding,
                gem_phase_map=dict(system_sha256=model['system'],entries=entries),
                boundary=boundary,gem_ct=plan,solutions={},class_inventory_mol={},
                minerals=[dict(name=k,permission='equilibrium',role='平衡相',finite=True,
                    database_phase=rows[k]['label'],molar_volume_m3_mol=rows[k]['V_m3_mol'],
                    inventory_mol=amounts[k]) for k in phases])
    with np.load(inputs['grid']['path']) as g:
        share = g['rock_fraction'].sum(0)
    for j,mat in enumerate(spec['materials']):
        mat['phase_rules'] = {k:mat['phase_rules'][ALIASES.get(k,k)] for k in phases}
        spec['class_inventory_mol'][str(mat['label'])] = {k:x*share[j] for k,x in amounts.items()}
        volumes = {k:x*rows[k]['V_m3_mol'] for k,x in amounts.items() if x}
        mat['solid_mineral_fractions'] = {k:x/sum(volumes.values()) for k,x in volumes.items()} if share[j] else {}
    for k,w in waters.items():
        spec['solutions'][k] = dict(name=k,unit='mol/kgw',source=FLUID[k],composition=w['inventory'])
    spec['fluid'] = deepcopy(spec['solutions']['W'])
    spec['stages'] = [dict(fluid=k,temperature_C=t,duration_s=y*YEAR) for k,y in zip('GWN',[100,500,100])]
    return spec


def suggested_projection(cat,ct):
    """Suggest a wizard on a blank CT. Full byte checks remain mandatory on use."""
    field=cat.get_field_set(ct.get('field_set_id',''))
    if not field or field['format']!='raw' or ct.get('structure_status')!='verified':
        return None
    meta=json.loads(field['meta_json'])
    labels=(meta.get('arrays') or {}).get('rock_phase_labels') or {}
    for sample in SAMPLES:
        path=DATA/'initial'/(sample+'.json')
        if path.is_file():
            initial=load(path)
            if (ct.get('roi_id')==initial['roi']==meta.get('roi_id')
                    and labels.get('sha256')==initial['ct_array_sha256']):
                return sample


def same_projection(ct,base):
    """Only the catalog identity can change when the same volume is reimported."""
    require(ct.get('sample_id') and ct.get('field_set_id') and
            ct==dict(base,sample_id=ct['sample_id'],field_set_id=ct['field_set_id']),
            'CT 结构包、坐标、尺寸或标签与已核验投影不符，请返回样品检查原始 ROI')


def check_import(cat,spec,project_id):
    from .ct_archive import current_receipt
    from .authoring import checked_labels
    ct=spec['ct_source']
    field=cat.get_field_set(ct['field_set_id'])
    require(field and field['format']=='raw','找不到已选 CT 结构包，请返回样品重新绑定')
    run=cat.get_run(field['run_id'])
    require(run and run['sample_id']==ct['sample_id'] and run['project_id']==project_id,
            'CT 导入记录属于其他样品或项目，请返回样品核对')
    meta=json.loads(field['meta_json'])
    receipt=current_receipt(meta.get('structure_import') or {})
    raw=meta.get('arrays',{}).get('rock_phase_labels') or {}
    require(receipt.get('status')=='verified' and receipt.get('archive_sha256')==ct['archive_sha256']
            and receipt.get('coordinate_frame')==ct['coordinate_frame']
            and raw.get('sha256')==spec['gem_ct']['inputs']['labels']['sha256']
            and raw.get('dtype')=='uint8' and raw.get('counts')==ct['class_voxel_counts'],
            'CT 导入收据、坐标或原始标签与样品不符，请重新核对结构包')
    require(Path(meta.get('container','')).is_file(),'已选 CT 结构包文件缺失，请返回样品恢复原文件')
    checked_labels(spec,meta)


def from_ct(spec,cat,project_id,*,draft_only=False,source=None):
    """Reuse physical inputs while retaining the selected CT import.

    Historical five-sample CTs keep their registered legacy projection unless
    an explicit generic source is selected; any other verified CT compiles
    through the generic content-addressed builder.
    """
    ct = spec.get('ct_source') or {}
    if source is None:
        for sample in SAMPLES:
            initial = load(DATA/'initial'/(sample+'.json'))
            if initial['roi']==ct.get('roi_id'):
                fresh = build(sample,draft_only=draft_only)
                same_projection(ct,fresh['ct_source'])
                fresh['ct_source']=deepcopy(ct)
                check_import(cat,fresh,project_id)
                return fresh
    from . import gem_ct_generic
    return gem_ct_generic.from_ct(spec, cat, project_id, draft_only=draft_only,
                                  source=source)


def sites(spec,plan):
    model = plan['model']
    labels = plan['initial']['label_to_slot']
    sample = model.get('sample') or spec.get('sample') or '未知样品'
    # Preserve empty padding slots of the 49R operator, which have no CT label.
    rules = plan['physical']['config']['class_model']['precipitation']
    result = {k:{slot:rule for slot,rule in rules[k].items() if slot not in labels.values()}
              for k in model['phases']}
    for mat in spec['materials']:
        label = str(mat['label'])
        require(label in labels,
                f"样品 {sample} · 区 {label}（{mat.get('material_kind')}/"
                f"{mat.get('hydraulic_domain')}） · label_to_slot 缺少材料槽位")
        slot = str(labels[label])
        for k in result:
            rule = mat['phase_rules'][k]['site']
            if rule is not None:
                require(rule['priority']>=0 and rule['weight']>0,
                        f"样品 {sample} · 区 {label}（{mat.get('material_kind')}/"
                        f"{mat.get('hydraulic_domain')}） · 相键 {k} · "
                        f"phase_rules.{k}.site 无效分配权重或优先级")
                result[k][slot] = rule
    return result


def validate_binding(spec):
    from geochemistry.v250 import gem_numerics
    plan = spec['gem_ct']
    gem_numerics.bounded(plan['model'])
    model = plan['model']
    base = load(Path(plan['inputs']['geometry']['path']))['model']
    rows = {r['key']:r for r in plan['table']['species']}
    same_projection(spec['ct_source'],base['ct_source'])
    if 'class_stock_mol' in model:
        require(spec['class_inventory_mol']==model['class_stock_mol']==base['class_inventory_mol'],
                '分区库存变化需要重建 CT 投影')
        for m in spec['materials']:
            k = str(m['label'])
            slot = str(plan['initial']['label_to_slot'][k])
            cfg = plan['physical']['config']['classes'][slot]
            require(m['permeability_m2']==cfg['K_m2'] and m['porosity']==cfg['phi']
                    and m['permeability_exponent']==cfg['material']['permeability_exponent'],
                    '分区物性和 CT 参数不一致 '+k)
        gd.geometry(plan)
    generic = gd.generic_model(model)
    if generic:
        gd.validate_generic_model(plan)
        plan_waters = plan.get('waters') or {}
        initial_water = gd.initial_water_key(model, plan_waters)
        first_feed = gd.first_feed_key(model, plan_waters)
        require(isinstance(spec.get('stages'), list) and spec['stages']
                and isinstance(spec['stages'][0], dict)
                and spec['stages'][0].get('fluid') == first_feed,
                '阶段进液与原生体系首阶段不一致，请重新生成')
        require(isinstance(spec.get('solutions'), dict)
                and set(spec['solutions']) == set(plan_waters)
                and all(spec['solutions'][k].get('composition')
                        == plan_waters[k].get('inventory')
                        for k in spec['solutions']),
                '供液配方与原生水相包不一致，请重新生成')
        require(base.get('fluid', {}).get('name') == initial_water
                and [s.get('fluid') for s in base.get('stages') or []]
                == [s.get('fluid') for s in spec.get('stages') or []]
                and base.get('solutions') == spec.get('solutions'),
                '模型流体或阶段与已生成几何快照不一致，请重新生成')
    else:
        initial_water = model.get('initial_water') or model.get('initial_bath') or 'W'
    require(spec['grid']==base['grid']
            and spec['hydraulic_feedback']=='dynamic' and spec['kinetics']==base['kinetics']
            and spec['gem_system']['mode']==model['mode']
            and spec['fluid']['name']==initial_water
            and initial_water in spec['solutions']
            and spec['fluid']['composition']==spec['solutions'][initial_water]['composition']
            and all(w['unit']=='mol/kgw' for w in [spec['fluid'],*spec['solutions'].values()]),
            '请核对 CT、网格、动态反馈、平衡模式及初始水')
    projected = sites(spec, plan)
    compiled = plan['physical']['config']['class_model']['precipitation']
    if projected != compiled:
        sample = model.get('sample') or spec.get('sample') or '未知样品'
        labels = (plan.get('initial') or {}).get('label_to_slot') or {}
        by_slot = {str(labels.get(str(m.get('label')), '')): m
                   for m in spec.get('materials') or []}
        diffs = []
        for phase in sorted(set(projected) | set(compiled)):
            left, right = projected.get(phase) or {}, compiled.get(phase) or {}
            for slot in sorted(set(left) | set(right)):
                if left.get(slot) != right.get(slot):
                    mat = by_slot.get(str(slot)) or {}
                    label = mat.get('label', '?')
                    domain = (f"{mat.get('material_kind')}/{mat.get('hydraulic_domain')}"
                              if mat else '未映射')
                    diffs.append(
                        f"相键 {phase} · 区 {label}（{domain}，槽位 {slot}） · "
                        f"phase_rules.{phase}.site 投影 {left.get(slot)} != 编译 {right.get(slot)}")
        require(False,
                f"样品 {sample} · 分区权限有变化，请重新生成："
                + '；'.join(diffs[:8]))
    permissions = gd.model_permissions(model)
    _check_native_labels(rows, model['phases'], model.get('sample'))
    require([m['name'] for m in spec['minerals']] == list(model['phases'])
            and set(spec['gem_phase_map']['entries']) == set(model['phases']),
            '矿相清单、相表映射与体系阶段不一致，请重新生成')
    old = {str(m['label']):m for m in base['materials']}
    aliases = _model_aliases(model)
    rule_sources = model.get('phase_rule_sources') or {}
    require(isinstance(rule_sources, dict)
            and all(isinstance(a, str) and a and isinstance(b, str) and b and a != b
                    for a, b in rule_sources.items()),
            '候选相规则来源映射无效')
    for m in spec['materials']:
        label = str(m['label'])
        require(label in old, f'材料分区 {label} 不在投影快照中')
        source = old[label]
        require(all(m.get(k)==source.get(k) for k in ('initial_state','porosity','throat_fraction',
            'permeability_m2','flow_enabled','permeability_exponent','hydraulic_domain','material_kind')),
            '分区物性变化需要重建 CT 投影')
        for k in model['phases']:
            rule = m['phase_rules'][k]
            src = rule_sources.get(k, k)
            mapped = aliases.get(src, src)
            ref = source['phase_rules'].get(mapped)
            if ref is None:
                ref = source['phase_rules'].get(src)
            if ref is None:
                ref = source['phase_rules'].get(k)
            require(ref is not None,
                    f"区 {label} · {k} · phase_rules 投影快照缺少对应相规则")
            require(all(rule[a]==ref[a] for a in ('volume','dissolve')),
                    f"区 {label} · {k} · phase_rules 分区可达性或孔容变化需要重建 CT 投影")
    for m in spec['minerals']:
        k = m['name']
        entry = spec['gem_phase_map']['entries'][k]
        label = rows[k]['label']
        expected = permissions[k]
        mismatched = []
        if not m['finite']:
            mismatched.append('finite')
        if not m['permission']==entry['role']==expected:
            mismatched.append(f'permission {m["permission"]}!={entry["role"]}!={expected}')
        if not entry['species']==entry['phase']==m.get('database_phase',k)==label:
            mismatched.append(
                f'database_phase {m.get("database_phase", k)}/species {entry["species"]}'
                f'/phase {entry["phase"]} != 表标签 {label}')
        if m['molar_volume_m3_mol']!=rows[k]['V_m3_mol']:
            mismatched.append('molar_volume_m3_mol')
        require(not mismatched,
            f"样品 {model.get('sample') or '未知样品'} · 矿相 {k} · 属性映射 "
            + '；'.join(mismatched)
            + ' 端元或权限有变化，请重新生成 '+k+'（核对矿物相权限/有限标志/摩尔体积/数据库相映射）')
        if expected == 'precipitate_only':
            require(m.get('inventory_mol') in (None, 0),
                    f"样品 {model.get('sample')} · 矿相 {k} · inventory_mol "
                    '仅沉淀候选相须从零库存开始，不得使用种晶')
    require(spec['gem_phase_map']['system_sha256']==model['system'],'端元与体系不一致')


def _film_phases(plan):
    model = plan.get('model') or {}
    declared = model.get('film_phases')
    phases = list(model.get('phases') or [])
    if declared is None:
        require(not gd.generic_model(model), 'Invalid film phases for CT model')
        return ['Anhydrite', 'Halite']
    require(isinstance(declared, (list, tuple))
            and all(isinstance(k, str) and k for k in declared)
            and len(set(declared)) == len(declared)
            and set(declared) <= set(phases)
            and len(declared) < len(phases)
            and phases[-len(declared):] == list(declared),
            'Invalid film phases for CT model')
    return list(declared)


def phase_catalogue(plan):
    """The candidate list survives filtering of the loaded DCH."""
    candidates = [r['key'] for r in plan['table']['species'] if r['state']=='Solid']
    film = _film_phases(plan)
    return [k for k in candidates if k not in film]+film


def projection_rules(plan):
    """Read the CT rules by raw label and preserve the operator's unused slots."""
    files = plan['inputs']
    for key in ('geometry','template'):
        require(hashfile(Path(files[key]['path']))==files[key]['sha256'],'CT 投影来源已变化 '+key)
    mats = load(Path(files['geometry']['path']))['model']['materials']
    config = load(Path(files['template']['path']))['parameters']['config']
    return ({str(m['label']):m['phase_rules'] for m in mats},
            config['class_model']['precipitation'])


def restore_candidates(spec, selected):
    plan = spec['gem_ct']
    available = phase_catalogue(plan)
    missing = sorted(set(selected) - set(available))
    duplicates = sorted({k for k in selected if list(selected).count(k) > 1})
    sample = spec.get('sample') or '未知样品'
    require(len(set(selected)) == len(selected) and not missing,
            f'样品 {sample} · 矿相选择 · 端元重复或缺少数据库记录'
            + (' 缺 ' + '、'.join(missing) if missing else '')
            + (' 重复 ' + '、'.join(duplicates) if duplicates else ''))
    active = plan['model']['phases']
    minerals = {m['name']:m for m in spec['minerals']}
    require(list(minerals)==active and len(minerals)==len(spec['minerals']),
            f'样品 {sample} · 矿相清单 · 请用体系中的相清单选择端元')
    phases = [k for k in available if k in selected]
    rows = {r['key']:r for r in plan['table']['species']}
    film = _film_phases(plan)
    film_ok = (not film or phases[-len(film):]==film) and len(phases)>len(film)
    require(film_ok,
            (f'样品 {sample} · 孔喉相 · 保留共同孔喉的硬石膏、石盐和原岩相' if film==['Anhydrite','Halite']
             else f'样品 {sample} · 孔喉相 · 保留孔喉沉淀相和至少一个原岩相'))
    removed = [k for k,m in minerals.items() if k not in phases and m['inventory_mol']]
    require(not removed,
            f'样品 {sample} · 矿相 {removed[0]} · inventory_mol '
            '不可移除有库存的端元 '+', '.join(removed) if removed else '')
    _check_native_labels(rows, phases, sample)
    if set(phases)-set(active):
        rules = plan['physical']['config']['class_model']['precipitation']
        sources = plan['model'].get('phase_rule_sources') or {}
        require(isinstance(sources, dict)
                and all(isinstance(a, str) and a and isinstance(b, str) and b and a != b
                        for a, b in sources.items()),
                f'样品 {sample} · model.phase_rule_sources · 候选相规则来源映射无效')
        if gd.generic_model(plan['model']):
            from . import gem_ct_generic as generic
            flexible = set(plan['model'].get('flexible_phases') or ())
            film_set = set(film)
            target = next((row for row in spec['materials']
                           if row.get('restricted_precipitation_phases')), None)
            slots = {str(k): v for k, v in
                     (plan.get('initial') or {}).get('label_to_slot', {}).items()}
            for k in phases:
                if k in minerals:
                    continue
                if k in sources:
                    src = sources[k]
                    require(src in phases and src in minerals
                            and src != k,
                            f"样品 {sample} · 相键 {k} · phase_rule_sources 缺少可用来源 {src}")
                    rules[k] = deepcopy(rules.get(src, {}))
                    for m in spec['materials']:
                        require(src in m.get('phase_rules', {}),
                                f"样品 {sample} · 区 {m.get('label')} · {k} · phase_rules "
                                f"缺少来源相 {src}")
                        m['phase_rules'][k] = deepcopy(m['phase_rules'][src])
                else:
                    alias_key = plan['model'].get('phase_aliases', {}).get(k, k)
                    require(alias_key not in [plan['model'].get('phase_aliases', {}).get(x, x)
                                              for x in phases if x != k],
                            f"样品 {sample} · 原生短名冲突 相键 {k} 与现有相共用别名 {alias_key}，"
                            '须显式指定 phase_rule_sources')
                    rules[k] = {}
                    for m in spec['materials']:
                        site_rule = generic._default_rule(
                            m.get('material_kind'),
                            m.get('hydraulic_domain') == '可达',
                            k, flexible, film_set, m is target, k)
                        m.setdefault('phase_rules', {})[k] = site_rule
                        site = site_rule['site']
                        if site is not None:
                            require(str(m['label']) in slots,
                                    f"样品 {sample} · 区 {m['label']} · {k} · label_to_slot 缺少材料槽位")
                            rules[k][str(slots[str(m['label'])])] = deepcopy(site)
                minerals[k] = dict(name=k,permission='equilibrium',role='平衡相',
                                   finite=True,inventory_mol=0.)
            for i, a in enumerate(phases):
                for b in phases[i + 1:]:
                    require(rules[a] is not rules[b],
                            f'样品 {sample} · 候选相规则共用同一对象 ' + a + '/' + b)
        else:
            default,precipitation = projection_rules(plan)
            aliases = _model_aliases(plan['model'])
            alias_groups = {}
            for k in phases:
                alias_groups.setdefault(aliases.get(k, k), []).append(k)
            for k in phases:
                if k in minerals:
                    continue
                if k in sources:
                    src = sources[k]
                    require(src in phases and src in minerals,
                            f'样品 {sample} · 投影缺少候选相规则来源 ' + k + ' ← ' + str(src))
                    key = aliases.get(src, src)
                    if key not in precipitation:
                        key = src
                else:
                    group = alias_groups.get(aliases.get(k, k), [])
                    require(len(group) == 1 and k not in rules,
                            f'样品 {sample} · 旧原生别名共用或规则冲突，须显式指定相规则来源 '
                            + k + '（' + str(aliases.get(k, k)) + '）')
                    key = aliases.get(k, k)
                    if key not in precipitation:
                        key = k
                require(key in precipitation and all(str(m['label']) in default
                        and key in default[str(m['label'])] for m in spec['materials']),
                        f'样品 {sample} · 投影缺少候选相规则 ' + k)
                minerals[k] = dict(name=k,permission='equilibrium',role='平衡相',finite=True,inventory_mol=0.)
                rules[k] = deepcopy(precipitation[key])
                for m in spec['materials']:
                    m['phase_rules'][k] = deepcopy(default[str(m['label'])][key])
            for i, a in enumerate(phases):
                for b in phases[i + 1:]:
                    require(rules[a] is not rules[b],
                            f'样品 {sample} · 候选相规则共用同一对象 ' + a + '/' + b)
    spec['minerals'] = [minerals[k] for k in phases]
    return phases


def ensure_stage_point(plan, key, t, p, systems_dir):
    """Compile an absent point once and validate both compiled and reused packages."""
    from geochemistry.v250 import gem_conditions
    points = plan.setdefault('points', {})
    if key not in points:
        points[key] = gem_conditions.compile_point(plan, t, p, systems_dir / key)
    gem_conditions.verify_point(plan, key, t, p)


def _stage_points(spec):
    from geochemistry.v250 import gem_conditions
    plan = spec['gem_ct']
    plan.pop('points', None)
    for i, stage in enumerate(spec['stages'], 1):
        t = stage.get('temperature_C', spec['temperature_C'])
        p = stage.get('pressure_Pa', spec['pressure_Pa'])
        if (t, p) == (spec['temperature_C'], spec['pressure_Pa']):
            continue
        try:
            require(isinstance(t, (int, float)) and isinstance(p, (int, float)), '温压不完整')
            key = gem_conditions.point_key(plan, float(t), float(p))
            if key not in plan.get('points', {}):
                ensure_stage_point(plan, key, float(t), float(p), ROOT/'systems')
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise ValueError(f"{plan['model']['sample']} · 阶段 {i} · {stage.get('fluid')} 温压体系生成失败 {exc}") from exc


def regenerate(draft,axes,selected,background,mode,*,numerics=None):
    model = ((draft.get('gem_ct') or {}).get('model') or {})
    if gd.generic_model(model):
        from . import gem_ct_generic
        return gem_ct_generic.regenerate(draft, axes, selected, background, mode,
                                         numerics=numerics)
    spec = deepcopy(draft)
    plan = spec['gem_ct']
    model = plan['model']
    activity_contract(background, mode)
    require(not spec['gas']['enabled'],'单液相 CT 不允许独立气相。含气体系可用原生清单核对。')
    from .gem_preflight import bind_edited_rock, verified_supcrtbl_source
    source = verified_supcrtbl_source(plan)
    table = plan['table'] = gd.point(source,spec['temperature_C'],spec['pressure_Pa'])
    phases = restore_candidates(spec,selected)
    rows = {r['key']:r for r in table['species']}
    amounts = plan['initial_mol'] = {m['name']:m['inventory_mol'] for m in spec['minerals']}
    film = _film_phases(plan)
    require(all(not amounts.get(k,0.) for k in film),'孔喉相从零库存开始')
    model.update(phases=phases,background=background,mode=mode,dissolution_only=[])
    sources = model.get('phase_rule_sources')
    if isinstance(sources, dict) and sources:
        kept = {k: v for k, v in sources.items() if k in phases}
        require(all(v in phases for v in kept.values()),
                '候选相规则来源须保留在相表中')
        if kept:
            model['phase_rule_sources'] = kept
        else:
            model.pop('phase_rule_sources', None)
    from geochemistry.v250 import gem_numerics
    if numerics is not None:
        if gem_numerics.bounded(dict(numerics=numerics)):
            model['numerics']=numerics
        else:
            model.pop('numerics',None)
    totals = dict(spec['solutions']['G']['composition'])
    entries = {}
    for m in spec['minerals']:
        k = m['name']
        row = rows[k]
        if m['permission']=='dissolve_only':
            require(k not in film, '孔喉相必须参与平衡')
            model['dissolution_only'].append(k)
        require(m['permission'] in ('equilibrium','dissolve_only') and amounts[k]>=0,'请设置有限库存和平衡或仅溶解权限')
        m.update(database_phase=row['label'],molar_volume_m3_mol=row['V_m3_mol'])
        entries[k] = dict(phase=row['label'],species=row['label'],basis='SUPCRTBL '+table['sha256'],role=m['permission'])
        if amounts[k]:
            for el,n in row['atoms'].items():
                if el!='O' or table.get('balance_basis'):
                    totals[el] = totals.get(el,0.)+amounts[k]*n
    require(set(axes)==set(totals) and all(set(w['composition'])<=set(axes) for w in spec['solutions'].values()),
            '独立组分须覆盖原岩和三段供液。同步调整库存、流体及端元后再生成。')
    model['components'] = ['water_tracer']+sorted(totals)
    plan['template_totals'] = totals
    dest = ROOT/'systems'/fingerprint([spec,axes,selected,background,mode])
    for k,w in plan['waters'].items():
        assay = dict(w,inventory=spec['solutions'][k]['composition'])
        if assay['inventory']!=w['inventory']:
            assay.update(source='model editor',lab=None)
        plan['waters'][k] = gd.solution(dest/('feed-'+k),table,assay,background)
    system = gd.assemble(dest/'model',table,totals,phases,background,mode)
    spec['gem_system'] = system['binding']
    model['system'] = system['binding']['sha256']
    spec['gem_phase_map'] = dict(system_sha256=model['system'],entries=entries)
    config = plan['physical']['config']
    config['hydraulics'].update(gd.hydraulic_reference(table,plan['waters']['W']))
    rules = config['class_model']['precipitation'] = sites(spec,plan)
    plan['initial']['film_phases'] = [k for k in phases if str(plan['physical']['target']+1) in rules[k]
                                     and k not in model['dissolution_only']]
    boundary = spec['boundary']
    require(boundary['mode']=='discharge' and boundary['inlet']=='x-' and boundary['outlet']=='x+',
            'CT 工单要求沿 +x 定流量')
    if 'darcy_m_s' in boundary:
        boundary['inlet_flow_m3_s'] = boundary['darcy_m_s']*model['area_m2']
    require(boundary['inlet_flow_m3_s']>0,'须给出正流量')
    plan['initial']['boundary'] = deepcopy(boundary)
    with np.load(plan['inputs']['grid']['path']) as g:
        share = g['rock_fraction'].sum(0)
    volumes = {k:x*rows[k]['V_m3_mol'] for k,x in amounts.items() if x}
    require(volumes,'原岩库存为空')
    for j,mat in enumerate(spec['materials']):
        mat['phase_rules'] = {k:mat['phase_rules'][k] for k in phases}
        label = str(mat['label'])
        if 'class_stock_mol' in model:
            require(spec['class_inventory_mol'][label]==model['class_stock_mol'][label],
                    '分区库存变化需要重建 CT 投影')
            local = {k:x*rows[k]['V_m3_mol'] for k,x in model['class_stock_mol'][label].items() if x}
        else:
            local = volumes if share[j] else {}
            spec['class_inventory_mol'][label] = {k:x*share[j] for k,x in amounts.items()}
        mat['solid_mineral_fractions'] = {k:x/sum(local.values()) for k,x in local.items()}
    # Keep the experiment schedule independent of the initial equilibrium point.
    validate_binding(spec)
    bind_edited_rock(plan, dest)
    gd.compile_systems(plan,dest)
    _stage_points(spec)
    # Record the resolved decision state after native compilation so the panel,
    # save/check and queue see the same effective package and selections.
    from . import modeling_decisions as md
    previous = draft.get('modeling_decisions') if isinstance(draft.get('modeling_decisions'), dict) else {}
    spec.pop('modeling_decisions', None)
    resolved = md.default_decisions(spec)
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
    spec['modeling_decisions'] = resolved
    checked = md.check_modeling_issues(spec)
    require(checked.get('ok') and checked.get('dispatchable'),
            '重新生成后的建模决策未通过校验: ' + '；'.join(
                x.get('message', '') for x in (checked.get('errors') or [])[:4]))
    return spec


def finite_redox_draft(spec, directory):
    """Migrate a five-sample CT draft without changing its frozen parent or geometry."""
    from math import fsum, isclose
    from geochemistry.v250 import gem_redox as rx
    from . import gem_library, gem_preflight, gem_source_registry
    draft = deepcopy(spec)
    plan = draft['gem_ct']
    model = plan['model']
    require(not gd.generic_model(model) and not rx.finite(plan['table'])
            and model['chemistry_engine']=='GEMS3K', '需要原五样 SUPCRTBL 草稿')
    parent = gem_preflight.verified_supcrtbl_source(plan)
    initial = plan['initial']
    rock = gem_preflight._read(plan['inputs']['rock'])
    gem_preflight._ledger(plan,rock)
    directory = Path(directory).absolute()
    source = directory/'finite-redox.json'
    if not source.exists():
        gem_library.finite_redox_template(parent, source)
    resolved = gem_source_registry.resolve_ct_source(str(source))
    require(resolved['table'].get('parent_template_sha256') == hashfile(parent),
            '有限氧化还原模板的来源已变化')
    table = gd.point(source,draft['temperature_C'],draft['pressure_Pa'])
    require(rx.finite(table), '未生成独立氧轴')
    reference = plan['table']['valence']
    for water in [*draft['solutions'].values(), draft['fluid']]:
        if 'O' not in water['composition']:
            water['composition'] = rx.convert_assay(water['composition'], reference)
    for key, water in plan['waters'].items():
        water['inventory'] = rx.convert_assay(water['inventory'],reference)
    plan['inputs']['source'] = dict(path=str(source),sha256=hashfile(source))
    plan['table'] = table
    omitted = dict(rock['omitted_mol'])
    additions = [k for k in rx.MINERALS if k not in ('Ilmenite','Rutile')
                 or omitted.get('Ilmenite',0)>0]
    selected = list(dict.fromkeys([*model['phases'], *additions, *rx.DATA]))
    phases = restore_candidates(draft,selected)
    rows = {r['key']:r for r in table['species']}
    mapped = plan['initial_mol']
    moved = {}
    for item in draft['minerals']:
        k = item['name']
        if k in additions and omitted.get(k,0):
            moved[k] = omitted.pop(k)
            item['inventory_mol'] += moved[k]
        mapped[k] = item['inventory_mol']
    model['phases'] = phases
    atoms = dict(rock['mapped_atoms_mol'])
    rest = dict(rock['omitted_atoms_mol'])
    for k, amount in moved.items():
        for el, n in rows[k]['atoms'].items():
            atoms[el] = atoms.get(el,0.) + amount*n
            rest[el] = rest.get(el,0.) - amount*n
            require(rest[el]>=-1e-18,'遗漏库存不足 '+el)
            if abs(rest[el])<1e-18:
                rest[el] = 0.
    for el in atoms.keys() | rest.keys():
        value = fsum(v*rows[k]['atoms'].get(el,0.) for k,v in mapped.items())
        require(isclose(value,atoms.get(el,0.),abs_tol=1e-17,rel_tol=1e-12)
                and isclose(value+rest.get(el,0.), rock['pools']['accessible']['atoms_mol'].get(el,0.),
                            abs_tol=1e-17,rel_tol=1e-12), '可达原岩转池未守恒 '+el)
    vm = fsum(v*rows[k]['V_m3_mol'] for k,v in mapped.items())
    transfer = dict(kind='activate_accessible_redox', parent=plan['inputs']['rock'],
                    moved_mol=moved, previous=rock.get('stock_transfer'),
                    delta_dry_kg=0., delta_active_m3=vm-rock['new_active_m3'])
    rock.update(mapped_mol=mapped, mapped_atoms_mol=atoms, omitted_mol=omitted,
                omitted_atoms_mol=rest, stock_transfer=transfer, new_active_m3=vm,
                delta_active_pct=100*(vm/rock['old_active_m3']-1),
                contact_mol_per_kgw={k:v/rock['solvent_kg'] for k,v in mapped.items()})
    initial.update(omitted_accessible_mol=omitted,stock_transfer=transfer)
    path = directory/('rock-'+fingerprint(rock)+'.json')
    if not path.exists():
        store(path,encode(rock))
    require(load(path)==rock,'转池凭据不一致')
    plan['inputs']['rock'] = dict(path=str(path),sha256=hashfile(path))
    axes = set(draft['solutions']['G']['composition'])
    for k,v in mapped.items():
        if v:
            axes.update(rows[k]['atoms'])
    model['components'] = ['water_tracer']+sorted(axes)
    return draft
