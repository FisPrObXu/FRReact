"""Immutable template revisions, separate from project settings and run files."""
from contextlib import contextmanager
from copy import deepcopy
import json
import re
from uuid import uuid4

from geochemistry.rc3.fluids import database
from geochemistry.rc3.phases import catalog
from project_results.label_layers import valid_label_key
from project_results.store import _path_lock, _write_json, utc_now
from . import coupling_options, history, petsc_controls, project_pipeline as pipeline, template_parameters as params

SCHEMA = 'frlbm.v25.template/1'
IDENTIFIER = re.compile(r'^tpl_[0-9a-f]{32}$')
DIGEST = re.compile(r'^[a-f0-9]{64}$')
SAFE_REF = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$')
USES = ('diagnostic', 'experimental', 'production')
PRIVATE_FIELD = re.compile(r'(?:password|passphrase|secret|token|credential|api[_-]?key|authorization)',re.I)


def private_fields(value):
    if isinstance(value,dict):
        for key, child in value.items():
            if PRIVATE_FIELD.search(key):
                raise ValueError('模板不允许包含凭据字段')
            private_fields(child)
    elif isinstance(value,list):
        for child in value:
            private_fields(child)


def diff(before, after, prefix=''):
    """Compare physical values without exposing unrelated data."""
    if before==after:
        return []
    if isinstance(before,dict) and isinstance(after,dict):
        return [row for key in sorted(before.keys()|after.keys()) for row in
                diff(before.get(key),after.get(key),prefix+'.'+key if prefix else key)]
    return [dict(path=prefix,before=before,after=after)]


def binding(reg, cfg, run=None, *, include_class_roles=False, include_inventory_sources=False):
    result=dict(project=reg.project_id,classification=cfg['classification_version'],layer=cfg['layer'])
    if run:
        result['run']=run
    if include_class_roles:
        result['class_roles']={key:row['role'] for key,row in cfg['classes'].items()}
    if include_inventory_sources:
        result['class_inventory_sources']=pipeline.class_inventory_sources(cfg)
    return result


def _clean_binding(source):
    digests=('classification','configuration_sha256','execution_snapshot_sha256')
    if not isinstance(source,dict) or set(source)-{'project','run','layer','class_roles','class_inventory_sources',*digests}:
        raise ValueError('不支持的模板来源')
    for key in ('project','run'):
        if key in source and not SAFE_REF.fullmatch(source[key]):
            raise ValueError('模板来源只能保存项目和运行标识')
    for key in digests:
        if key in source and (not isinstance(source[key],str) or not DIGEST.fullmatch(source[key])):
            raise ValueError('无效的模板来源文件摘要')
    if 'layer' in source and source['layer'] not in ('phase','hydraulic'):
        raise ValueError('未知的分类层')
    if 'class_roles' in source:
        params.validate_module('structure',source['class_roles'])
    if 'class_inventory_sources' in source:
        values=source['class_inventory_sources']
        if not isinstance(values,dict) or not values or any(not valid_label_key(key) for key in values):
            raise ValueError('模板库存依据须按原生类别登记')
        if any(not isinstance(text,str) or not text.strip() for text in values.values()):
            raise ValueError('模板类别库存来源须为非空文本')
    return deepcopy(source)


def inventory_binding(row):
    sources=row['source'].get('class_inventory_sources')
    if sources is not None:
        return sources
    # A legacy source can only be recovered from a complete literal template.
    shared=None if row.get('refs') else row['modules'].get('protolith',{}).get('inventory_source')
    return {key:shared for key in row['modules'].get('mineral_inventory',{})} if shared else {}


def database_ids(modules):
    ids={modules[kind]['database'] for kind in ('reaction','protolith','coupling')
         if 'database' in modules.get(kind,{})}
    if 'fluid_composition' in modules:
        ids.update(recipe['database_id'] for recipe in modules['fluid_composition']['fluids'].values())
    return ids


def database_requirements(modules, expected=None):
    ids=database_ids(modules)
    if len(ids)>1:
        raise ValueError('流体端元与反应模块必须使用同一数据库。可以分别导入这两个模块。')
    if expected is not None and (
            not isinstance(expected,dict) or set(expected)!=ids
            or any(not isinstance(value,str) or not DIGEST.fullmatch(value) for value in expected.values())):
        raise ValueError('模板数据库摘要与所包含的模块不一致')
    hashes={key:database(key)[1] for key in sorted(ids)}
    if expected is not None and hashes!=expected:
        raise ValueError('目标工程登记的数据库与模板记录的 SHA-256 不一致')
    if reaction:=modules.get('reaction'):
        from .phase_database import aliases

        phases=reaction['equilibrium_phases']+list(reaction.get('kinetic_phases',{}))
        names=aliases(reaction['database'],phases)
        unknown=set(names.values())-catalog(reaction['database']).keys()
        if unknown:
            raise ValueError('数据库缺少所选反应矿相：'+', '.join(sorted(unknown)))
    if 'hydrothermal_history' in modules and 'fluid_composition' in modules:
        history_feeds={row['feed'] for row in modules['hydrothermal_history']['events'] if row['feed'] is not None}
        missing=history_feeds-modules['fluid_composition']['fluids'].keys()
        if missing:
            raise ValueError('流体模块缺少所选历史所需端元：'+', '.join(sorted(missing)))
    return hashes


def verify_database_binding(row, selected):
    pins=row.get('database_sha256')
    if pins is not None:
        modules={kind:row['modules'][kind] for kind in selected}
        database_requirements(modules,{key:pins[key] for key in database_ids(modules)})


class Library:
    def __init__(self, store):
        self.path=store.root/'.v250_templates'/'library.json'

    def _read(self):
        if not self.path.exists():
            return {'schema':SCHEMA,'entries':{}}
        data=json.loads(self.path.read_text(encoding='utf-8'))
        if data['schema']!=SCHEMA:
            raise ValueError('模板库存储版本不兼容')
        return data

    @staticmethod
    def _get(data, template_id, version=None, *, active_only=True):
        if not isinstance(template_id,str) or not IDENTIFIER.fullmatch(template_id):
            raise ValueError('无效模板 ID')
        try:
            entry=data['entries'][template_id]
            if active_only and entry['active'] is None:
                raise KeyError(template_id)
            return entry['versions'][str(version if version is not None else entry['active'])]
        except KeyError as exc:
            raise ValueError('模板或指定版本不可用') from exc

    def get(self, template_id, version=None):
        return self._get(self._read(),template_id,version)

    @staticmethod
    def _missing_active_reference(state, row):
        return next((ref for ref in row['refs']
                     if state['entries'].get(ref['id'],{}).get('active') is None),None)

    def for_application(self, template_id, version):
        state=self._read()
        row=self._get(state,template_id,version)
        if self._missing_active_reference(state,row):
            raise ValueError('此版本仍引用已移除或不可用的模块，请选择已冻结依赖的新版本')
        return row

    @staticmethod
    def database_status(database_id):
        """Database role under the 2026-11-28 policy (read-only classification).

        production_thermoddem : Thermoddem V1.10, the single default production database
        historical_llnl       : LLNL, kept for historical reproduction, method validation and
                                limited database-sensitivity comparisons only
        unclassified          : the template does not record a database
        """
        if not database_id:
            return 'unclassified'
        if database_id == pipeline.phase_database.THERMODDEM:
            return 'production_thermoddem'
        if database_id == pipeline.phase_database.LLNL:
            return 'historical_llnl'
        return 'unclassified'

    def list(self, *, module='', sample='', purpose='', database_id='', tag='', since=''):
        result=[]
        state=self._read()
        for entry in state['entries'].values():
            if entry['active'] is None:
                continue
            row=entry['versions'][str(entry['active'])]
            source=row['source'].get('project','')
            db=(row['modules'].get('reaction') or {}).get('database')
            if db is None and 'fluid_composition' in row['modules']:
                db=next(iter(row['modules']['fluid_composition']['fluids'].values()))['database_id']
            if (module and module not in row['modules'] or sample and sample.casefold() not in source.casefold()
                    or purpose and purpose!=row['purpose'] or database_id and database_id!=db
                    or tag and tag not in row['tags'] or since and row['created_at']<since):
                continue
            versions=sorted(map(int,entry['versions']))
            available=[v for v in versions if not self._missing_active_reference(state,entry['versions'][str(v)])]
            item={k:row[k] for k in ('id','version','name','purpose','built_in','created_at','source','tags')}
            item.update(modules=list(row['modules']),database=db,versions=versions,
                        database_status=self.database_status(db),
                        frame_history='frame_duration_s' in row['modules'].get('hydrothermal_history',{}))
            if available!=versions:
                item['application_versions']=available
            result.append(item)
        return sorted(result,key=lambda row:(row['name'].casefold(),row['id']))

    @staticmethod
    def _check_name(data,name,exclude):
        params.string(name,100)
        if any(key!=exclude and active is not None and entry['versions'][str(active)]['name'].casefold()==name.strip().casefold()
               for key,entry in data['entries'].items() for active in (entry['active'],)):
            raise ValueError('名称已存在。请选择更新现有版本，或使用其他名称另存')

    @staticmethod
    def _modules(modules):
        private_fields(modules)
        if not isinstance(modules,dict) or not modules or set(modules)-set(params.MODULES):
            raise ValueError('模板至少需要一个受支持模块')
        for key,value in modules.items():
            params.validate_module(key,value)
        return deepcopy(modules)

    @staticmethod
    def _refs(state,refs,own_id,source):
        if not isinstance(refs,list) or len(refs)>13:
            raise ValueError('模块引用应指定有限个固定版本')
        pinned=[]
        combined={}
        inventory_sources=None
        for ref in refs:
            params.exact(ref,('id','version'))
            if type(ref['version']) is not int:
                raise ValueError('显式指定模块引用版本')
            old=Library._get(state,ref['id'],ref['version'])
            if old['id']==own_id or old['refs'] or len(old['modules'])!=1:
                raise ValueError('完整模板只能引用独立模块版本')
            verify_database_binding(old,old['modules'])
            for kind,value in old['modules'].items():
                if kind in combined:
                    raise ValueError('同一模块有多个引用')
                if kind in params.CLASS_MODULES and any(old['source'].get(k)!=source.get(k)
                    for k in ('project','layer','classification')):
                    raise ValueError('引用类别模板前需在同一来源工程确认类别')
                combined[kind]=value
                if kind=='mineral_inventory':
                    inventory_sources=inventory_binding(old)
            pinned.append(ref|{'sha256':old['sha256']})
        return combined,pinned,inventory_sources

    def save(self, *, name, modules, purpose='diagnostic', notes='', tags=(), source=None,
             refs=(), template_id=None, expected_version=None, built_in=False, database_sha256=None):
        if purpose not in USES:
            raise ValueError('未知模板用途')
        if notes:
            params.string(notes,1000)
        if not isinstance(tags,(list,tuple)) or len(tags)>15:
            raise ValueError('最多可登记 15 个标签')
        for tag in tags:
            params.string(tag,40)
        source=_clean_binding(source or {})
        with _path_lock(self.path):
            state=self._read()
            self._check_name(state,name,template_id)
            if template_id:
                old=self._get(state,template_id)
                if old['built_in'] or old['version']!=expected_version:
                    raise ValueError('模板已更新或为内置版本。请刷新或复制')
                version=old['version']+1
            else:
                template_id='tpl_'+uuid4().hex
                version=1
            referenced,pinned,inventory_sources=self._refs(state,list(refs),template_id,source)
            if inventory_sources is not None and 'mineral_inventory' not in modules:
                source=source|{'class_inventory_sources': {
                    key:inventory_sources.get(key,'旧模板未保存该类库存来源')
                    for key in referenced['mineral_inventory']}}
            # A literal override is part of the materialized payload; the
            # exact referenced versions remain available for provenance.
            actual=self._modules(referenced|modules)
            if 'class_inventory_sources' in source:
                if 'mineral_inventory' not in actual:
                    source.pop('class_inventory_sources')
                elif source['class_inventory_sources'].keys()!=actual['mineral_inventory'].keys():
                    raise ValueError('库存模板与依据记录的原生类别不一致')
            hashes=database_requirements(actual,database_sha256)
            if version>1:
                previous=old.get('database_sha256',{})
                if any(key in previous and previous[key]!=value for key,value in hashes.items()):
                    raise ValueError('本环境的数据库已改变。请恢复原文件，或将新数据库配置另存为新模板')
            row=dict(schema=SCHEMA,id=template_id,version=version,name=name.strip(),
                     purpose=purpose,notes=notes,tags=sorted(set(tags)),source=source,
                     built_in=built_in,created_at=utc_now(),modules=actual,refs=pinned,
                     database_sha256=hashes)
            row['sha256']=pipeline.identity(row)
            entry=state['entries'].setdefault(template_id,{'versions':{}})
            entry['versions'][str(version)]=row
            entry['active']=version
            _write_json(self.path,state)
        return row

    def duplicate(self, template_id, name, version=None):
        source=self.get(template_id,version)
        return self.save(name=name,modules=source['modules'],purpose=source['purpose'],
                         notes=source['notes'],tags=source['tags'],source=source['source'],
                         database_sha256=source.get('database_sha256'))

    def remove(self, template_id, expected_version, *, freeze_dependents=False):
        with _path_lock(self.path):
            state=self._read()
            row=self._get(state,template_id)
            if row['built_in'] or row['version']!=expected_version:
                raise ValueError('刷新模板版本，或复制内置模板')
            dependents=[]
            for entry in state['entries'].values():
                if entry['active'] is None:
                    continue
                dependent=entry['versions'][str(entry['active'])]
                if any(ref['id']==template_id for ref in dependent['refs']):
                    dependents.append((entry,dependent))
            if dependents and not freeze_dependents:
                raise ValueError('以下模板仍引用此模板，可先冻结引用：'+', '.join(r['name'] for _,r in dependents))
            for entry,dependent in dependents:
                version=dependent['version']+1
                frozen=dependent|dict(version=version,created_at=utc_now(),
                    refs=[ref for ref in dependent['refs'] if ref['id']!=template_id])
                frozen.pop('sha256')
                frozen['sha256']=pipeline.identity(frozen)
                entry['versions'][str(version)]=frozen
                entry['active']=version
            state['entries'][template_id]['active']=None
            _write_json(self.path,state)
        return {'removed':template_id,'frozen':[r['id'] for _,r in dependents]}

    @classmethod
    def _reference_issues(cls, state, basis):
        issues=[]
        for module,ref in basis.items():
            entry=state['entries'].get(ref['id'],{})
            row=entry.get('versions',{}).get(str(ref['version']))
            if row is None:
                reason='模板库中找不到所选版本'
            elif entry['active'] is None:
                reason='模板已移除'
            elif cls._missing_active_reference(state,row):
                reason='此版本引用了已移除或不可用的模块'
            else:
                continue
            issues.append(dict(module=module,label=params.MODULES[module],id=ref['id'],
                               version=ref['version'],template=row['name'] if row else ref['id'],
                               reason=reason))
        return issues

    def reference_issues(self, basis):
        return self._reference_issues(self._read(),basis) if basis else []

    @contextmanager
    def pin_submission(self, basis, *, database_id):
        if not basis:
            yield
            return
        # The same lock serializes template removal and the saving of a new snapshot.
        with _path_lock(self.path):
            issues=self.reference_issues(basis)
            if issues:
                names='、'.join(row['label'] for row in issues)
                raise ValueError(f'以下模块的模板引用已失效：{names}。请更换模板，或保留项目参数并解除失效引用。')
            self.verify_basis(basis,database_id=database_id)
            yield

    def verify_basis(self, basis, *, database_id=None):
        state=self._read()
        for key,ref in basis.items():
            row=self._get(state,ref['id'],ref['version'],active_only=False)
            if row['sha256']!=ref['sha256'] or row['source']!=ref['source']:
                raise ValueError('项目引用的模板版本与来源不一致')
            if database_id is None or database_id in database_ids({key:row['modules'][key]}):
                verify_database_binding(row,[key])

    def export(self, template_id, version=None):
        row=self.get(template_id,version)
        # The values are self-contained. References are frozen for transport,
        # while their origin continues to be visible in the exported record.
        return deepcopy(row)

    def import_document(self, doc, name=None):
        private_fields(doc)
        if not isinstance(doc,dict) or doc.get('schema')!=SCHEMA:
            raise ValueError('不支持的导出模板 schema')
        params.exact(doc,('schema','id','version','name','purpose','notes','tags','source',
                          'built_in','created_at','modules','refs','sha256',
                          *(('database_sha256',) if 'database_sha256' in doc else ())))
        unsigned={k:v for k,v in doc.items() if k!='sha256'}
        if pipeline.identity(unsigned)!=doc.get('sha256'):
            raise ValueError('导入模板摘要与内容不一致')
        if 'database_sha256' in doc and not isinstance(doc['database_sha256'],dict):
            raise ValueError('模板数据库摘要必须为对象')
        return self.save(name=name or doc['name'],modules=doc['modules'],purpose=doc['purpose'],
                         notes=doc['notes'],tags=doc['tags'],source=doc['source'],
                         database_sha256=doc.get('database_sha256'))


def apply_preview(reg, row, current, selected, mapping, confirmed):
    if (not isinstance(selected,list) or not selected or len(selected)!=len(set(selected))
            or set(selected)-set(row['modules'])):
        raise ValueError('选择模板中存在的模块')
    if not isinstance(mapping,dict) or (mapping and confirmed is not True):
        raise ValueError('先确认类别的明确对应关系')
    verify_database_binding(row,selected)
    modules={key:row['modules'][key] for key in selected}
    source=row['source']|{'class_inventory_sources':inventory_binding(row)}
    proposed,issues=params.apply(current,modules,source,mapping,confirmed,project=reg.project_id)
    class_bindings={key:params.class_correspondence(current,modules[key],row['source'],mapping,reg.project_id)
                    for key in selected if key in params.CLASS_MODULES}
    source_roles=row['source'].get('class_roles',{}) | row['modules'].get('structure',{})
    class_matches=[]
    before_sources=pipeline.class_inventory_sources(current)
    after_sources=pipeline.class_inventory_sources(proposed)
    if class_bindings:
        for target,values in sorted(current['classes'].items(),key=lambda item:int(item[0])):
            applied={kind:links[target] for kind,links in class_bindings.items() if target in links and not issues}
            origin=next(iter(applied.values()),None)
            class_matches.append(dict(target_id=target,target_role=values['role'],
                                      template_id=origin,template_role=source_roles.get(origin),
                                      inventory_source_before=before_sources[target],
                                      inventory_source_after=after_sources[target],
                                      applied_modules=list(applied)))
    if not issues:
        refs=dict(proposed.get('template_basis',{}))
        for key in selected:
            effective=params.split(proposed,[key])[key]
            refs[key]=dict(id=row['id'],version=row['version'],sha256=row['sha256'],
                           applied=effective,classification=proposed['classification_version'],
                           source=row['source'],class_bindings=class_bindings.get(key,{}))
        proposed['template_basis']=refs
    schedule=[]
    validation=hold=None
    if not issues:
        try:
            checked=pipeline.validate(reg,proposed)
            preview=pipeline.preview(reg,checked)
            schedule=preview['stages']
            hold=preview.get('launch_hold')
            if preview.get('template_issues'):
                labels='、'.join(row['label'] for row in preview['template_issues'])
                validation=f'{labels}仍有失效模板引用，提交前请处理。'
        except (TypeError,ValueError,KeyError) as exc:
            validation=str(exc)
    changes=diff({k:v for k,v in current.items() if k!='template_basis'},
                 {k:v for k,v in proposed.items() if k!='template_basis'})
    return dict(configuration=proposed,changes=changes,incompatible=issues,
                project_validation=validation,stages=schedule,launch_hold=hold,
                class_bindings=deepcopy(mapping),class_matches=class_matches)


def release_invalid_references(reg, cfg, selected):
    effective=frozen_basis(cfg)
    issues=Library(reg.store).reference_issues(effective)
    invalid={row['module'] for row in issues}
    if (not isinstance(selected,list) or not selected or any(not isinstance(key,str) or key not in invalid for key in selected)
            or len(set(selected))!=len(selected)):
        raise ValueError('请选择当前仍失效的模板引用')
    result=deepcopy(cfg)
    frozen_basis(result,field='template_provenance')
    origin=dict(result.get('template_provenance') or {})
    result['template_provenance']=origin
    refs=result['template_basis']
    for key in selected:
        origin[key]=refs.pop(key)
    if not refs:
        result.pop('template_basis')
    return dict(configuration=result,released=selected)


def frozen_basis(cfg, *, field='template_basis'):
    refs=cfg.get(field) or {}
    if not isinstance(refs,dict) or set(refs)-set(params.MODULES):
        raise ValueError('保存的模板引用清单无效')
    result={}
    for key,ref in refs.items():
        params.exact(ref,('id','version','sha256','applied','classification','source','class_bindings'))
        if (not IDENTIFIER.fullmatch(ref['id']) or not DIGEST.fullmatch(ref['sha256'])
                or type(ref['version']) is not int or ref['version']<1
                or ref['classification']!=cfg['classification_version']):
            raise ValueError('模板版本与当前项目分类不匹配')
        _clean_binding(ref['source'])
        if not isinstance(ref['class_bindings'],dict) or (set(ref['class_bindings'])-set(cfg['classes'])):
            raise ValueError('模板类别绑定不存在于项目分类')
        params.validate_module(key,ref['applied'])
        result[key]=ref|{'user_overrides':diff(ref['applied'],params.split(cfg,[key])[key])}
    return result


def _knob_settings(deck):
    """Record only the explicit settings sent in the existing KNOBS blocks."""
    conversions = {'iterations': int, 'convergence_tolerance': float,
                   'diagonal_scale': {'true': True, 'false': False}.__getitem__}
    result = {}
    for line in deck.splitlines():
        parts = line.split()
        if parts and parts[0].startswith('-'):
            name = parts[0][1:]
            result[name] = conversions[name](parts[1])
    return result


def reaction_defaults(cfg):
    from . import finite_phase_model, phase_database
    from geochemistry.rc3 import kinetic_options

    chemistry = cfg['chemistry']
    database_id = chemistry['database']
    recipes = chemistry['fluids']
    prepared = sorted(key for key, row in recipes.items() if 'prepared_solution_raw' in row)
    scaling = finite_phase_model.equilibrium_scaling(chemistry, database_id)
    integrator = finite_phase_model.kinetic_integrator(chemistry)
    kinetics = chemistry.get('kinetic_phases', {})
    mpi = cfg['resources'].get('chemistry_backend') == 'mpi'

    # ReactionInput emits high-precision SELECTED_OUTPUT, then sets 1e-13
    # for decks containing prepared native solutions. The assembly can
    # subsequently issue a separate KNOBS block to the native workers.
    startup = dict(iterations=100, convergence_tolerance=1e-8, diagonal_scale=False)
    selected_output = dict(high_precision=True, initial_convergence_tolerance=1e-12)
    initial_knobs = dict(convergence_tolerance=1e-13) if prepared else {}
    overrides = {}
    if database_id == history.DB:
        # The finite, pooled and regional LLNL assemblers send identical
        # controls after native construction. These differ from defaults.
        overrides = _knob_settings(finite_phase_model.NUMERICS)
    elif scaling == 'diagonal':
        overrides = _knob_settings(finite_phase_model.DIAGONAL_SCALING)
    controls = startup | dict(convergence_tolerance=selected_output['initial_convergence_tolerance'])
    controls.update(initial_knobs)
    controls.update(overrides)
    if mpi or kinetics or chemistry.get('gas_screen') or database_id == phase_database.THERMODDEM:
        assembly = 'finite phase'
    elif 'regional_transport' in chemistry:
        assembly = 'regional equilibrium'
    else:
        assembly = 'coarse cell equilibrium'
    declared={}
    if 'charge_policy' in cfg.get('class_model',{}):
        from . import class_charge, charge_policy
        if cfg['class_model']['charge_policy'] != charge_policy.VERSION:
            raise ValueError('Unknown frozen class charge policy')
        active=cfg['class_model']['chemistry']!='frozen'
        declared=dict(cumulative_charge=charge_policy.POLICY, initial_mode='regular',
            regular_knobs=class_charge.native_controls('regular') if active else None,
            strict_replay_knobs=class_charge.native_controls('strict') if active else None,
            recovery='One strict replay from the audited parent. Return to regular after independent readback.')
        if active:
            controls.update(declared['regular_knobs'])
    return controls | declared | dict(
        assembly=assembly,
        phreeqc_control_order=dict(engine_startup=startup, selected_output=selected_output,
                                  initial_deck_knobs=initial_knobs, assembly_knobs=overrides,
                                  **({'regular_stage':declared['regular_knobs'],
                                      'strict_replay':declared['strict_replay_knobs']} if declared else {})),
        prepared_fluid_ids=prepared,
        convergence_parameters_scope='Base worker settings before automatic PHREEQC retry strategies.',
        component_h2o=True, solution_units_option=2, solid_stock_units_option=0, saturation=1.,
        representative_water_L=1., merge_identical_stages=True, kinetic_integrator=integrator,
        kinetic_phase_tolerances_mol={phase:spec['absolute_tolerance_mol'] for phase,spec in kinetics.items()},
        kinetic_engine_options=kinetic_options.effective(
            integrator,finite_phase_model.kinetic_controls(chemistry)) if kinetics else None,
        updates_per_event=chemistry['updates_per_event'] if 'reaction_interval_s' not in chemistry else None,
        physical_interval_s=chemistry.get('reaction_interval_s'))


def numerical_defaults(cfg, *, inherited_mpi_partitions=None):
    """Record the inputs and native defaults selected by the validated pipeline."""
    from . import mineral_basis

    chemistry=cfg['chemistry']
    regional=chemistry.get('regional_transport')
    hydro=cfg['hydraulics']
    settings=petsc_controls.normalize(hydro.get('petsc_controls',{}))
    hydraulic=dict(algorithm='direct sparse masked network',pressure_at='outer native faces',
        active_geometry='declared transport classes',mpi_ranks_used=0) if regional and hydro['backend']!='petsc' else dict(
        ksp='cg',pc='gamg',max_iterations=settings['max_iterations'],relative_tolerance=hydro['rtol'],
        mpi_ranks_if_solved=cfg['resources']['ranks'],gamg=petsc_controls.gamg(settings))
    if regional and hydro['backend']=='petsc':
        hydraulic.update(algorithm='PETSc CG/GAMG, active native wet components',
                         pressure_at='outer native faces',active_geometry='declared transport classes')
    if cfg['hydraulics']['backend']==pipeline.openlb_transport.BACKEND:
        hydraulic=dict(algorithm='registered OpenLB D3Q19 populations, steady signed native faces',
            native_settings_artifact=pipeline.openlb_transport.QUALIFICATION,
            pressure_at='archived OpenLB pressure reservoirs',new_mpi_ranks_used=0)
    grid=dict(method='bidirectional shared-face aggregation',resolved_water_domains='native six-neighbour',
              **regional) if regional else dict(method='bidirectional shared-face aggregation'
              if (cfg['feedback']['mode']=='R1-fine' or chemistry.get('shared_face_transport')=='directed')
              else 'signed shared-face aggregation',
              resolved_water_domains='one per coarse cell')
    if coupling_options.fixed_exchange_enabled(cfg['feedback']):
        grid['fixed_field_exchange']=dict(
            molecular_contact='harmonic water-filled coarse area',
            active_dispersion_flux='gross opposing native face components; scaled with imposed RQ',
            closed_stage='internal molecular diffusion only among imposed-flow terms')
    resources=cfg['resources']
    if resources.get('chemistry_backend')=='mpi':
        from .mpi_reaction_transport import MPI_RANKS

        count=MPI_RANKS if inherited_mpi_partitions is None else inherited_mpi_partitions
        if type(count) is not int or count not in (MPI_RANKS-1,MPI_RANKS):
            raise ValueError('待接续检查点的 MPI 化学分区身份未知')
        execution=dict(backend='mpi',mpi_ranks=MPI_RANKS,reaction_partitions=count,threads_per_partition=1,
                       worker_ranks=list(range(MPI_RANKS-count,MPI_RANKS)))
    else:
        execution=dict(backend='openmp',mpi_ranks=0,native_threads=resources['workers'])
    if resources.get('archive_native_failure'):
        execution['archive_native_failure']=True
    return dict(schema='frlbm.v25.numerical_defaults/2', database_id=chemistry['database'],
                database_sha256=database(chemistry['database'])[1],molar_volume_cm3_mol=mineral_basis.for_config(cfg),
                hydraulic_solver=hydraulic,reaction=reaction_defaults(cfg),chemistry_execution=execution,
                water=dict(storage=cfg['feedback'].get('water_storage','fixed'),geometric_volume_unit='m3',phase_volume_conversion=1e-6),
                thermal=cfg.get('thermal','prescribed_uniform_stages'),grid=grid,feedback=cfg['feedback'])
