"""JSON operations used by the v2.5 template manager and stage forms."""
import json

from geochemistry.v200.simulation import registered_input
from project_results import resource_trash
from project_results.workflow import WorkflowRegistry
from . import openlb_window_templates, petsc_controls, project_pipeline as pipeline, reaction_policy
from . import template_library as templates, template_parameters as params

READS = {'templates','template','template-export'}
WRITES = {'template-save','template-copy','template-delete','template-import',
          'template-compare','template-preview','template-measured-save','template-measured-preview',
          'template-release-invalid'}


def read(db, action, value):
    library=templates.Library(db)
    if action=='templates':
        return dict(entries=library.list(module=value('module'),sample=value('sample'),
            purpose=value('purpose'),database_id=value('database'),tag=value('tag'),since=value('since')),
            modules=params.MODULES,purposes=templates.USES)
    version=int(value('version')) if value('version') else None
    operation=library.export if action=='template-export' else library.get
    return operation(value('id'),version)


def _project(db, data):
    project=data['project']
    resource_trash.ensure_write_target(db,{'project_id':project})
    return WorkflowRegistry(db,project)


def _version(row):
    value=row.get('version')
    if value is not None and type(value) is not int:
        raise ValueError('指定可用的数字版本')
    return value


def _configuration_modules(db, data):
    reg=_project(db,data)
    run=data.get('run')
    if run:
        configuration,config_file_sha=pipeline.frozen_configuration(reg,run)
    else:
        configuration=pipeline.browser_configuration(reg,data['configuration'],data.get('configuration_run'))
    selected=data['selected']
    if not isinstance(selected,list) or not selected or len(selected)!=len(set(selected)):
        raise ValueError('选择要保存的模板模块')
    if configuration.get('schema')!=pipeline.SCHEMA:
        raise ValueError('不支持的项目配置版本')
    if not run and set(selected)&params.CLASS_MODULES:
        ref,_=pipeline.labels(reg,configuration['layer'])
        if ref['sha256']!=configuration['classification_version']:
            raise ValueError('已声明类别与项目原生分类不符')
    if not run and 'hydraulic' in selected and configuration['hydraulics']['backend']=='petsc':
        hydraulic=configuration['hydraulics']
        settings=petsc_controls.normalize(hydraulic.get(params.PETSC_CONTROLS,{}))
        configuration=configuration | {'hydraulics':hydraulic | {params.PETSC_CONTROLS:settings}}
    if not run and 'reaction' in selected and reaction_policy.FIELD in configuration['chemistry']:
        configuration=pipeline.validate(reg,configuration)[0]
    modules=params.split(configuration,selected)
    source=templates.binding(reg,configuration,run,include_class_roles=bool(set(selected)&params.CLASS_MODULES),
                             include_inventory_sources='mineral_inventory' in selected)
    archived_defaults=None
    if run:
        source['configuration_sha256']=config_file_sha
        snapshot_path='diagnostics/'+pipeline.EXECUTION
        row=reg.run(run)
        if any(item['path']==snapshot_path for item in row['artifacts']):
            entry,path=registered_input(reg,run,snapshot_path)
            frozen=json.loads(path.read_bytes())
            if (frozen.get('project')!=reg.project_id or frozen.get('run')!=run
                    or frozen.get('configuration_artifact')!='diagnostics/project_configuration.json'
                    or frozen.get('configuration_sha256')!=pipeline.identity(configuration)):
                raise ValueError('执行快照与该运行的冻结配置不匹配')
            for key,value in modules.items():
                recorded=frozen['module_values'].get(key)
                if recorded is None or pipeline.identity(recorded)!=pipeline.identity(value):
                    raise ValueError(f'执行快照的模块内容与冻结配置不匹配：{params.MODULES[key]}')
            modules={key:frozen['module_values'][key] for key in selected}
            source['execution_snapshot_sha256']=entry['sha256']
            db_id=configuration['chemistry']['database']
            archived_defaults=frozen.get('numerical_defaults') or {}
            archive_hash=archived_defaults.get('database_sha256')
            if archive_hash and templates.database_ids(modules):
                templates.database_requirements(modules,{db_id:archive_hash})
    hydraulic=modules.get('hydraulic')
    if hydraulic and hydraulic['backend']=='petsc' and archived_defaults and 'hydraulic_solver' in archived_defaults:
        archived_settings=petsc_controls.from_archive(archived_defaults['hydraulic_solver'])
        declared=hydraulic.get(params.PETSC_CONTROLS,archived_settings)
        if declared != archived_settings:
            raise ValueError('冻结的水力数值设置与配置不一致')
        modules['hydraulic']=hydraulic | {params.PETSC_CONTROLS:archived_settings}
    return modules,source


def write(db, action, data):
    library=templates.Library(db)
    if action=='template-measured-save':
        return openlb_window_templates.save(_project(db,data),library,data)
    if action=='template-measured-preview':
        return openlb_window_templates.preview(_project(db,data),library.for_application(data['id'],_version(data)),data)
    if action=='template-import':
        document=json.loads(data['document_json']) if 'document_json' in data else data['document']
        row=library.import_document(document,data.get('name'))
        modules=row['modules']
        notes=[]
        if row['database_sha256'] and 'database_sha256' not in document:
            notes.append('旧模板未记录原数据库摘要，本版本已核对并绑定目标环境的数据库。')
        if 'frame_duration_s' in modules.get('hydrothermal_history',{}):
            notes.append('在第 9 页选择具有匹配帧数和帧时长的已登记原生窗口。')
        if modules.get('hydraulic',{}).get('backend')==pipeline.openlb_transport.BACKEND:
            notes.append('应用时需选择目标样品已验收的 OpenLB 原生面通量。')
        if modules.get('computing_resources',{}).get('chemistry_backend')=='mpi':
            from importlib.util import find_spec
            from .mpi_reaction_transport import launcher_path

            if find_spec('mpi4py') is None or launcher_path() is None:
                notes.append('本环境缺少 MPI 化学启动依赖，使用前需准备 mpi4py 和 mpiexec。')
        if set(modules)&params.CLASS_MODULES:
            notes.append('跨样品应用时须核对类别对应。')
        return row|{'import_notes':notes}
    if action=='template-copy':
        return library.duplicate(data['id'],data['name'],_version(data))
    if action=='template-delete':
        return library.remove(data['id'],_version(data),freeze_dependents=data.get('freeze_dependents') is True)
    if action=='template-release-invalid':
        reg=_project(db,data)
        current=pipeline.browser_configuration(reg,data['configuration'],data.get('configuration_run'))
        checked=pipeline.validate(reg,current)[0]
        return templates.release_invalid_references(reg,checked,data['selected'])
    if action=='template-preview':
        reg=_project(db,data)
        current=pipeline.browser_configuration(reg,data['configuration'],data.get('configuration_run'))
        ref,_=pipeline.labels(reg,current['layer'])
        if ref['sha256']!=current['classification_version']:
            raise ValueError('项目分类已更新，请重新读取当前标签')
        row=library.for_application(data['id'],_version(data))
        return templates.apply_preview(reg,row,current,data['selected'],data.get('mapping',{}),data.get('confirmed') is True)
    if action=='template-compare':
        left,right=[library.get(ref['id'],_version(ref)) for ref in (data['left'],data['right'])]
        return dict(differences=templates.diff(left['modules'],right['modules']))
    if action!='template-save':
        raise ValueError('未知的模板操作')
    template_id=data.get('id')
    previous=library.get(template_id) if template_id else None
    if 'configuration' in data or data.get('run'):
        modules,source=_configuration_modules(db,data)
    else:
        modules=data.get('modules',{})
        source=previous['source'] if previous else {}
    return library.save(name=data['name'],modules=modules,source=source,refs=data.get('refs',[]),
        purpose=data.get('purpose','diagnostic'),tags=data.get('tags',[]),notes=data.get('notes',''),
        template_id=template_id,expected_version=_version(data))
