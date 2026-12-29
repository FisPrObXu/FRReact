"""Candidate-local job routing for the pinned stable OpenLB solver."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from legacy_workbench import flow_workbench as legacy
from ctpro_version import SOLVER_RELATIVE, SOLVER_VERSION as STABLE_VERSION
from project_results.store import _path_lock,sha256_file
from project_results.workflow import WorkflowRegistry, local_file

STABLE_BINARY_SHA256 = '5fe3bf3a17601fc15a0a4ce66a2ed513515537c86e95e7728ec5456a22802bfd'
STABLE_SOURCE_CPP = '29d2ad41131b33334a4c428c665011e204dacdb7badb6747cb9399818be115ef'
ACTIVE = {'REGISTERED','QUEUED','QUEUED_WAITING_FOR_SLOT','RUNNING','CANCELLING'}


def journal_directory(store):
    directory=store.root/'.v200-simulation'
    if any(path.is_symlink() for path in (directory,directory/'jobs.json',directory/'server.lock')):
        raise ValueError('候选任务日志目录、日志和锁须为项目根内本地路径')
    return directory


def validate_journal(store,document):
    """Authenticate ownership of all recorded jobs before replay can write any run."""
    if (not isinstance(document,dict) or document.get('schema_version')!='ctpro-jobs/1.1'
            or not isinstance(document.get('jobs'),list)):
        raise ValueError('候选任务日志格式无效')
    ids=set()
    for job in document['jobs']:
        if not isinstance(job,dict) or not {'id','project_id','run_id','status'}<=job.keys():
            raise ValueError('候选任务日志记录不完整')
        ident,project,run=(job[key] for key in ('id','project_id','run_id'))
        if not isinstance(ident,str) or not ident or ident in ids:
            raise ValueError('候选任务日志 ID 无效或重复')
        ids.add(ident)
        manifest=store.read_manifest(project,run)
        if (manifest.get('project_id'),manifest.get('run_id'),manifest.get('job_id'),
                manifest.get('software_version'),manifest.get('run_type')) != (project,run,ident,store.software_version,'flow'):
            raise ValueError(f'任务 {ident} 与候选流动结果归属不符')
        if (job.get('solver_binary_sha256')!=STABLE_BINARY_SHA256
                or manifest.get('solver_binary_sha256')!=STABLE_BINARY_SHA256):
            raise ValueError(f'任务 {ident} 的求解器指纹不符')
        if job.get('kind') or job.get('external_execution') or job.get('resume'):
            raise ValueError(f'任务 {ident} 的恢复类型不受候选工作台支持')
        project_dir=legacy.project_dir(project)
        run_dir=store.run_dir(project,run)
        paths=job.get('project_relative_paths') or {}
        required={'geometry','labels','output_root'}
        if not isinstance(paths,dict) or not required<=paths.keys():
            raise ValueError(f'任务 {ident} 缺少项目内路径')
        owners={
            'geometry':run_dir/'metadata/input_snapshot',
            'source_geometry':run_dir/'metadata/input_snapshot',
            'labels':run_dir/'metadata/input_snapshot',
            'run_dir':run_dir/'solver',
            'output_root':run_dir/'solver',
        }
        for key,owner in owners.items():
            if key not in paths and not job.get(key):
                continue
            relative=paths.get(key)
            if (not isinstance(relative,str) or Path(relative).is_absolute()
                    or not owner.resolve().is_relative_to(run_dir)
                    or not (project_dir/relative).resolve().is_relative_to(owner)):
                raise ValueError(f'任务 {ident} 路径超出所属运行: {key}')
        if job.get('restart_from'):
            snapshot=(run_dir/'metadata/checkpoint_snapshot').resolve()
            path=paths.get('restart_from')
            hashes=job.get('checkpoint_input_hashes')
            frozen_prefix=(run_dir/'metadata/checkpoint_snapshot').relative_to(project_dir).as_posix()+'/'
            recorded={name:digest for name,digest in manifest['input_hashes'].items()
                      if name.startswith(frozen_prefix)}
            parameters=manifest.get('parameters') or {}
            if (snapshot!=run_dir/'metadata/checkpoint_snapshot' or not isinstance(path,str) or Path(path).is_absolute()
                    or (project_dir/path).resolve()!=snapshot/'solver_checkpoint'
                    or not isinstance(hashes,dict) or f'{path}.meta' not in hashes or hashes!=recorded
                    or parameters.get('input_refs',{}).get('restart_from')!=path
                    or legacy.job_config_hash(job)!=parameters.get('config_sha256')
                    or any((project_dir/relative).resolve().parent!=snapshot for relative in hashes)):
                raise ValueError(f'任务 {ident} 的恢复检查点归属不符')
            paths=dict(paths)
            paths.pop('restart_from')
        elif job.get('checkpoint_input_hashes'):
            raise ValueError(f'任务 {ident} 缺少恢复检查点路径')
        if set(paths)-owners.keys() or job.get('field') or job.get('flux'):
            raise ValueError(f'任务 {ident} 包含未支持的恢复路径')


def configure(store):
    """Use the legacy scheduler with a dedicated journal in this process."""
    legacy.PROJECTS_ROOT=store.root
    legacy.RUNS=journal_directory(store)
    legacy.JOBS_FILE=legacy.RUNS/'jobs.json'
    legacy.JOB_STORE_VERSION=store.software_version
    legacy.SOLVER=legacy.ROOT/SOLVER_RELATIVE
    legacy.READ_ROOTS=list(dict.fromkeys([*legacy.READ_ROOTS,store.root]))
    assert_solver(store)
    legacy.load_jobs(discover_legacy=False,journal_validator=lambda document:validate_journal(store,document))
    legacy.recover_jobs()


def assert_solver(store):
    if legacy.PROJECTS_ROOT!=store.root or legacy.JOB_STORE_VERSION!=store.software_version:
        raise RuntimeError('候选任务队列未启动')
    if legacy.SOLVER!=(legacy.ROOT/SOLVER_RELATIVE) or sha256_file(legacy.SOLVER)!=STABLE_BINARY_SHA256:
        raise RuntimeError('稳定 OpenLB 二进制指纹不匹配')
    return dict(version=STABLE_VERSION,binary_sha256=STABLE_BINARY_SHA256,
                release_source_cpp_sha256=STABLE_SOURCE_CPP,experimental=False)


def registered_input(registry,run,name):
    summary=registry.run(run)
    record=next((r for r in summary['artifacts'] if r['path']==name),None)
    if record is None:
        raise ValueError('缺少已登记的输入 '+name)
    return registry.artifact(run,record['artifact_id'])


def prepare(store,project,roi_run,payload):
    from structure_package import HYDRAULIC_DOMAIN_LABELS, build_flow_labels_from_hydraulic

    binding=assert_solver(store)
    registry=WorkflowRegistry(store,project)
    source=registry.run(roi_run)
    if source['scenario_id']!='v200_imported_roi' or source['status']!='COMPLETED':
        raise ValueError('选择已完成的 ROI 导出')
    mask_ref,mask_path=registered_input(registry,roi_run,'fields/roi.npz')
    geom_ref,geom_path=registered_input(registry,roi_run,'diagnostics/roi_geometry.json')
    roi=json.loads(geom_path.read_text())
    coords=roi['coordinates']
    if coords['origin'] is None or not np.array_equal(coords['direction'],np.eye(3)):
        raise ValueError('当前 LBM 坐标还原要求导入局部轴方向为单位矩阵')
    if not np.allclose(coords['spacing'],coords['spacing'][0],rtol=1e-8,atol=0.):
        raise ValueError('稳定 LBM 要求各方向体素间距相同')
    with np.load(mask_path,allow_pickle=False) as data:
        if not {'roi','hydraulic'}<=set(data.files):
            raise ValueError('ROI 缺少水力域或有效掩模')
        mask=np.asarray(data['roi'],dtype=np.uint8)
        classes=np.asarray(data['hydraulic'],dtype=np.uint8)
    shape=tuple(coords['shape_zyx'])
    if min(shape)<4 or mask.shape!=shape or classes.shape!=shape or not mask.any():
        raise ValueError('无效的 LBM 窗口')
    model=payload['model']
    axis=payload['axis']
    if model not in ('M0','M1') or axis not in ('x','y','z'):
        raise ValueError('选择 M0/M1 和 x/y/z 压差方向')
    uncertain=payload.get('uncertain_mode','error')
    if uncertain not in ('error','solid') or (uncertain=='error' and np.any((classes==5)&(mask!=0))):
        raise ValueError('窗口含不确定域，请明确是否按固体处理')
    material = {}
    # The solver flag contract requires placeholders for absent porous classes.
    porous_classes=bool(model=='M1' and np.isin(classes[mask!=0],[2,3]).any())
    for code,name in [(2,'high'),(3,'low')]:
        used=bool(model=='M1' and np.any((classes==code)&(mask!=0)))
        values=dict(used=used,source=payload.get('k_evidence','ASSUMED_SCENARIO') if used else 'UNUSED')
        for parameter,neutral,maximum in [('k',1e-12,None),('phi',1.,1.)]:
            label=f'{name}_{parameter}'
            values[parameter]=legacy.parse_float(payload,label,0.,1e-30,maximum) if used else neutral
        material[name]=values
    settings={key:legacy.parse_float(payload,key,default,minimum,maximum) for key,default,minimum,maximum in
              [('delta_p',1.,1e-15,None),('rho',1000.,1e-12,None),('mu',.001,1e-15,None),('tau',.8,.5000001,1.999)]}
    settings.update({key:legacy.parse_int(payload,key,default,minimum,maximum) for key,default,minimum,maximum in
                     [('mpi',1,1,64),('max_steps',12000,1,2000000),('sample_interval',250,1,1000000),
                      ('reservoir_layers',3,0,20),('checkpoint_interval',5000,0,2000000)]})
    floats=[settings[key] for key in ('delta_p','rho','mu','tau')]
    floats.extend(v[key] for v in material.values() for key in ('k','phi'))
    if not np.isfinite(floats).all():
        raise ValueError('物性、压力与数值参数必须有限')
    for key in ('mpi','max_steps','sample_interval','reservoir_layers','checkpoint_interval'):
        if key in payload and type(payload[key]) is not int:
            raise ValueError(key+' 必须为整数')
    legacy.validate_mpi_request(settings['mpi'])
    area_axis='zyx'.index(axis)
    area_per_voxel=float(np.prod(np.delete(coords['spacing'],'xyz'.index(axis))))
    areas=[int(np.count_nonzero(np.take(mask,i,axis=area_axis)))*area_per_voxel for i in (0,-1)]
    if min(areas)<=0:
        raise ValueError('窗口沿所选轴的一端没有有效截面积')
    overrides={2:'IMPERMEABLE_SOLID',3:'IMPERMEABLE_SOLID'} if model=='M0' else {}
    if uncertain=='solid':
        overrides[5]='IMPERMEABLE_SOLID'
    settings.update(axis=axis,model=model,uncertain_mode=uncertain,material=material,
                    end_face_areas_m2=areas,porous_classes=porous_classes)

    run=store.create_run(project,scenario_id='v200_lbm_preparation',title=f'{model} {axis} ROI',
                         run_type='analysis',status='RUNNING',
                         input_hashes={mask_ref['path']:mask_ref['sha256'],geom_ref['path']:geom_ref['sha256']},
                         parameters=dict(source_run_id=roi_run,**settings))
    rid=run['run_id']
    root=store.run_dir(project,rid)
    try:
        with TemporaryDirectory(prefix='.lbm-input-',dir=root) as temp:
            staged=Path(temp)
            (staged/'arrays').mkdir()
            mask_name='arrays/roi_mask.uint8.raw'
            mask.tofile(staged/mask_name)
            classes.tofile(staged/HYDRAULIC_DOMAIN_LABELS)
            structure=dict(arrays={name:{'dtype':'uint8'} for name in (mask_name,HYDRAULIC_DOMAIN_LABELS)},
                           shape_xyz=tuple(reversed(shape)),spacing_m_xyz=coords['spacing'],origin_m_xyz=coords['origin'],
                           structure=dict(outside_roi_voxels=int((mask==0).sum()),roi_domain_voxels=int((mask!=0).sum())))
            mapped=build_flow_labels_from_hydraulic(staged,structure,root/'fields/labels.vti',root/'fields/geometry.vti',overrides)
        for name in ('geometry.vti','labels.vti'):
            store._record(project,rid,'fields',root/'fields'/name,'solver_input')
        source_document=dict(source_roi_run=roi_run,coordinates=coords,bounds_zyx=roi['bounds_zyx'],
                             stable_solver=binding,settings=settings,mapping=mapped)
        store.save_diagnostic(project,rid,'lbm_preparation.json',source_document)
        store.update_run(project,rid,status='COMPLETED',scientific_validity={'state':'INPUTS_PREPARED'})
        return dict(run_id=rid,**source_document)
    except Exception as error:
        store.update_run(project,rid,status='FAILED',error=str(error))
        raise


def submit(store,project,prepared,*,axis=None,batch_id=None):
    binding=assert_solver(store)
    registry=WorkflowRegistry(store,project)
    trace=registry.run(prepared)
    if trace['scenario_id']!='v200_lbm_preparation' or trace['status']!='COMPLETED':
        raise ValueError('选择已保存的 LBM 参数运行')
    _, preparation=registered_input(registry,prepared,'diagnostics/lbm_preparation.json')
    _, geo=registered_input(registry,prepared,'fields/geometry.vti')
    _, labels=registered_input(registry,prepared,'fields/labels.vti')
    doc=json.loads(preparation.read_text())
    if doc['stable_solver']!=binding:
        raise ValueError('参数记录的求解器版本与当前稳定版不一致')
    settings=doc['settings']
    physics={key:settings[key] for key in ('axis','delta_p','rho','mu','tau','mpi','max_steps','sample_interval',
                                          'reservoir_layers','checkpoint_interval','uncertain_mode')}
    for kind in ('low','high'):
        for unit in ('k','phi'):
            physics[f'{kind}_{unit}']=settings['material'][kind][unit]
    legacy.runtime_preflight()
    _, roi_path=registered_input(registry,doc['source_roi_run'],'diagnostics/roi_geometry.json')
    if json.loads(roi_path.read_text())['coordinates']!=doc['coordinates']:
        raise ValueError('ROI 原始坐标与已保存模型不符')
    areas=settings['end_face_areas_m2']
    if axis is not None:
        if axis not in ('x','y','z'):
            raise ValueError('无效的计划方向')
        _, mask_path=registered_input(registry,doc['source_roi_run'],'fields/roi.npz')
        with np.load(mask_path,allow_pickle=False) as arrays:
            mask=arrays['roi']
        dim='zyx'.index(axis)
        pitch=doc['coordinates']['spacing']
        face_area=float(np.prod(np.delete(pitch,'xyz'.index(axis))))
        areas=[int(np.count_nonzero(np.take(mask,end,axis=dim)))*face_area for end in (0,-1)]
        if min(areas)<=0:
            raise ValueError('窗口沿所选轴的一端没有有效截面积')
        physics['axis']=axis
    return legacy.enqueue(dict(project_id=project,case_id=project,geometry=str(geo),labels=str(labels),
                               scenario_model=settings['model'],scenario_test_only=True,resume=False,
                               shape_zyx=doc['coordinates']['shape_zyx'],
                               bbox_zyx=[v for bound in doc['bounds_zyx'] for v in bound],geometry_source_run_id=prepared,
                               effective_area_m2=areas[0],effective_area_source='original_valid_ROI_low_face_not_pore_area',
                               material_evidence={f'{k.upper()}_K_POROUS':v for k,v in settings['material'].items()},
                               context={'stable_solver_release':binding,'source_run_id':prepared,'coordinates':doc['coordinates'],
                                        'both_end_face_areas_m2':areas,'batch_id':batch_id},**physics))


def resume_native(store,project,run):
    from geochemistry.v200 import lbm_checkpoint

    binding=assert_solver(store)
    proof=lbm_checkpoint.inspect(store,project,run)
    if proof['status']!='METADATA_MATCH':
        raise ValueError('原生检查点尚未通过身份核对')
    if proof['next_step']>=proof['max_steps']:
        raise ValueError('检查点已达到原最大步数')
    registry=WorkflowRegistry(store,project)
    root=store.run_dir(project,run)
    attempt=local_file(root,proof['head_path']).parent
    saved=json.loads(local_file(attempt,'job.json').read_text(encoding='utf-8'))
    if (saved.get('project_id'),saved.get('run_id'),legacy.job_config_hash(saved))!=(project,run,proof['config_sha256']):
        raise ValueError('保存的求解参数与检查点绑定不一致')
    source=store.read_manifest(project,run)
    if source.get('run_type')!='flow' or saved['native_populations']:
        raise ValueError('请选择常规稳定求解运行')
    parameters=source['parameters']
    prior=source.get('context',{})
    context={k:prior[k] for k in ('coordinates','both_end_face_areas_m2','bbox_zyx') if k in prior}
    context.update(stable_solver_release=binding,source_run_id=run,batch_id=None,
                   checkpoint_restart={'source_run_id':run,'source_manifest_sha256':registry.run(run)['manifest_sha256'],
                                       'next_step':proof['next_step'],'config_sha256':proof['config_sha256'],
                                       'pressure_ramp_steps':proof['pressure_ramp_steps']})
    payload=dict(saved,context=context,project_id=project,resume=False,
                 restart_from=str((attempt/lbm_checkpoint.HEAD).with_suffix('')))
    payload.pop('output_root',None)
    for key in ('geometry','source_geometry','labels'):
        path=local_file(registry.root,parameters['input_refs'][key])
        if not path.is_relative_to(root/'metadata/input_snapshot'):
            raise ValueError('恢复流动输入与源运行归属不符')
        payload[key]=str(path)
    files=[(local_file(root,asset['path']),asset['sha256']) for asset in proof['files']]
    legacy.runtime_preflight()
    with _path_lock(journal_directory(store)/'submit-native-checkpoint'):
        with legacy.JOB_LOCK:
            if any(x.get('project_id')==project and x.get('status') in ACTIVE
                   and (x.get('context') or {}).get('checkpoint_restart',{}).get('source_run_id')==run
                   for x in legacy.JOBS.values()):
                raise ValueError('此检查点已有活动续算')
        return legacy.enqueue(payload,checkpoint_files=files)


def jobs(store,project):
    assert_solver(store)
    store.project_dir(project)
    with legacy.JOB_LOCK:
        rows=[dict(job) for job in legacy.JOBS.values() if job.get('project_id')==project]
    return [dict(id=j['id'],run_id=j.get('run_id'),status=j['status'],error=j.get('error'),
                 axis=j.get('axis'),model=j.get('scenario_model'),mpi=j.get('mpi'),progress=legacy._job_progress(j,j.get('summary') or {}))
            for j in rows]


def cancel(store,project,job_id):
    assert_solver(store)
    if not any(row['id']==job_id for row in jobs(store,project)):
        raise ValueError('任务不属于当前项目')
    return legacy.cancel_job(job_id)


def collect(store,project,run):
    """Register stable solver output from this candidate run before plotting."""
    lock=store.run_dir(project,run)/'metadata/v200-collect'
    with _path_lock(lock):
        return _collect(store,project,run)


def _collect(store,project,run):
    assert_solver(store)
    registry=WorkflowRegistry(store,project)
    trace=registry.run(run)
    manifest=store.read_manifest(project,run)
    expected=manifest.get('context',{}).get('stable_solver_release',{})
    if trace['run_type']!='flow' or expected.get('binary_sha256')!=STABLE_BINARY_SHA256:
        raise ValueError('选择候选工作台提交的稳定 OpenLB 运行')
    if manifest.get('status') in ACTIVE:
        raise ValueError('任务仍在运行')
    attempt_rel=manifest.get('solver_attempt_directory')
    if not attempt_rel:
        return dict(run_id=run,status=trace['status'],artifacts=trace['artifacts'])
    root=store.run_dir(project,run)
    attempt=(registry.root/attempt_rel).resolve()
    if not attempt.is_relative_to(root/'solver') or not attempt.is_dir():
        raise ValueError('求解路径与运行归属不符')
    registered={row['path'] for row in trace['artifacts']}
    for key in ('summary.json','convergence.csv','conditions.json','stdout.log','stderr.log'):
        relative=(attempt/key).relative_to(root).as_posix()
        if relative not in registered and (attempt/key).is_file():
            store._record(project,run,'solver',local_file(root,relative),'solver_output')
    from geochemistry.v200.lbm_checkpoint import HEAD, committed_files
    if (attempt/HEAD).is_file():
        try:
            _, checkpoint, _ = committed_files(attempt)
        except (OSError, ValueError):
            checkpoint = []
        for file in checkpoint:
            relative = file.relative_to(root).as_posix()
            if relative not in registered:
                store._record(project,run,'solver',local_file(root,relative),'checkpoint')
    if manifest.get('status') not in ('CANCELLED_BY_USER','FAILED','FAILED_NO_SUMMARY'):
        from tools.v190.prepare_flow import prepare_run
        if not manifest.get('context',{}).get('flow_field') and any(attempt.rglob('*iT*.vtm')):
            prepare_run(project,run,store=store,make_flux=False)
    return registry.run(run)
