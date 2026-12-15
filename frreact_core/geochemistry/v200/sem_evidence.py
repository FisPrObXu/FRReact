"""Verify and preview SEM evidence without merging historical acquisition groups."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PureWindowsPath

from project_results.store import sha256_file
from project_results.workflow import WorkflowRegistry, artifact_id, local_file

SEM_RUN = 'sem_registration'
UPLOAD_SCENARIO = 'v200_sem_observation'
UPLOAD_LIMIT = 64 << 20
UPLOADED_ELECTRON = 'uploaded_electron_observation'
ELECTRON_GROUPS = {'current_session_electron', 'original_receipt_electron', UPLOADED_ELECTRON}
EDS_SCENARIO = 'v200_eds_electron_fit'


def _legacy_catalogue(store, project):
    registry = WorkflowRegistry(store, project)
    directory = registry.root / 'results' / SEM_RUN / 'sem_registration'
    root = directory.relative_to(registry.root)
    if not (directory/'session.json').is_file():
        return dict(project_id=project, status='NO_SEM_SESSION', images=[], issues=[]), {}
    session_path = local_file(registry.root, root/'session.json')
    receipt_path = local_file(registry.root, root/'input_receipt.json')
    session = json.loads(session_path.read_text(encoding='utf-8'))
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    if session.get('project_id') != project or receipt.get('project_id') != project:
        raise ValueError('SEM 会话和项目身份不一致')
    rows, paths, issues = [], {}, []

    def add(relative, expected, label, group, scale=None):
        if not expected:
            issues.append({'status':'SOURCE_HASH_UNAVAILABLE','file':str(relative)})
            return
        try:
            path = local_file(registry.root, relative)
            if sha256_file(path) != expected:
                raise ValueError('SHA256 difference')
        except (OSError,ValueError) as exc:
            issues.append({'status':'SOURCE_VERIFICATION_FAILED','file':str(relative),'reason':str(exc)})
            return
        aid = artifact_id(project,SEM_RUN,str(relative),expected)
        rows.append(dict(artifact_id=aid, path=str(relative), sha256=expected, label=label,
                         acquisition_group=group, pixel_size_um=scale))
        paths[aid] = path

    inputs = receipt.get('inputs') or {}
    current = (session.get('sem') or {}).get('tiff') or {}
    original = inputs.get('sem_tiff') or {}
    if current.get('project_path') and current.get('sha256') != original.get('sha256'):
        issues.append({'status':'BSE_SESSION_RECEIPT_DIFFER','scope':'BSE records refer to different files'})
        add(current['project_path'],current.get('sha256'),'会话标记为电子图（待复核）','current_session_electron',
            (session.get('sem') or {}).get('bse_pixel_size_um'))
    if original.get('project_path'):
        add(original['project_path'],original.get('sha256'),'导入回执电子图','original_receipt_electron')
    for row in inputs.get('docx_images') or []:
        name = row.get('saved_as')
        if name and Path(name).name == name:
            add(root/'inputs/eds_report'/name,row.get('sha256'),row.get('visible_title') or name,'eds_report_display')
    qc_path = directory/'registration_qc.json'
    qc = json.loads(local_file(registry.root,root/'registration_qc.json').read_text(encoding='utf-8')) if qc_path.is_file() else {}
    return dict(project_id=project, source_run_id=SEM_RUN, status='READBACK_2D',
                session_sha256=sha256_file(session_path), receipt_sha256=sha256_file(receipt_path),
                sample_identity_status=(session.get('sample_identity') or {}).get('status'),
                registration_status=qc.get('status'), holdout=qc.get('holdout'),
                eds_raw_energy_calibration=((session.get('eds') or {}).get('raw_cube') or {}).get('energy_calibration'),
                eds_alignment_status=((session.get('eds') or {}).get('T_EDS_to_BSE') or {}).get('status'),
                quantitative_eds=False, three_dimensional_mineral_mapping=False, images=rows, issues=issues), paths


def save_observation(store, project, role, name, note, data, expected):
    """Store unlocated 2D evidence in a new project-owned, immutable result."""
    from PIL import Image

    registry = WorkflowRegistry(store, project)
    if role not in ('electron', 'eds_display'):
        raise ValueError('请选择电子图或 EDS 显示图')
    if (not isinstance(name,str) or not name or len(name)>255 or Path(name).name!=name
            or PureWindowsPath(name).name!=name or any(ord(c)<32 for c in name)):
        raise ValueError('图像文件名无效')
    if not isinstance(note,str) or not note.strip() or len(note)>2000:
        raise ValueError('请记录图像来源或归属的不确定之处')
    if not data or len(data)>UPLOAD_LIMIT or sha256(data).hexdigest()!=expected:
        raise ValueError('图像长度或 SHA256 校验失败')
    suffixes={'PNG':'.png','TIFF':'.tif','JPEG':'.jpg'}
    try:
        with Image.open(BytesIO(data),formats=tuple(suffixes)) as picture:
            width,height=picture.size
            if getattr(picture,'n_frames',1)!=1 or width*height>40_000_000:
                raise ValueError('请选择单幅且不超过 4000 万像素的图像')
            fmt=picture.format
            picture.load()
    except (OSError,Image.DecompressionBombError) as error:
        raise ValueError('无法读取 PNG、JPEG 或单页 TIFF 图像') from error
    run=store.create_run(registry.project_id,scenario_id=UPLOAD_SCENARIO,title='SEM / EDS 2D observation',
                         run_type='analysis',status='RUNNING',parameters={'received_sha256':expected,'role':role})['run_id']
    try:
        original=store.save_field(registry.project_id,run,'original'+suffixes[fmt],data)
        receipt=dict(status='DIAGNOSTIC_ONLY',scope='2D_DISPLAY_IMAGE_ONLY',
            role=role,original_filename=name,source_note=note.strip(),sample_identity_status='UNVERIFIED',
            format=fmt,dimensions_xy=[width,height],image_path=original['path'],received_sha256=expected,
            quantitative_eds=False,physical_section_validated=False,three_dimensional_mineral_mapping=False)
        store.save_diagnostic(registry.project_id,run,'observation.json',receipt)
        store.update_run(registry.project_id,run,status='COMPLETED',scientific_validation=False,
                         scientific_validity={'state':'DIAGNOSTIC_ONLY'})
    except Exception as error:
        store.update_run(registry.project_id,run,status='FAILED',error=str(error))
        raise
    return dict(project_id=registry.project_id,run_id=run,**receipt)


def catalogue(store, project):
    report, paths = _legacy_catalogue(store, project)
    registry = WorkflowRegistry(store, project)
    for entry in store.list_runs(project,verify_dependencies=False):
        if (entry.get('project_id')!=project or entry.get('scenario_id')!=UPLOAD_SCENARIO
                or entry.get('status')!='COMPLETED'):
            continue
        run=entry['run_id']
        try:
            rows={a['path']:a for a in registry.run(run)['artifacts']}
            _, record=registry.artifact(run,rows['diagnostics/observation.json']['artifact_id'])
            saved=json.loads(record.read_text(encoding='utf-8'))
            raw=rows[saved['image_path']]
            _, picture=registry.artifact(run,raw['artifact_id'])
            if raw['sha256']!=saved['received_sha256'] or saved['role'] not in ('electron','eds_display'):
                raise ValueError('观察图原始哈希或角色不一致')
        except (OSError,ValueError,KeyError,RuntimeError):
            report['issues'].append({'status':'SOURCE_VERIFICATION_FAILED','source_run_id':run})
            continue
        group=UPLOADED_ELECTRON if saved['role']=='electron' else 'eds_report_display'
        row=dict(artifact_id=raw['artifact_id'],path=picture.relative_to(registry.root).as_posix(),
                 sha256=raw['sha256'],label=saved['original_filename'],acquisition_group=group,
                 pixel_size_um=None,source_run_id=run,sample_identity_status='UNVERIFIED',
                 observation_note=saved['source_note'],dimensions_xy=saved['dimensions_xy'])
        report['images'].append(row)
        paths[row['artifact_id']]=picture
    if any('source_run_id' in row for row in report['images']):
        if report['status']=='NO_SEM_SESSION':
            report.update(status='READBACK_2D',sample_identity_status='UNVERIFIED',
                          session_sha256=None,receipt_sha256=None,quantitative_eds=False,
                          three_dimensional_mineral_mapping=False)
        report['issues'].append({'status':'UPLOADED_SAMPLE_ID_UNVERIFIED'})
    return report, paths


def provenance(report, *assets):
    uploaded=any('source_run_id' in asset for asset in assets)
    return dict(source_sample_identity='UNVERIFIED' if uploaded else report['sample_identity_status'],
                source_session_sha256=None if uploaded else report['session_sha256'],
                source_receipt_sha256=None if uploaded else report['receipt_sha256'])


def image(store, project, artifact):
    from io import BytesIO
    from PIL import Image

    _, paths = catalogue(store, project)
    if artifact not in paths:
        raise ValueError('请选择已核验的 SEM 图像')
    target = BytesIO()
    with Image.open(paths[artifact]) as source:
        source.convert('RGB').save(target,format='PNG')
    return target.getvalue()


def fit_landmarks(pairs, source_size, target_size):
    import numpy as np
    from sem_ct.geometry import apply_2d, fit_similarity_2d, target_errors

    if not isinstance(pairs,list) or len(pairs)<3:
        raise ValueError('至少需要 3 个非共线训练点')
    train, hold, ids, unique = [], [], set(), set()
    for row in pairs:
        if not isinstance(row,dict) or row.get('role') not in ('train','holdout'):
            raise ValueError('点对应包含 train 或 holdout 角色')
        object_id = row.get('object_id')
        if not isinstance(object_id,str) or not object_id.strip() or object_id in ids:
            raise ValueError('点对必须具有不同的对象标识')
        xyz = [np.asarray(row.get(key),dtype=float) for key in ('source_uv','target_uv')]
        for value, (width,height) in zip(xyz,(source_size,target_size)):
            if value.shape!=(2,) or not np.isfinite(value).all() or not (0<=value[0]<width and 0<=value[1]<height):
                raise ValueError('点坐标超出图像范围')
        coord_tuple = tuple(xyz[0]),tuple(xyz[1])
        if any((i,point) in unique for i,point in enumerate(coord_tuple)):
            raise ValueError('同一图像坐标无法作为独立点')
        unique.update(enumerate(coord_tuple))
        ids.add(object_id)
        (train if row['role']=='train' else hold).append(xyz)
    if len(train)<3:
        raise ValueError('至少需要 3 个训练点')
    src,dst = np.asarray(train).transpose(1,0,2)
    matrix = fit_similarity_2d(src,dst)
    train_residual = np.linalg.norm(apply_2d(matrix,src)-dst,axis=1)
    metrics = target_errors(matrix,*np.asarray(hold).transpose(1,0,2)) if hold else None
    thresholds = dict(training_min=8,holdout_min=3,median_px_max=1.,p95_px_max=2.)
    point_gate = len(train)>=8 and len(hold)>=3 and metrics['median_px']<=1. and metrics['p95_px']<=2.
    return matrix, dict(train_residual_px=train_residual.tolist(), holdout=metrics,
                        point_gate_passed=bool(point_gate), thresholds=thresholds,
                        landmark_counts={'training':len(train), 'holdout':len(hold)})


def fit_registration(store, project, payload):
    """Fit the existing 2D similarity model and save a new diagnostic run."""
    import numpy as np
    from PIL import Image
    from geochemistry.v200.structure import load_layer
    evidence, paths = catalogue(store,project)
    asset = next((row for row in evidence['images']
                  if row['artifact_id']==payload.get('artifact_id')
                  and row['acquisition_group'] in ELECTRON_GROUPS),None)
    if asset is None:
        raise ValueError('请选择独立的 SEM 电子图源')
    registry = WorkflowRegistry(store,project)
    axis, index = payload.get('axis'), payload.get('index')
    if axis not in ('z','y','x') or type(index) is not int:
        raise ValueError('请选择 CT 截面轴和整数索引')
    dim = 'zyx'.index(axis)
    if not 0<=index<registry.shape[dim]:
        raise ValueError('CT 截面索引超出导入数据范围')
    ct_ref, _ = load_layer(registry,'ct')
    with Image.open(paths[asset['artifact_id']]) as im:
        sem_wh = im.size
    ct_wh = tuple(n for i,n in enumerate(registry.shape) if i!=dim)[::-1]
    pairs = payload['landmarks']
    if not isinstance(pairs, list) or any(not isinstance(row, dict) for row in pairs):
        raise ValueError('点对必须为对象列表')
    generic_pairs = [dict(row, source_uv=row.get('sem_uv'), target_uv=row.get('ct_uv')) for row in pairs]
    matrix, metrics = fit_landmarks(generic_pairs, sem_wh, ct_wh)
    origin_run=asset.get('source_run_id',SEM_RUN)
    document = dict(status='DIAGNOSTIC_ONLY', scope='2D_SECTION_ONLY', source_run_id=origin_run,
                    source_sem=asset, source_ct=ct_ref, **provenance(evidence,asset),
                    axis=axis,index=index,coordinates=registry.coordinates(),sem_size_xy=sem_wh,ct_size_xy=ct_wh,
                    sem_to_ct_uv=matrix.tolist(),ct_to_sem_uv=np.linalg.inv(matrix).tolist(),
                    convention='zero-based pixel centers, u=column v=row',landmarks=pairs,
                    physical_section_validated=False,three_dimensional_mineral_mapping=False,**metrics)
    result = store.create_run(project,scenario_id='v200_sem_slice_fit',title='SEM–CT 2D section fit',
                              run_type='analysis',status='RUNNING',
                              input_hashes={asset['path']:asset['sha256'],ct_ref['path']:ct_ref['sha256']},
                              parameters=dict(source_run_id=origin_run,axis=axis,index=index,sem_artifact_id=asset['artifact_id']))
    run = result['run_id']
    try:
        store.save_diagnostic(project,run,'sem_slice_fit.json',document)
        store.update_run(project,run,status='COMPLETED',scientific_validation=False,scientific_validity={'state':'DIAGNOSTIC_ONLY'})
    except Exception as error:
        store.update_run(project,run,status='FAILED',error=str(error))
        raise
    return dict(run_id=run,**document)


def saved_fit(store, project, run):
    registry = WorkflowRegistry(store,project)
    trace = registry.run(run)
    if trace['scenario_id']!='v200_sem_slice_fit' or trace['status']!='COMPLETED':
        raise ValueError('请选择已保存的 SEM–CT 配准诊断')
    row = next(a for a in trace['artifacts'] if a['path']=='diagnostics/sem_slice_fit.json')
    _, file = registry.artifact(run,row['artifact_id'])
    return dict(run_id=run,**json.loads(file.read_text()))


def fit_eds(store, project, payload):
    """Save a provenance-bound display-image fit between two native pixel grids."""
    from io import BytesIO

    import numpy as np
    from PIL import Image

    evidence, paths = catalogue(store, project)
    assets = {row['artifact_id']: row for row in evidence['images']}
    source = assets.get(payload.get('source_artifact_id'))
    target = assets.get(payload.get('target_artifact_id'))
    if (source is None or source['acquisition_group'] != 'eds_report_display'
            or target is None or target['acquisition_group'] not in ELECTRON_GROUPS):
        raise ValueError('请选择一张 EDS 报告图和一张已核验的电子图')
    note = payload.get('acquisition_note')
    if not isinstance(note, str) or not note.strip() or len(note) > 2000:
        raise ValueError('请记录对应视场的依据或不确定之处（最多 2000 字符）')
    pairs = payload['landmarks']
    with Image.open(paths[source['artifact_id']]) as raw, Image.open(paths[target['artifact_id']]) as electron:
        matrix, metrics = fit_landmarks(pairs, raw.size, electron.size)
        inverse = np.linalg.inv(matrix)
        # Pillow transforms pixel corners. Convert the fitted centre-coordinate
        # inverse into corner coordinates before sampling the report raster.
        affine = inverse[:2].copy()
        affine[:, 2] += .5 - inverse[:2, :2] @ np.full(2, .5)
        aligned = raw.convert('RGBA').transform(
            electron.size, Image.Transform.AFFINE, affine.ravel(),
            resample=Image.Resampling.NEAREST, fillcolor=(0, 0, 0, 0))
        source_size, target_size = raw.size, electron.size
    png = BytesIO()
    aligned.save(png, format='PNG')
    origin_run=target.get('source_run_id',SEM_RUN)
    document = dict(
        status='DIAGNOSTIC_ONLY', scope='2D_DISPLAY_IMAGE_ONLY', source_run_id=origin_run,
        source_eds=source, target_electron=target, source_size_xy=source_size,
        target_size_xy=target_size, **provenance(evidence,source,target),
        acquisition_note=note.strip(), acquisition_geometry_verified=False,
        eds_to_electron_uv=matrix.tolist(), electron_to_eds_uv=inverse.tolist(),
        convention='zero-based pixel centers, u=column v=row', landmarks=pairs,
        quantitative_eds=False, three_dimensional_mineral_mapping=False, **metrics)
    run = store.create_run(
        project, scenario_id=EDS_SCENARIO, title='EDS report to electron image fit',
        run_type='analysis', status='RUNNING',
        input_hashes={row['path']: row['sha256'] for row in (source, target)},
        parameters=dict(source_run_id=origin_run, source_artifact_id=source['artifact_id'],
                        target_artifact_id=target['artifact_id']))['run_id']
    try:
        store.save_field(project, run, 'eds_aligned_display.png', png.getvalue(),
                         meta={'coordinates': 'target electron pixel grid', 'quantitative': False})
        store.save_diagnostic(project, run, 'eds_fit.json', document)
        store.update_run(project, run, status='COMPLETED', scientific_validation=False,
                         scientific_validity={'state': 'DIAGNOSTIC_ONLY'})
    except Exception as error:
        store.update_run(project, run, status='FAILED', error=str(error))
        raise
    return saved_eds(store, project, run)


def saved_eds(store, project, run):
    registry = WorkflowRegistry(store, project)
    trace = registry.run(run)
    if trace['scenario_id'] != EDS_SCENARIO or trace['status'] != 'COMPLETED':
        raise ValueError('请选择已保存的 EDS 二维配准运行')
    artifacts = {row['path']: row['artifact_id'] for row in trace['artifacts']}
    _, diagnostic = registry.artifact(run, artifacts['diagnostics/eds_fit.json'])
    alignment = artifacts['fields/eds_aligned_display.png']
    registry.artifact(run, alignment)
    return dict(run_id=run, alignment_artifact_id=alignment, **json.loads(diagnostic.read_text()))


def eds_preview(store, project, run):
    result = saved_eds(store, project, run)
    _, preview = WorkflowRegistry(store, project).artifact(run, result['alignment_artifact_id'])
    return preview.read_bytes()
