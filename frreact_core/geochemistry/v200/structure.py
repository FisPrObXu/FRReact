"""Imported CT slices and reproducible ROI extraction without changing A data."""
import json
import math
from pathlib import Path

import numpy as np

from project_results.workflow import WorkflowRegistry
from project_results.label_layers import MAX_JS_INTEGER, json_label, label_path

IMPORTED_ROI='v200_imported_roi'
SPATIAL_ROI='v200_spatial_roi'
ROI_SCENARIOS={IMPORTED_ROI,SPATIAL_ROI}
BASELINE_STRUCTURE='imported_structure_baseline'
BASELINE_LEDGER='diagnostics/basic_structure.json'
LOCAL_STRUCTURE='v200_roi_structure'
LOCAL_LEDGER='diagnostics/roi_structure.json'
LOCAL_PROFILE='tables/roi_porosity_profile.csv'
LOCAL_INTERFACE='tables/roi_interface_faces.csv'

LAYERS={
    'ct':'arrays/roi_gray.uint16.raw',
    'roi':'arrays/roi_mask.uint8.raw',
    'hydraulic':'arrays/hydraulic_domain_labels.uint8.raw',
    'phase':'arrays/rock_phase_labels.uint8.raw',
    'pore_candidate':'arrays/pore_candidate.uint8.raw',
}
DTYPES={'uint8':'u1','uint16':'<u2','uint32':'<u4','uint64':'<u8'}


def _layer_name(layer, members):
    name = LAYERS[layer]
    if layer in ('phase','hydraulic'):
        return label_path(members, Path(name).name.split('.')[0])
    return name


def load_layer(registry,layer):
    inputs=registry.inputs()
    if layer not in LAYERS:
        raise ValueError('unknown imported layer')
    name=_layer_name(layer,{r['name'] for r in inputs})
    row=next((r for r in inputs if r['name']==name),None)
    if row is None:raise ValueError('layer was not included in the A receipt')
    verified,path=registry.input(row['artifact_id'])
    dtype=np.dtype(DTYPES[verified['dtype']])
    if path.stat().st_size!=math.prod(registry.shape)*dtype.itemsize:
        raise ValueError('array length does not match the A-package dimensions')
    return verified,np.memmap(path,dtype=dtype,mode='r',shape=registry.shape)


def slice_data(registry,layer,axis,index):
    dim='zyx'.index(axis) if len(axis)==1 and axis in 'zyx' else -1
    if not 0<=dim<3 or not 0<=index<registry.shape[dim]:
        raise ValueError('out-of-range slice')
    input_ref,data=load_layer(registry,layer)
    plane=np.take(data,index,axis=dim)
    counts,edges=np.histogram(plane,bins=32) if layer=='ct' else (None,None)
    values=plane.tolist()
    if plane.dtype.itemsize==8 and int(plane.max())>MAX_JS_INTEGER:
        values=[[json_label(code) for code in row] for row in values]
    return dict(project_id=registry.project_id,source=input_ref,axis=axis,index=index,layer=layer,
                coordinates=registry.coordinates(),values=values,
                histogram=None if counts is None else dict(counts=counts.tolist(),edges=edges.tolist()))


def roi_bounds(shape,bounds):
    if (not isinstance(bounds,list) or len(bounds)!=3 or any(not isinstance(p,list) or len(p)!=2 or
            any(type(x) is not int for x in p) or not 0<=p[0]<p[1]<=n for p,n in zip(bounds,shape))):
        raise ValueError('expected three half-open [start, end) ZYX bounds inside the imported volume')
    return bounds


def export_roi(store,project_id,bounds,*,name=None,definition_snapshot=None):
    registry=WorkflowRegistry(store,project_id)
    bounds=roi_bounds(registry.shape,bounds)
    definition={'definition_snapshot':definition_snapshot} if definition_snapshot is not None else {}
    windows=tuple(slice(lo,hi) for lo,hi in bounds)
    files={}
    arrays={}
    members={r['name'] for r in registry.inputs()}
    for layer in ('ct','roi','hydraulic','phase','pore_candidate'):
        if _layer_name(layer,members) not in members:continue
        ref,mem=load_layer(registry,layer)
        files[layer]=ref
        arrays[layer]=np.asarray(mem[windows])
    if not {'ct','roi'}<=arrays.keys():
        raise ValueError('ROI extraction requires both CT gray and the original ROI mask')
    coords=registry.coordinates()
    # The physical crop origin follows the recorded transform. Preserve the
    # evidence status of a supplied but unverified direction matrix.
    shift=np.array([p[0] for p in bounds[::-1]])*coords['spacing']
    parent_origin=list(coords['origin'])
    direction=coords['direction']
    crop_origin=(np.asarray(parent_origin)+np.asarray(direction)@shift).tolist() if direction is not None else None
    doc=store.create_run(project_id,scenario_id=IMPORTED_ROI,title=name or 'Imported CT ROI extraction',run_type='analysis',
                         status='RUNNING',input_hashes={v['path']:v['sha256'] for v in files.values()},
                         parameters={'bounds_zyx':bounds,'source_package_id':registry.package,**definition})
    run=doc['run_id']
    try:
        store.save_field(project_id,run,'roi.npz',arrays)
        store.save_diagnostic(project_id,run,'roi_geometry.json',dict(
            coordinates=coords|dict(shape_zyx=[hi-lo for lo,hi in bounds],origin=crop_origin),
            parent_origin=parent_origin,bounds_zyx=bounds,source_inputs=files,
            interpretation='Cropped verbatim from imported arrays; attenuation, hydraulic labels and mineral identity retain separate semantics.'))
        return store.update_run(project_id,run,status='COMPLETED',scientific_validation=False)
    except Exception as error:
        store.update_run(project_id,run,status='FAILED',error=str(error))
        raise

def structural_baseline(store,project_id,*,name=None):
    from tools.v190.basic_analysis import analyze
    registry=WorkflowRegistry(store,project_id)
    working=(registry.root/registry.receipt['a_package_root']).resolve()
    if not working.is_relative_to((registry.root/'input/A_package').resolve()):
        raise ValueError('imported package root is outside the project')
    members={r['name'] for r in registry.inputs()}
    for layer in ('roi','hydraulic','pore_candidate'):
        name=_layer_name(layer,members)
        if name not in members:
            continue
        ref,_=load_layer(registry,layer)
        if (registry.root/Path(ref['path'])).resolve()!=(working/name).resolve():
            raise ValueError('the numeric input does not match the registered A source')
    return analyze(project_id,store=store,name=name)


def read_structural_baseline(registry, run):
    trace = registry.run(run)
    if (trace['scenario_id'], trace['status']) != (BASELINE_STRUCTURE, 'COMPLETED'):
        raise ValueError('请选择已完成的原始 ROI 分析')
    entries = {row['path']: row for row in trace['artifacts']}
    record = entries.get(BASELINE_LEDGER)
    if record is None:
        raise ValueError('原始 ROI 分析缺少已登记的统计结果')
    _, path = registry.artifact(run, record['artifact_id'])
    result = json.loads(path.read_text(encoding='utf-8'))
    if (result['project_id'], result['run_id']) != (registry.project_id, run):
        raise ValueError('原始 ROI 分析的项目或运行与清单不一致')
    for name, digest in result['input_hashes'].items():
        source = registry.lineage(run, name)
        if source['state'] != 'MATCH' or digest != source['sha256']:
            raise ValueError('原始 ROI 分析的输入与归档不一致')
    paths = (BASELINE_LEDGER, 'tables/basic_blocks.csv', 'tables/domain_counts.csv', 'analysis/result.md')
    return result | {'display_name': trace['display_name'], 'artifacts': [entries[name] for name in paths if name in entries]}


def selected_class_mask(registry, source_run, valid, segmentation_run, classes):
    from geochemistry.v200.simulation import registered_input

    trace = registry.run(segmentation_run)
    if (trace['scenario_id'], trace['status'], trace['source_run_id']) != (
            'v200_ct_segmentation', 'COMPLETED', source_run):
        raise ValueError('请选择从当前 ROI 生成的已保存分割')
    field_ref, field = registered_input(registry, segmentation_run, 'fields/segmentation.npz')
    ledger_ref, ledger = registered_input(registry, segmentation_run, 'diagnostics/segmentation.json')
    report = json.loads(ledger.read_text(encoding='utf-8'))
    if (not isinstance(classes, list) or not classes
            or any(type(k) is not int or not 1 <= k <= report['classes'] for k in classes)):
        raise ValueError('请选择有效的分割类别编号')
    if report['source_run_id'] != source_run:
        raise ValueError('分割诊断与来源 ROI 不一致')
    with np.load(field, allow_pickle=False) as arrays:
        labels = arrays['attenuation_class']
    if (labels.shape != valid.shape or labels.dtype.kind != 'u' or np.any(labels[~valid])
            or not np.all((1 <= labels[valid]) & (labels[valid] <= report['classes']))):
        raise ValueError('分割标签与 ROI 有效掩膜不一致')
    classes = sorted(set(classes))
    selection = dict(segmentation_run_id=segmentation_run, selected_classes=classes)
    return np.isin(labels, classes), selection, (field_ref, ledger_ref), trace['manifest_sha256']


def voxel_interface_faces(valid,selected,spacing_xyz):
    """Count adjacent voxel faces on the ROI's nominal orthogonal grid."""
    spacing=np.asarray(spacing_xyz,dtype=float)
    if (valid.ndim!=3 or not valid.size or selected.shape!=valid.shape or valid.dtype!=bool or selected.dtype!=bool
            or spacing.shape!=(3,) or np.any(~np.isfinite(spacing)|(spacing<=0.))
            or np.any(selected & ~valid)):
        raise ValueError('invalid interface mask or voxel spacing')
    rows=[]
    spacing_zyx=spacing[::-1]
    for dim,axis in enumerate('zyx'):
        low=[slice(None)]*3
        high=low.copy()
        low[dim],high[dim]=slice(None,-1),slice(1,None)
        a,b=selected[tuple(low)],selected[tuple(high)]
        left,right=valid[tuple(low)],valid[tuple(high)]
        transition=a^b
        contact=int(np.count_nonzero(transition & left & right))
        masked=int(np.count_nonzero((a & ~right) | (b & ~left)))
        crop=int(np.count_nonzero(np.take(selected,0,axis=dim))+
                 np.count_nonzero(np.take(selected,-1,axis=dim)))
        area=float(np.prod(spacing_zyx[np.arange(3)!=dim]))
        if not math.isfinite(area) or area<=0.:
            raise ValueError('voxel face area cannot be represented')
        rows.append(dict(axis=axis,face_area_m2=area,internal_contact_faces=contact,
            excluded_roi_faces=masked,crop_border_faces=crop,
            internal_contact_area_m2=contact*area,excluded_roi_area_m2=masked*area,
            crop_border_area_m2=crop*area))
    return rows


def analyze_roi(store, project_id, source_run, *, segmentation_run=None, classes=None, definition_snapshot=None):
    """Calculate digital topology on a saved rectangular or spatial ROI."""
    from geochemistry.v200.segmentation import reopen_roi
    from tools.v190.basic_analysis import components_and_spans

    archive, frame, refs = reopen_roi(store, project_id, source_run)
    with np.load(archive, allow_pickle=False) as data:
        valid = data['roi'] != 0
        if segmentation_run:
            mode = 'SELECTED_ATTENUATION_CLASSES'
            pore = None
        elif 'hydraulic' in data:
            mode = 'A_RESOLVED_VOID'
            pore = data['hydraulic'] == 1
        elif 'pore_candidate' in data:
            mode = 'A_PORE_CANDIDATE'
            pore = data['pore_candidate'] != 0
        else:
            raise ValueError('来源 ROI 缺少水力标签和孔隙候选掩膜')
    if tuple(frame['shape_zyx']) != valid.shape or not valid.any():
        raise ValueError('来源 ROI 的体素范围无效')
    selection = {}
    added_refs = ()
    inputs = {f"results/{source_run}/{row['path']}": row['sha256'] for row in refs}
    if segmentation_run:
        registry = WorkflowRegistry(store, project_id)
        pore, selection, added_refs, sha = selected_class_mask(
            registry, source_run, valid, segmentation_run, classes)
        inputs.update({f"results/{segmentation_run}/{row['path']}":row['sha256'] for row in added_refs})
        inputs[f'results/{segmentation_run}/run_manifest.json'] = sha
    elif classes is not None:
        raise ValueError('选择灰度类别前需要指定分割运行')
    if pore.shape != valid.shape:
        raise ValueError('来源掩膜的体素范围无效')
    pore &= valid
    faces = []
    profiles = []
    for dim, axis in enumerate('zyx'):
        transverse = tuple(i for i in range(3) if i != dim)
        valid_count = valid.sum(axis=transverse)
        pore_count = pore.sum(axis=transverse)
        occupied = np.flatnonzero(valid_count)
        faces.append((int(occupied[0]), int(occupied[-1])))
        for index, (support, count) in enumerate(zip(valid_count, pore_count, strict=True)):
            profiles.append(dict(axis=axis, local_index=index,
                                 local_distance_m=index*frame['spacing'][2-dim],
                                 valid_voxels=int(support), pore_voxels=int(count),
                                 porosity=float(count/support) if support else None))
    definition={'definition_snapshot':definition_snapshot} if definition_snapshot is not None else {}
    title=definition_snapshot['definition']['name'] if definition_snapshot else 'ROI porosity and connectivity'
    rid = store.create_run(project_id, scenario_id=LOCAL_STRUCTURE, title=title,
                           status='RUNNING', parameters={'source_run_id': source_run, 'mask_basis': mode, **selection, **definition},
                           input_hashes=inputs)['run_id']
    try:
        connectivity = {}
        for rank, name in enumerate(('6', '18', '26'), start=1):
            components, connectivity[name] = components_and_spans(pore, rank, faces)
            if rank == 1:
                store.save_field(project_id, rid, 'roi_components_6.npz',
                                 {'valid_mask': valid, 'pore_mask': pore, 'components_6': components})
        size, count = int(valid.sum()), int(pore.sum())
        report = dict(project_id=project_id, run_id=rid, source_run_id=source_run, coordinates=frame,
                      sources=refs, mask_basis=mode, valid_voxels=size, pore_voxels=count, porosity=count/size,
                      spanning_planes_zyx=faces, connectivity=connectivity,
                      scientific_scope='Digital mask topology across distinct outer occupied voxel planes of the ROI.')
        if selection:
            report.update(selection, segmentation_artifacts=added_refs,
                          scientific_scope='Digital topology of selected CT attenuation classes inside the ROI.')
        interfaces=voxel_interface_faces(valid,pore,frame['spacing'])
        report['voxel_interfaces']=dict(method='orthogonal_grid_face_count_v1',rows=interfaces,
            area_m2={key:math.fsum(row[key+'_area_m2'] for row in interfaces)
                     for key in ('internal_contact','excluded_roi','crop_border')},
            scope='Digital selected-mask geometry at the registered voxel spacing; no mineral identity or reactive surface area inferred.')
        store.save_table(project_id, rid, Path(LOCAL_PROFILE).name, profiles)
        store.save_table(project_id, rid, Path(LOCAL_INTERFACE).name, interfaces)
        store.save_diagnostic(project_id, rid, Path(LOCAL_LEDGER).name, report)
        store.update_run(project_id, rid, status='COMPLETED', scientific_validation=False,
                         scientific_validity={'state': 'DIGITAL_STRUCTURE', 'mask_basis': mode})
        return report
    except (ValueError, OSError, RuntimeError) as error:
        store.update_run(project_id, rid, status='FAILED', error=str(error))
        raise


def read_roi_analysis(store, project_id, run):
    from geochemistry.v200.simulation import registered_input

    registry = WorkflowRegistry(store, project_id)
    trace = registry.run(run)
    if trace['scenario_id'] != LOCAL_STRUCTURE or trace['status'] != 'COMPLETED':
        raise ValueError('请选择已完成的 ROI 结构统计')
    _, ledger = registered_input(registry, run, LOCAL_LEDGER)
    return json.loads(ledger.read_text(encoding='utf-8'))
