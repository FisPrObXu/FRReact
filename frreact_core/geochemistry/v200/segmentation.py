"""Saved attenuation classifications and coordinate-bound VTK image data."""
import json
import time

import numpy as np

from geochemistry.v200.simulation import registered_input
from geochemistry.v200.structure import ROI_SCENARIOS
from project_results.workflow import WorkflowRegistry


def reopen_roi(store, project, run):
    registry=WorkflowRegistry(store,project)
    trace=registry.run(run)
    if trace['scenario_id'] not in ROI_SCENARIOS or trace['status']!='COMPLETED':
        raise ValueError('请选择已完成的 ROI 导出')
    arrays,p=registered_input(registry,run,'fields/roi.npz')
    coords,q=registered_input(registry,run,'diagnostics/roi_geometry.json')
    doc=json.loads(q.read_text())
    return p,doc['coordinates'],(arrays,coords)


def classify(gray, mask, method, thresholds, classes, backend="cpu"):
    gray=np.asarray(gray)
    mask=np.asarray(mask,dtype=bool)
    if gray.ndim!=3 or gray.shape!=mask.shape or not mask.any() or gray.dtype.kind!='u':
        raise ValueError('CT and nonempty valid ROI mask require matching 3D unsigned arrays')
    valid=gray[mask]
    if method=='multi_otsu':
        from skimage.filters import threshold_multiotsu
        if type(classes) is not int or not 2<=classes<=4:
            raise ValueError('多阈值 Otsu 支持 2–4 类')
        # Retain exact digital values when the observed range is already
        # small; otherwise one shared histogram of 256 equal intensity bins.
        lo,hi=int(valid.min()),int(valid.max())
        bins=min(256,hi-lo+1)
        if bins<classes:
            raise ValueError('有效 ROI 的灰度层次少于请求的类别数')
        counts,edges=np.histogram(valid,bins=bins,range=(lo-.5,hi+.5))
        centers=(edges[:-1]+edges[1:])/2
        cuts=threshold_multiotsu(classes=classes,hist=(counts,centers))
        # A threshold represents the upper edge of the selected histogram
        # bin, keeping the optimization and voxel classification consistent.
        thresholds=edges[np.searchsorted(centers,cuts)+1]
        details={'classes':classes,'histogram_counts':counts.tolist(),'histogram_edges':edges.tolist()}
    elif method=='manual':
        if not isinstance(thresholds,list) or not 1<=len(thresholds)<=7 or any(type(x) not in (int,float) for x in thresholds):
            raise ValueError('请输入 1–7 个严格递增的数值阈值')
        thresholds=np.asarray(thresholds,dtype=float)
        details={'classes':len(thresholds)+1}
    else:
        raise ValueError('选择手动阈值或多阈值 Otsu')
    if not np.all(np.isfinite(thresholds)) or not np.all(np.diff(thresholds)>0):
        raise ValueError('阈值必须有限且严格递增')
    start=time.perf_counter()
    processor={}
    if backend=='cpu':
        labels=np.zeros(gray.shape,dtype=np.uint8)
        labels[mask]=np.searchsorted(thresholds,valid,side='right')+1
    elif backend=='cuda':
        from geochemistry.v200.cuda_classification import classify_cuda
        labels,processor=classify_cuda(gray,mask,thresholds)
    else:
        raise ValueError('选择 CPU 或 CUDA 后端')
    elapsed=time.perf_counter()-start
    return labels,details|{'method':method,'thresholds':thresholds.tolist(),'backend':backend,
                           'classification_s':elapsed,'processor':processor,'threshold_estimation_backend':'cpu' if method=='multi_otsu' else None,
                           'class_counts':np.bincount(labels.ravel(),minlength=details['classes']+1).tolist(),
                           'threshold_convention':'[lower, upper); 0 is outside the valid ROI',
                           'meaning':'CT attenuation class candidates'}


def preprocess(gray, mask, spacing_xyz_m, sigma_um, backend="cpu"):
    """Filter valid attenuation values with a Gaussian in physical coordinates."""
    if type(sigma_um) not in (int, float) or not np.isfinite(sigma_um) or sigma_um < 0:
        raise ValueError('高斯尺度必须是有限的非负数')
    if backend not in ('cpu', 'cuda'):
        raise ValueError('选择 CPU 或 CUDA 高斯预处理')
    if sigma_um == 0:
        return gray, {'method': 'none', 'sigma_um': 0, 'requested_backend': backend}
    from scipy import __version__
    from scipy.ndimage import gaussian_filter

    spacing = np.asarray(spacing_xyz_m, dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('高斯预处理需要有效的 XYZ 体素间距')
    sigma = (sigma_um * 1e-6) / spacing[::-1]
    if not np.isfinite(sigma).all():
        raise ValueError('高斯尺度超出体素坐标的表示范围')
    valid = np.asarray(mask, dtype=bool)
    # Larger offsets have no footprint within this ROI bounding box. The
    # Gaussian normalization constants cancel in the ratio of convolutions.
    radius = tuple(int(min(float(v)*4+.5, n-1)) for v,n in zip(sigma, gray.shape, strict=True))
    kwargs = dict(sigma=sigma, radius=radius, mode='constant', cval=0)
    start = time.perf_counter()
    def cpu_mean():
        numerator = gaussian_filter(np.where(valid, gray, 0).astype(np.float64), **kwargs)
        denominator = gaussian_filter(valid.astype(np.float64), **kwargs)
        return numerator[valid] / denominator[valid]

    processor = {}
    tie_count = 0
    if backend == 'cuda':
        from geochemistry.v200.cuda_classification import gaussian_masked_cuda
        mean, processor = gaussian_masked_cuda(gray, valid, sigma, radius)
        # Positive products and additions bound the accumulation error by
        # the number of taps. Use the reference rounding at uncertain halves.
        terms = sum(2 * r + 1 for r in radius)
        tie_margin = 16 * np.finfo(np.float64).eps * (terms + 1) * max(1, int(gray[valid].max()))
        ties = np.abs(mean - np.floor(mean) - 0.5) <= tie_margin
        tie_count = int(ties.sum())
        if tie_count:
            mean[ties] = cpu_mean()[ties]
    else:
        mean = cpu_mean()
    filtered = np.zeros_like(gray)
    filtered[valid] = np.rint(mean).astype(gray.dtype)
    return filtered, dict(method='gaussian_mask_normalized', sigma_um=sigma_um,
                          sigma_voxels_zyx=sigma.tolist(), kernel_radius_zyx=list(radius),
                          backend=backend, scipy_version=__version__, processor=processor,
                          rounding_ties_resolved_on_cpu=tie_count,
                          elapsed_s=time.perf_counter()-start,
                          rounding='round to nearest integer, ties to even; zero outside ROI')


def save_vti(path, arrays, coordinates):
    import pyvista as pv
    direction=np.asarray(coordinates['direction'],dtype=float)
    origin=np.asarray(coordinates['origin'],dtype=float)
    if (direction.shape!=(3,3) or not np.allclose(direction.T@direction,np.eye(3),atol=1e-8,rtol=0)
            or origin.shape!=(3,) or not np.isfinite(origin).all()):
        raise ValueError('需要有效的物理原点及正交方向矩阵')
    shape=tuple(coordinates['shape_zyx'])
    image=pv.ImageData(dimensions=shape[::-1],spacing=coordinates['spacing'],origin=origin,direction_matrix=direction)
    for key,value in arrays.items():
        if value.shape!=shape:
            raise ValueError('VTK scalar dimensions do not match the ROI')
        image.point_data[key]=np.asarray(value).ravel()
    image.save(path)


def run(store,project,source,method,thresholds,classes,backend="cpu",*,sigma_um=0,preprocessing_backend="cpu",definition_snapshot=None):
    path,coords,refs=reopen_roi(store,project,source)
    with np.load(path,allow_pickle=False) as f:
        gray=f['ct'];mask=f['roi']
    filtered, preprocessing = preprocess(gray, mask, coords['spacing'], sigma_um, preprocessing_backend)
    labels,params=classify(filtered,mask,method,thresholds,classes,backend)
    params['preprocessing'] = preprocessing
    trace = WorkflowRegistry(store,project).run(source)
    inputs = {f"results/{source}/{row['path']}":row['sha256'] for row in refs}
    inputs['source_manifest'] = trace['manifest_sha256']
    definition={'definition_snapshot':definition_snapshot} if definition_snapshot is not None else {}
    title=definition_snapshot['definition']['name'] if definition_snapshot else 'CT attenuation segmentation'
    m=store.create_run(project,title=title,run_type='analysis',scenario_id='v200_ct_segmentation',
                      status='RUNNING',input_hashes=inputs,
                      parameters={'source_run_id':source,'method':method,'thresholds':params['thresholds'],
                                  'classes':params['classes'],'backend':backend,'gaussian_sigma_um':sigma_um,
                                  'preprocessing_backend':preprocessing_backend,**definition})
    rid=m['run_id']
    try:
        root=store.run_dir(project,rid)
        derived = {'attenuation_class':labels}
        if sigma_um > 0:
            derived['ct_filtered_gray'] = filtered
        store.save_field(project,rid,'segmentation.npz',derived)
        params['vtk_status']='BLOCKED_UNKNOWN_FRAME'
        if coords.get('origin') is not None and coords.get('direction') is not None:
            out=root/'fields/segmentation.vti'
            save_vti(out,{'ct_gray':gray,'roi_valid':(mask!=0).astype(np.uint8),**derived},coords)
            store._record(project,rid,'fields',out,'vtk_attenuation_classes')
            params['vtk_status']='EXPORTED'
        store.save_diagnostic(project,rid,'segmentation.json',params|{'coordinates':coords,'source_run_id':source})
        store.update_run(project,rid,status='COMPLETED',scientific_validation=False,
                         scientific_validity={'state':'STRUCTURAL_CLASSIFICATION'})
        return dict(run_id=rid,**params)
    except Exception as exc:
        store.update_run(project,rid,status='FAILED',error=str(exc),scientific_validation=False)
        raise


def roi_slice(store, project, run_id, layer, axis, index):
    """Read a registered ROI plane at native resolution."""
    path, frame, references = reopen_roi(store, project, run_id)
    key = {'ct':'ct', 'roi':'roi', 'phase':'phase', 'hydraulic':'hydraulic',
           'pore_candidate':'pore_candidate'}.get(layer)
    if axis not in ('x','y','z') or key is None:
        raise ValueError('请选择有效的轴和图层')
    dim = 'zyx'.index(axis)
    with np.load(path, allow_pickle=False) as data:
        if key not in data:
            raise ValueError('该 ROI 未登记所选图层')
        field = data[key]
        if list(field.shape) != frame['shape_zyx'] or not 0 <= index < field.shape[dim]:
            raise ValueError('索引超出 ROI 或图层坐标不一致')
        values = np.take(field, index, axis=dim).tolist()
    return {'project_id':project, 'axis':axis, 'index':index, 'layer':layer,
            'coordinates':frame, 'source':references[0], 'values':values}
