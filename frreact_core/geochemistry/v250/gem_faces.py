"""Signed internal Darcy rates at a saved CT state, excluding pressure-storage exchange."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import numpy as np
from .directed_faces import FACE_FIELDS
from .gem_system import require,fingerprint
from .ct_verification_store import hashfile,load


def internal(arrays,shape,hydraulic,*,exact):
    digest=sha256()
    inner=[]
    for i,name in enumerate(FACE_FIELDS):
        q=arrays[name]
        require(q.shape==tuple(n-int(j==i) for j,n in enumerate(shape)) and np.isfinite(q).all(),
                '面流量维度或数值异常 '+name)
        digest.update(np.ascontiguousarray(q,dtype='<f8').tobytes())
        inner.append(q)
    if exact:
        require(digest.hexdigest()==hydraulic['face_array_sha256'],'面流量与已接受的压力解不符')
    return inner


def validate(arrays,shape,hydraulic,*,exact):
    from .campaign_results import full_faces
    inner=internal(arrays,shape,hydraulic,exact=exact)
    full=full_faces(inner,2)
    rate=hydraulic['inflow_m3_s']
    require(rate>0 and np.allclose(full[2].sum((0,1)),rate,rtol=1.e-8,atol=0)
            and np.max(abs(sum(np.diff(q,axis=i) for i,q in enumerate(full))))<1.e-8*rate,
            '指定流量与逐面水量不符')
    return full


def save(path,faces,shape):
    """Called after the final feedback solve at A0 or a scheduled boundary only."""
    hydraulic=load(path/'feedback.json')['after']
    arrays={k:faces[k] for k in FACE_FIELDS}
    internal(arrays,shape,hydraulic,exact=True)
    np.savez_compressed(path/'darcy.npz',**arrays)


def read(cp):
    """Use retained rates when available. Otherwise re-solve one snapshot in isolation."""
    from .gem_conditions import at_point,point_at
    from .campaign_results import cell_velocity
    root=cp.directory.parents[1]
    req=load(root/(root.name+'.json'))
    model=cp.manifest['metadata']['model']
    clock=cp.manifest['clock_s']
    require(fingerprint(req)==root.name and model==dict(req['plan']['model'],request=root.name),
            '检查点不属于当前模型')
    point=point_at(req['schedule'],clock)
    plan=at_point(req['plan'],point)
    geometry=plan['physical']['grid']
    shape=tuple(model['shape_zyx'])
    require(geometry['hydraulic']['axis']=='x' and geometry['native_coordinates']['length_unit']=='m'
            and tuple(cp.manifest['shape_zyx'])==shape,'未知坐标或流向')
    h=np.array(geometry['native_coordinates']['spacing'])*geometry['factor']
    info=json.loads(cp.read_artifact('feedback.json'))
    require(info['chemical_time_s']==clock and info['solid_phases']==model['phases'],'阶段反馈与模型不符')
    hydraulic=info['after']
    exact='darcy.npz' in cp.manifest['artifacts']
    error=0.
    if exact:
        with np.load(BytesIO(cp.read_artifact('darcy.npz'))) as z:
            full=validate(z,shape,hydraulic,exact=True)
    else:
        from .gem_production import Grid
        from .class_hydraulics import ClassFlow
        for k in ('labels','grid'):
            ref=plan['inputs'][k]
            require(hashfile(Path(ref['path']))==ref['sha256'],'原始 CT 输入已改变 '+k)
        grid=Grid(plan,point)
        grid.prepare_hydraulics()
        with np.load(BytesIO(cp.read_artifact('trial.npz'))) as z:
            require(z['phase'].tolist()==model['phases'],'固相顺序已改变')
            solid=replace(grid.reference,stock=z['solid_mol'])
            require(np.array_equal(solid.pore(),z['pore_m3']),'孔容与库存不符')
            throat=z['throat_mol']
        body=grid.placement.body(solid,throat)
        flow=ClassFlow(grid.data['source'],grid.inp['grid'],body,grid.inp['config']['hydraulics'])
        g=grid.placement.conductance(flow,throat)
        _,q,_,report,_,banks=flow.update(body.pore().sum(1),False,face_conductance=g)
        error=abs(report['effective_K_m2']/hydraulic['effective_K_m2']-1)
        require(q>0 and error<1.e-8,'静态重建的渗透率与端点不符')
        factor=hydraulic['inflow_m3_s']/q
        full=validate({k:v*factor for k,v in zip(FACE_FIELDS,banks[0],strict=True)},shape,hydraulic,exact=False)
    velocity=cell_velocity(full,h[::-1])
    require(np.isfinite(velocity).all(),'达西速度未定义')
    return dict(full=full,velocity=velocity,spacing=h,exact=exact,relative_K_error=error,
                Q=hydraulic['inflow_m3_s'],K=hydraulic['effective_K_m2'],sample=model['sample'],
                clock=clock,checkpoint=cp.manifest['id'],request=root.name)
