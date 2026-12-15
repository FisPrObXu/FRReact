"""Bind RC3 to project-owned, validated volumetric face flux and A labels."""
import math
import json
from pathlib import Path
import numpy as np
from solver_build_identity import digest

ROLE_BY_FLOW={10:'resolved_void',20:'high_flow_porous',30:'low_flow_porous',40:'inactive_solid'}
ROLE_NAMES=('inactive_solid','resolved_void','connected_porous','high_flow_porous','low_flow_porous','diffusion_only')


def classify_hydraulics(active,phi,raw_phi,flow,original,roi,*,diffusion_only=None,roles=None,saturation=None):
    shape=active.shape
    phi=np.asarray(phi,float).copy()
    flagged=np.zeros(shape,bool) if diffusion_only is None else np.asarray(diffusion_only)
    if flagged.shape!=shape or not np.isin(flagged,[0,1]).all():raise ValueError('invalid frozen diffusion-only mask')
    flagged=flagged.astype(bool)
    if np.any(flagged&(active|~roi)):raise ValueError('diffusion-only support overlaps flow or leaves A ROI')
    wet=active|flagged
    phi[flagged]=np.asarray(raw_phi,float)[flagged]
    if not np.all(np.isfinite(phi[wet])&(phi[wet]>0)&(phi[wet]<=1.)):raise ValueError('invalid wet porosity')
    phi[~wet]=0.
    tag=np.full(shape,'inactive_solid',dtype='U22')
    for k,name in ROLE_BY_FLOW.items():tag[active&(flow==k)]=name
    tag[flagged]='diffusion_only'
    if roles is not None:
        supplied=np.asarray(roles)
        if supplied.shape!=shape or not np.isin(supplied,ROLE_NAMES).all():raise ValueError('unknown frozen hydraulic role')
        tag=supplied.astype('U22')
    if not np.array_equal(np.isin(tag,ROLE_NAMES[1:5]),active) or not np.array_equal(tag=='diffusion_only',flagged):
        raise ValueError('frozen hydraulic roles disagree with transported supports')
    if np.any((tag=='resolved_void')&(phi!=1.)):raise ValueError('resolved void must have porosity one')
    sat=np.ones(shape) if saturation is None else np.asarray(saturation,float).copy()
    if sat.shape!=shape or not np.all(np.isfinite(sat[wet])&(sat[wet]>0)&(sat[wet]<=1.)):
        raise ValueError('invalid frozen water saturation')
    sat[~wet]=0.
    role=np.zeros(shape,np.uint8)
    for i,name in enumerate(ROLE_NAMES):role[tag==name]=i
    return np.stack((flow,original,roi,role,sat),axis=-1),phi,wet



def _checked(project, relative, expected):
    p=(project/relative).resolve()
    if project not in p.parents or not p.is_file() or digest(p)!=expected:
        raise ValueError(f'frozen source is missing, outside selected project, or changed: {relative}')
    return p


def read_verified_source(project, transport_dir):
    project=Path(project).resolve(); root=Path(transport_dir).resolve()
    if root.parent!=project/'results': raise ValueError('transport run must belong to this project')
    manifest=json.loads((root/'run_manifest.json').read_text())
    if manifest.get('project_id')!=project.name or manifest.get('status')!='COMPLETED':
        raise ValueError('invalid transport manifest')
    by_name={a['path']:a['sha256'] for a in manifest['artifacts']}
    def from_run(name): return _checked(project,root.relative_to(project)/name,by_name[name])
    audit=json.loads(from_run('diagnostics/transport_validation.json').read_text()); context=audit['source_context']
    if not all(audit['checks'].get(k) is True for k in ('correction','constant','tracer_conservation','time_refinement','analytic_diffusion')):
        raise ValueError('transport source must have passed G3–G5')
    raw_field=_checked(project,context['field'],context['field_sha256'])
    corrected=from_run('fields/transport_flux.npz')
    receipt=json.loads((project/'input/import_receipt.json').read_text())
    source_labels=_checked(project,Path(receipt['a_package_root'])/'arrays/hydraulic_domain_labels.uint8.raw',context['input_hydraulic_sha256'])
    source_roi=_checked(project,Path(receipt['a_package_root'])/'arrays/roi_mask.uint8.raw',context['input_roi_sha256'])
    bb=np.asarray(context['window_bbox_zyx'],int)
    shape=tuple(receipt['shape_zyx'])
    if bb.shape!=(3,2) or np.any(bb[:,0]<0) or np.any(bb[:,1]>shape) or np.any(bb[:,1]<=bb[:,0]):
        raise ValueError('invalid A window')
    sl=tuple(slice(a,b) for a,b in bb)
    original=np.memmap(source_labels,dtype=np.uint8,mode='r',shape=shape)[sl].copy()
    roi=np.memmap(source_roi,dtype=np.uint8,mode='r',shape=shape)[sl]!=0
    with np.load(corrected,allow_pickle=False) as d:
        active=d['active_mask'].astype(bool); phi=d['porosity']; spacing=d['spacing_xyz_m']; origin=d['origin_xyz_m']
        q=tuple(d['transport_volume_Q'+x] for x in 'xyz')
    with np.load(raw_field,allow_pickle=False) as d:
        key='origin_xyz_m' if 'origin_xyz_m' in d else 'origin_xyz'
        delta=(origin-d[key])/spacing
        offset=np.rint(delta).astype(int)[::-1]
        if not np.allclose(delta,offset[::-1],rtol=0,atol=1e-8) or np.any(offset<0):
            raise ValueError('precondition: common physical voxel grid')
        cells=tuple(slice(a,a+n) for a,n in zip(offset,active.shape))
        active_full=d['active_mask'];raw_active=active_full[cells].astype(bool)
        flow=d['labels'][cells] if 'labels' in d else np.where(raw_active,10,40)
        raw_phi=d['porosity'][cells] if 'porosity' in d else raw_active.astype(float)
        def frozen_field(key):
            if key not in d:return None
            values=d[key]
            if values.shape!=active_full.shape:raise ValueError(f'frozen field shape differs: {key}')
            return values[cells]
        extras={k:frozen_field(name) for k,name in [('diffusion_only','diffusion_only_mask'),('roles','hydraulic_roles'),('saturation','water_saturation')]}
    if not np.array_equal(active,raw_active) or not np.array_equal(phi[active],raw_phi[active]) or np.any(active & ~roi):
        raise ValueError('transport mask or porosity differs from frozen raw field/A window')
    codes,phi,wet=classify_hydraulics(active,phi,raw_phi,flow,original,roi,**extras)
    domain=np.full(active.shape,-1,np.int32); rows=[]
    hashes={'field_sha256':context['field_sha256'],'corrected_flux_sha256':by_name['fields/transport_flux.npz'],'A_labels_sha256':context['input_hydraulic_sha256']}
    source_run=Path(context['field']).parts[1]
    for i,key in enumerate(np.unique(codes.reshape(-1,codes.shape[-1]),axis=0)):
        take=np.all(codes==key,axis=-1)
        values=np.unique(phi[take & wet]); flags=np.unique(active[take])
        if len(flags)!=1:raise ValueError('mixed activity for a single label pair')
        ok=bool(flags[0]); domain[take]=i
        role=ROLE_NAMES[int(key[3])];chemistry_active=role!='inactive_solid'
        rows.append(dict(domain_id=i,source_label_ids={'A':int(key[1]),'flow':int(key[0]),'inside_A_roi':bool(key[2])},
            flow_role=role,porosity=float(values[0]) if len(values)==1 else (None if chemistry_active else 0.),
            porosity_kind='per_voxel' if len(values)>1 else 'constant',saturation=float(key[4]),
            flow_active=ok,diffusion_active=chemistry_active,source_run_id=source_run,source_hash=hashes,default_assemblage_id=None))
    return dict(domain=domain,records=rows,active=active,porosity=phi,spacing=spacing,origin=origin,faces=q,
                source_hashes=hashes,transport_run_id=root.name,source_run_id=source_run)



def _mapped_face_ledger(q, grid):
    """Check gross directed flow and exterior voxel identity before cancellation."""
    mapping=grid.fine_to_chem
    internal={}
    boundary={}
    for direction,ax in enumerate((2,1,0)):
        faces=np.moveaxis(q[direction],ax,0)
        ids=np.moveaxis(mapping,ax,0)
        left,right=ids[:-1],ids[1:]
        values=faces[1:-1]
        crossing=(left!=right)&(values!=0.)
        for a,b,value in zip(left[crossing],right[crossing],values[crossing],strict=True):
            edge=(a,b) if value>0 else (b,a)
            internal.setdefault(edge,[]).append(abs(float(value)))
        for index,sign,suffix in ((0,-1,'low'),(-1,1,'high')):
            for point in np.argwhere(faces[index]!=0.):
                ij=tuple(point)
                coord=tuple(np.insert(point,ax,0 if index==0 else mapping.shape[ax]-1))
                boundary[('xyz'[direction]+'_'+suffix,coord)]=(ids[index][ij],float(sign*faces[index][ij]))
    actual_internal={(a,b):x for a,b,x in zip(grid.internal_from,grid.internal_to,grid.internal_q_m3_s,strict=True)}
    actual_boundary={(face,tuple(coord)):(cell,x) for face,coord,cell,x in zip(
        grid.boundary_face,grid.boundary_fine_zyx,grid.boundary_cell,grid.boundary_outward_q_m3_s,strict=True)}
    expected_internal={edge:math.fsum(values) for edge,values in internal.items()}
    matches=expected_internal.keys()==actual_internal.keys() and len(actual_internal)==len(grid.internal_q_m3_s)
    largest=max((abs(expected_internal[k]-actual_internal[k]) for k in expected_internal.keys()&actual_internal.keys()),default=0.)
    ok=matches and all(np.isclose(x,actual_internal[k],rtol=1e-13,atol=0.) for k,x in expected_internal.items())
    return dict(directed_edges=len(expected_internal),max_abs_m3_s=float(largest),passed=bool(ok),
                exterior_voxels=len(boundary),exterior_voxels_exact=bool(boundary==actual_boundary and
                    len(actual_boundary)==len(grid.boundary_outward_q_m3_s)))



def _diffusion_ledger(source, grid, diffusivity_m2_s):
    mapping=grid.fine_to_chem
    enabled=np.zeros(mapping.shape,dtype=bool)
    for domain in source['records']:
        if domain['diffusion_active']:
            enabled|=source['domain']==domain['domain_id']
    d=np.broadcast_to(np.asarray(diffusivity_m2_s,dtype=float),mapping.shape)
    spacing=source['spacing']
    accum={}
    for axis,spacing_m in zip((2,1,0),spacing,strict=True):
        ids=np.moveaxis(mapping,axis,0)
        k=np.moveaxis(d,axis,0)
        mask=np.moveaxis(enabled,axis,0)
        edges=(ids[:-1]!=ids[1:])&mask[:-1]&mask[1:]&(k[:-1]>0)&(k[1:]>0)
        area=math.prod(spacing)/spacing_m
        for a,b,ka,kb in zip(ids[:-1][edges],ids[1:][edges],k[:-1][edges],k[1:][edges],strict=True):
            edge=tuple(sorted((a,b)))
            accum.setdefault(edge,[]).append(area/(spacing_m/2./ka+spacing_m/2./kb))
    expected={key:math.fsum(values) for key,values in accum.items()}
    found={tuple(ids):g for ids,g in zip(grid.diffusion_endpoints,grid.diffusion_m3_s,strict=True)}
    error=max((abs(expected[key]-found[key]) for key in expected.keys()&found.keys()),default=0.)
    passed=expected.keys()==found.keys() and len(found)==len(grid.diffusion_m3_s)
    passed=passed and all(abs(val-found[key])<=1e-13*val for key,val in expected.items())
    return dict(undirected_edges=len(expected),max_abs_m3_s=float(error),passed=bool(passed))


def grid_ledger(source, grid, *, fine_water_m3=None, diffusivity_m2_s=None):
    wet=source['active']; phi=source['porosity']; v=float(np.prod(source['spacing']))
    q=source['faces']
    net=np.diff(q[0],axis=2)+np.diff(q[1],axis=1)+np.diff(q[2],axis=0)
    independently_summed=grid.aggregate(net)
    got=np.zeros_like(grid.water_m3)
    np.add.at(got,grid.internal_from,grid.internal_q_m3_s); np.add.at(got,grid.internal_to,-grid.internal_q_m3_s)
    np.add.at(got,grid.boundary_cell,grid.boundary_outward_q_m3_s)
    if fine_water_m3 is not None:
        w=np.asarray(fine_water_m3,float)
        wet=grid.fine_to_chem>=0
        if w.shape!=wet.shape or np.any(w[~wet]!=0.) or np.any(~np.isfinite(w)) or np.any(w[wet]<=0.):
            raise ValueError('independent fine water inventory does not match active support')
    else:w=np.where(wet,phi*v,0.)
    before=float(w.sum())
    after=float(grid.water_m3.sum())
    mapped_water=np.bincount(grid.fine_to_chem[wet],weights=w[wet],minlength=len(grid.water_m3))
    water_error=float(abs(mapped_water-grid.water_m3).max())
    water_cells_ok=bool(np.allclose(mapped_water,grid.water_m3,rtol=1e-13,atol=0.))
    link_check=_mapped_face_ledger(q,grid)
    diffusion_check=None if diffusivity_m2_s is None else _diffusion_ledger(source,grid,diffusivity_m2_s)
    global_face={}
    for i,k in enumerate('xyz'):
        ax=2-i
        for idx,sign,tag in [(0,-1,'low'),(-1,1,'high')]:
            f=sign*np.take(q[i],idx,axis=ax); g=grid.boundary_outward_q_m3_s[grid.boundary_face==k+'_'+tag]
            global_face[k+'_'+tag]={direction:[float(np.maximum(s*f,0).sum()),float(np.maximum(s*g,0).sum())] for s,direction in [(-1,'inward'),(1,'outward')]}
    residual=float(abs(got-independently_summed).max())
    rate_scale=max(float(sum(abs(f).sum() for f in q)),1e-300)
    ok=bool((diffusion_check is None or diffusion_check['passed']) and water_cells_ok and link_check['passed'] and link_check['exterior_voxels_exact'] and
        np.isclose(before,after,rtol=1e-13,atol=0) and residual<=1e-13*rate_scale and
        all(np.isclose(a,b,rtol=1e-13,atol=0) for faces in global_face.values() for a,b in faces.values()))
    return dict(fine_active=int(wet.sum()),chemistry_cells=len(grid.water_m3),water_m3_before=before,water_m3_after=after,
                water_cell_max_abs_m3=water_error,water_cells_passed=water_cells_ok,directed_face_check=link_check,diffusion_check=diffusion_check,
                coarsened_face_ledger_residual_m3_s=residual,coarsened_cell_net_max_m3_s=float(abs(got).max()),boundary=global_face,passed=ok)
