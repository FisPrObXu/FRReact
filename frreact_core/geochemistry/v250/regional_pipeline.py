"""Native masked Darcy and finite wall inventory for the v2.5 project pipeline."""
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from geochemistry.v200.hydraulic_class_solver import resource_estimate, solve_fields
from geochemistry.v200.structure import roi_bounds
from project_results.store import _write_json

from . import history, mineral_basis, native_flow_axes, regional_petsc
from .regional_history import RegionalHistory
from .water_regions import WaterRegions, split_staggered_faces

BACKEND='voxel_darcy_network'
OPTIONS=('wall_geometry','wall_fraction','diffusion_m2_s','dispersivity_m')
GEOMETRIES=('voxel_at_face_contact','centroid_pyramids')


def normalize(value):
    if not isinstance(value,dict) or set(value)!=set(OPTIONS) or value['wall_geometry'] not in GEOMETRIES:
        raise ValueError('独立水域需提供壁面几何、可达比例、扩散系数和弥散长度')
    normalized={'wall_geometry':value['wall_geometry']}
    for key in OPTIONS[1:]:
        v=value[key]
        if type(v) not in (int,float) or not math.isfinite(v) or v<0 or (key=='wall_fraction' and v>1):
            raise ValueError(f'独立水域参数超出范围：{key}')
        normalized[key]=float(v)
    return normalized


def coordinates(reg,bounds):
    result=reg.coordinates()
    direction=np.asarray(result['direction'],float)
    if direction.size!=9 or not np.isfinite(direction).all():
        raise ValueError('独立水域需要登记原生坐标方向矩阵')
    start=np.array([v[0] for v in bounds[::-1]])
    result['origin']=(np.asarray(result['origin'])+direction.reshape(3,3)@(start*result['spacing'])).tolist()
    result['shape_zyx']=tuple(y-x for x,y in bounds)
    return result


def window(reg,cfg,raw,mask):
    bounds=roi_bounds(reg.shape,cfg.get('regional_bounds_zyx',[[0,n] for n in reg.shape]))
    selected=tuple(slice(*p) for p in bounds)
    if not np.all(mask[selected]):
        raise ValueError('选择完全处于已登记样品掩膜内的多尺度子域')
    material=raw[selected]
    regions=cfg['classes']
    if any(type(row.get('transport_active')) is not bool for row in regions.values()):
        raise ValueError('为各原生类别明确声明 transport_active')
    wet=np.isin(material,np.array([k for k,row in regions.items() if row['transport_active']],dtype=raw.dtype))
    axis=cfg['hydraulics']['axis']
    drive=native_flow_axes.index(axis)
    if any(not np.take(wet,end,axis=drive).any() for end in (0,-1)):
        raise ValueError(f'独立水域需要在 {axis.upper()} 两端都有明确的含水类别')
    if cfg['hydraulics']['backend']==BACKEND:
        resources=resource_estimate(material.shape,int(wet.sum()))
        if not resources['solve_allowed']:
            raise ValueError('；'.join(resources['blocked_reasons']))
    if any(row['transport_active'] and (row['phi']<=0 or row.get('storage_phi',row['phi'])<=0)
           for row in regions.values()):
        raise ValueError('流动类别必须明确声明正水力孔隙率及正储量')
    return bounds,coordinates(reg,bounds)


def hydraulic_code():
    from tools.v200.variable_property_network import solve_network

    return (Path(__file__),Path(solve_fields.__code__.co_filename),Path(solve_network.__code__.co_filename))


def hydraulic_input(cfg,raw):
    materials=cfg['classes']
    wet=np.isin(raw,np.array([k for k,row in materials.items() if row['transport_active']],dtype=raw.dtype))
    phi=np.zeros(raw.shape)
    permeability=np.zeros(raw.shape)
    for key,row in materials.items():
        if row['transport_active']:
            match=raw==int(key)
            phi[match]=row['phi']
            permeability[match]=row['K_m2']
    return dict(labels=raw,sample_mask=np.ones_like(wet),assigned_mask=np.ones_like(wet),
                permeability_m2=permeability,porosity_initial=phi,role_code=np.where(wet,1,2))


def solve_native(folder,cfg,fields,coord,solver_log=None):
    hydro=cfg['hydraulics']
    if hydro['backend']=='petsc':
        return regional_petsc.solve(folder,fields,coord['spacing'],hydro,
                                    cfg['resources']['ranks'],log=solver_log)
    settings=dict(axis=hydro['axis'],delta_p_Pa=hydro['delta_p_Pa'],
                  mu_Pa_s=hydro['viscosity_Pa_s'],rho_kg_m3=hydro['density_kg_m3'])
    return solve_fields(fields,coord['spacing'],settings)


def solve_registered(folder,cfg,raw,coord,solver_log=None):
    hydro=cfg['hydraulics']
    initial=hydraulic_input(cfg,raw)
    fields,report=solve_native(folder/'petsc',cfg,initial,coord,solver_log)
    if not report['numerical_checks_passed'] or report['Qin_m3_s']<=0.:
        raise ValueError('原生掩膜达西未通过守恒和贯通验收')
    native=folder/'masked_flow.npz'
    with native.open('xb') as out:
        direction=dict(pressure_axis=np.array(hydro['axis'])) if hydro['axis']!='x' else {}
        if hydro['backend']=='petsc':
            direction['pressure_Pa']=fields['pressure_Pa']
        np.savez_compressed(out, phi=initial['porosity_initial'],**direction,
            **{f'Q{name}_m3_s':fields[f'Q{name}_m3_s'] for name in 'zyx'})
    receipt=folder/'masked_flow.json'
    _write_json(receipt,report)
    return native,receipt


def inventory(cfg,raw,coord):
    factor=cfg['chemistry']['factor']
    options=cfg['chemistry']['regional_transport']
    wet_ids=np.array([k for k,row in cfg['classes'].items() if row['transport_active'] and row['phi']>0],
                     dtype=raw.dtype)
    wet=np.isin(raw,wet_ids)
    water=np.zeros(raw.shape)
    inactive=np.zeros(raw.shape)
    basis=mineral_basis.for_config(cfg)
    vm=mineral_basis.volumes(basis)
    fractions={}
    for cid in np.unique(raw):
        row=cfg['classes'][str(int(cid))]
        storage=row.get('storage_phi',row['phi'])
        target=water if row['transport_active'] else inactive
        target[raw==cid]=storage
        fractions[int(cid)]=[row['solid_volume_fractions'].get(name,0.) for name in basis]
    pitch=np.array(coord['spacing'][::-1])
    atlas=WaterRegions.from_mask(wet,factor)
    stock=atlas.inventory(water,raw,fractions,vm,float(np.prod(pitch)),
        dry_porosity=inactive,spacing_zyx_m=pitch,wall_geometry=options['wall_geometry'],
        wall_fraction=options['wall_fraction'])
    return atlas,water,inactive,stock,basis


def grid(cfg,raw,coord,flow_path,stats):
    factor=cfg['chemistry']['factor']
    options=cfg['chemistry']['regional_transport']
    defined=hydraulic_input(cfg,raw)
    atlas,water,inactive,stock,basis=inventory(cfg,raw,coord)
    phases=tuple(basis)
    vm=mineral_basis.volumes(basis)
    pitch=np.array(coord['spacing'][::-1])
    wet=defined['porosity_initial']>0
    axis=cfg['hydraulics']['axis']
    with np.load(flow_path,allow_pickle=False) as fine:
        if not np.array_equal(defined['porosity_initial'],fine['phi']):
            raise ValueError('原生达西支撑与分区输入不一致')
        if str(np.asarray(fine.get('pressure_axis','x')).item())!=axis or stats['settings'].get('axis','x')!=axis:
            raise ValueError('原生达西面通量、求解记录与项目压差方向不一致')
        faces,outward=split_staggered_faces(fine,raw.shape,axis)
        g,budget=atlas.graph(water,pitch,native_faces=faces,native_outward=outward,axis=axis,
            diffusion_m2_s=options['diffusion_m2_s'],dispersivity_m=options['dispersivity_m'])
    if not np.allclose([budget['water_in_m3_s'],budget['water_out_m3_s']],
        [stats['Qin_m3_s'],stats['Qout_m3_s']],rtol=1e-10,atol=0.):
        raise ValueError('原生与分区水量账本不一致')
    closed,_=atlas.graph(water,pitch,diffusion_m2_s=options['diffusion_m2_s'])
    component,count=label(wet,structure=generate_binary_structure(3,1))
    if count!=stats['component_count']:
        raise ValueError('通量场与化学目标水域的连通关系不一致')
    owners=np.zeros(atlas.count,dtype=np.int32)
    owners[atlas.native_region[wet]]=component[wet]
    arrays=dict(native_region=atlas.native_region,native_classes=raw,wall_fraction=np.array(options['wall_fraction']),
        wall_geometry=np.array(options['wall_geometry']),native_unresolved_porosity=inactive,
        regional_cell=atlas.region_cell,regional_components=owners,spacing_zyx_m=pitch,
        phase_names=np.array(phases),water_m3=stock['water_m3'],bulk_m3=stock['bulk_m3'],stock_mol=stock['stock_mol'],
        regional_water_m3=stock['water_m3'],regional_bulk_m3=stock['bulk_m3'],
        regional_stock_mol=stock['stock_mol'],inaccessible_stock_mol=stock['inaccessible_stock_mol'],
        internal_from=g.internal_from,internal_to=g.internal_to,internal_q_m3_s=g.internal_q_m3_s,
        boundary_cell=g.boundary_cell,boundary_face=g.boundary_face,boundary_outward_q_m3_s=g.boundary_outward_q_m3_s,
        active_diffusion_endpoints=g.diffusion_endpoints,active_diffusion_m3_s=g.diffusion_m3_s,
        sealed_diffusion_endpoints=closed.diffusion_endpoints,sealed_diffusion_m3_s=closed.diffusion_m3_s,
        **mineral_basis.source_fields(basis,cfg['chemistry']))
    if axis!='x':
        arrays['pressure_axis']=np.array(axis)
    region=RegionalHistory(arrays,factor,vm)
    summary=dict(model_schema=history.REGIONAL_GRID_SCHEMA,native_coordinates=coord,
        shape_zyx=atlas.coarse_shape,factor=factor,pore_capacity_m3=float(region.water.sum()),
        phi_hydraulic_initial=float(defined['porosity_initial'].mean()),
        unresolved_pore_capacity_m3=float(region.unresolved_pore_capacity.sum()),
        wall_allocation=options,**mineral_basis.metadata(basis,cfg['chemistry']),
        hydraulic=dict(backend=stats.get('backend',BACKEND),K_eff_m2=stats['effective_K_m2'],
            Q_in_m3_s=region.qin,Q_out_m3_s=region.qout,interior_abs_divergence_m3_s=region.relative_divergence*region.qin,
            driving_Pa=stats['settings']['delta_p_Pa'],mu_Pa_s=stats['settings']['mu_Pa_s'],axis=axis),
        limitations=['Declared active native classes and finite wall ownership.',
                     'Frozen hydraulic flux and transport capacities with separate unresolved pore volume.',
                     'Prescribed stage temperature. Regional gas partition and dynamic storage are not modeled.'])
    return arrays,summary
