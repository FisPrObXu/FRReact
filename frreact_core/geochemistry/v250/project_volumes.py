"""Read scientific cell arrays of registered project histories without starting a solver."""
from io import BytesIO
from xml.etree import ElementTree
import numpy as np
from geochemistry.v200.simulation import registered_input
from . import campaign_results, class_audit, directed_faces, history, g1_events, g1_fields


_CLASS_QUANTITIES = {
    'volume_m3': ('class_volume_m3', '占有体积 (m³/格)'),
    'pore_m3': ('class_pore_m3', '参与反馈的模型孔容 (m³/格)'),
    'free_m3': ('class_free_capacity_m3', '计入全部固体的孔容 (m³/格)'),
    'fixed_difference_m3': ('class_fixed_geometry_difference_m3', '模型孔容减全部固体孔容 (m³/格)'),
    'porosity': ('class_pore_m3', '类别内孔隙率 (m³/m³ 类别)'),
    'K_m2': ('class_K_m2', '类别内渗透率 (m²)'),
}
_CELL_QUANTITIES = {
    'pH': 'pH', 'pressure_Pa':'储量方程液相绝压 (Pa)',
    'coarse_pressure_Pa':'本次输运的达西压力场 (Pa，原生水力基准)',
    'water_kg':'液态溶剂水库存 (kg/格)',
}
_FLOW_QUANTITIES = {
    'Darcy_speed_m_s': '末次输运的达西速度大小 (m/s)',
    **{f'Darcy_{axis}_m_s': f'末次输运的达西速度 · ROI {axis} 分量 (m/s)' for axis in 'xyz'},
}


def material_field(data, options, name, names, bulk):
    """Extensive fields sum by class. Intensive fields have support only in occupied cells."""
    if 'class_ids' not in data:
        return None
    selected = None
    for j, cid in enumerate(data['class_ids'].tolist()):
        prefix = f'class.{cid}.'
        options.update({prefix+key:f'类别 {cid} · {label}' for key,(_,label) in _CLASS_QUANTITIES.items()})
        options.update({prefix+'stock.'+p:f'类别 {cid} · {p} 库存 (mol/格)' for p in names})
        if name.startswith(prefix):
            selected = j, name[len(prefix):]
    if selected is None:
        return None
    group, quantity = selected
    if quantity.startswith('stock.') and quantity[6:] in names:
        return data['class_stock_mol'][:,group,names.index(quantity[6:])].reshape(bulk.shape)
    if quantity not in _CLASS_QUANTITIES:
        raise ValueError('类别没有这个空间变量。')
    values = data[_CLASS_QUANTITIES[quantity][0]][:,group].reshape(bulk.shape)
    if quantity in ('porosity','K_m2'):
        volume = data['class_volume_m3'][:,group].reshape(bulk.shape)
        if quantity == 'porosity':
            values = np.divide(values,volume,out=np.zeros_like(values),where=volume>0)
        values = np.ma.array(values,mask=volume<=0)
    return values


def metadata(reg,run):
    record=reg.store.read_manifest(reg.project_id,run)
    if record['scenario_id'] in g1_events.CHECKPOINT_SCENARIOS:
        if record.get('scientific_validation') not in (g1_events.g1_checkpoint.ACCEPTED,g1_events.g1_checkpoint.HISTORICAL):
            raise ValueError('请选择已保存检查点的事件窗口。')
        state=g1_events.status(reg.store,reg.project_id,run)
        return dict(stages=[dict(index=i,name=(r.get('fluid') or r['stage'].split('_supply')[0]),native_stage=r['stage'],time_s=r['end_s']) for i,r in enumerate(state['history_stages'])],
                    validity=dict(state=record['scientific_validation']),native_event=True)
    if record['scenario_id']!=history.RUN or record.get('completed_stage_index') is None:
        raise ValueError('所选结果没有已保存的三维反应状态。')
    if (record.get('scientific_validity') or {}).get('state') in ('INVALID','SUPERSEDED'):
        raise ValueError('该结果已失效。请选择有效检查点。')
    stages=[]
    for i in range(record['completed_stage_index']+1):
        row=history._read(reg,run,f'fields/stage-{i:02d}/ledger.json')
        applied = (row.get('class_model') == 'frreact.class-material/1' and row.get('feed')
                   and row.get('hydraulic_intervals'))
        stages.append(dict(index=i,name=row['stage'],time_s=row['time_s'],feed=row.get('feed'),
                           applied_interval={k:applied[-1][k] for k in ('start_s','end_s')} if applied else None))
    return dict(stages=stages,validity=record.get('scientific_validity'),grid=record['parameters']['source_grid_run_id'])


def _coordinates(reg, grid):
    native=grid.get('native_coordinates') or reg.coordinates()
    spacing=np.asarray(native['spacing'],dtype=float)
    direction=np.asarray(native.get('direction') if native.get('direction') is not None else np.eye(3),dtype=float).reshape(3,3)
    bounds=grid.get('regional_bounds_zyx') or [[0,0]]*3
    offset=np.asarray([v[0] for v in reversed(bounds)])
    origin=np.asarray(native['origin'])+direction@((offset-.5)*spacing)
    return dict(spacing_xyz=(spacing*grid['factor']).tolist(),origin_xyz=origin.tolist(),
                direction=direction.ravel().tolist(),axis_order='ZYX')


def _applied_faces(state, row, start, grid, coordinates):
    keys=directed_faces.FACE_FIELDS
    shape=tuple(grid['shape_zyx'])
    raw={k+suffix:state[k+suffix] for k in keys for suffix in ('','_forward','_backward')}
    for axis,key in enumerate(keys):
        expected=tuple(n-int(i==axis) for i,n in enumerate(shape))
        if any(raw[key+s].shape!=expected for s in ('','_forward','_backward')):
            raise ValueError('保存的面通量与反应格尺寸不符。')
    flow=class_audit._flow(raw,row,start)
    axis=grid['hydraulic']['axis']
    full=campaign_results.full_faces([raw[k] for k in keys],'zyx'.index(axis))
    raw.update({'full_'+k:v for k,v in zip(keys,full,strict=True)})
    velocity=campaign_results.cell_velocity(full,coordinates['spacing_xyz'][::-1])
    return raw,velocity,flow['last_faces_sha256']


def stage_flow(reg,run,index,kind):
    """Reopen the final applied transport interval of a class-material supply stage."""
    info=metadata(reg,run)
    if (index not in range(len(info['stages'])) or not info['stages'][index].get('applied_interval')):
        raise ValueError('请选择保存了逐类输运面通量的供液阶段。')
    if kind not in ('paths','zip'):
        raise ValueError('请选择阶段流线或流场 ZIP。')
    grid_run=info['grid']
    grid=history._read(reg,grid_run,'diagnostics/initial_grid.json')
    coordinates=_coordinates(reg,grid)
    prefix=f'fields/stage-{index:02d}'
    row=history._read(reg,run,prefix+'/ledger.json')
    state_ref,path=registered_input(reg,run,prefix+'/state.npz')
    start=info['stages'][index-1]['time_s'] if index else 0.
    with np.load(path,allow_pickle=False) as state:
        faces,velocity,digest=_applied_faces(state,row,start,grid,coordinates)
        fields={'Darcy_velocity_m_s':velocity}
        if kind=='zip':
            shape=tuple(grid['shape_zyx'])
            bulk=state['class_volume_m3'].sum(axis=1)
            fields.update(porosity=(state['pore_capacity_m3']/bulk).reshape(shape),
                          coarse_pressure_Pa=state['coarse_pressure_Pa'].reshape(shape),
                          Darcy_speed_m_s=np.linalg.norm(velocity,axis=-1))
    meta=dict(run=run,stage_index=index,stage=row['stage'],feed=row['feed'],field_time_s=row['time_s'],
              applied_interval=row['hydraulic_intervals'][-1],axis=grid['hydraulic']['axis'],
              grid_zyx=grid['shape_zyx'],spacing_xyz_m=coordinates['spacing_xyz'],
              low_corner_xyz_m=coordinates['origin_xyz'],direction=np.reshape(coordinates['direction'],(3,3)).tolist(),
              signed_face_sha256=digest,state_sha256=state_ref['sha256'],grid_run=grid_run,
              validity=info.get('validity'))
    if kind=='paths':
        return dict(meta=meta,streamlines=campaign_results.paths(fields,meta))
    receipt=dict(meta,units={k:campaign_results._units(k) for k in fields},
                 faces='Interior signed, forward and backward fluxes are copied from the transport checkpoint (m³/s). Full signed boundary faces reproduce the transport continuity convention; transverse exterior flux is zero.',
                 velocity='Arithmetic mean of adjacent signed face fluxes divided by full face area. ROI-local XYZ in the reconstruction; world XYZ in the VTI.',
                 pressure='coarse_pressure_Pa is the Darcy field used by transport over applied_interval (native hydraulic pressure datum).',
                 time_basis='Porosity is the endpoint state. Flow and instantaneous streamlines belong to the last applied interval. Opposing subgrid exchanges are recorded in the directed faces.')
    return campaign_results.flow_bundle(campaign_results.cells_vti(fields,meta),faces,fields,meta,receipt)


def field(reg,run,index,name,reference=None,reference_run=None):
    info=metadata(reg,run)
    other_info=metadata(reg,reference_run) if reference is not None and reference_run and reference_run!=run else info
    if index not in range(len(info['stages'])) or reference is not None and reference not in range(len(other_info['stages'])):
        raise ValueError('请选择已保存的阶段。')
    if info.get('native_event'):
        fields,spacing,config=g1_events.verified_volume(reg.store,reg.project_id,run,info['stages'][index]['native_stage'])
        if name not in fields:raise ValueError('此阶段没有所选变量。')
        values=fields[name]
        if reference is not None:
            if not other_info.get('native_event'):
                raise ValueError('请选择同类原生事件作为参照。')
            old,other,source=g1_events.verified_volume(reg.store,reg.project_id,reference_run or run,other_info['stages'][reference]['native_stage'])
            if (source['geometry']!=config['geometry'] or config['transport_shape']!=source['transport_shape']
                    or other!=spacing or source['data_sha256'].get(source['grid_path'])!=config['data_sha256'].get(config['grid_path'])):
                raise ValueError('两个结果的原生网格或坐标不同。')
            if name not in old:raise ValueError('参照阶段没有这个变量。')
            values=values-old[name]
        labels={k:k.replace('mineral_','矿物 ').replace('aqueous_','水相 ').replace('inlet_','入口来源 ').replace('_mol',' (mol)').replace('_kg',' (kg)') for k in fields}
        labels.update(porosity='孔隙率 (m³/m³)',pressure_Pa='压力 (Pa)',gas_saturation='气相饱和度',pH='pH',pe='pe')
        direction=np.asarray(reg.coordinates().get('direction') or np.eye(3)).reshape(3,3)
        origin=np.asarray(reg.origin)-direction@(np.asarray(reg.spacing)*.5)
        return values,dict(options=labels,spacing_xyz=[spacing]*3,origin_xyz=origin.tolist(),direction=direction.ravel().tolist(),
                           axis_order='ZYX',stage=info['stages'][index],reference=reference,units=labels[name],field=name)
    grid=info['grid']
    meta=history._read(reg,grid,'diagnostics/initial_grid.json')
    _,path=registered_input(reg,grid,'fields/initial_grid.npz')
    with np.load(path,allow_pickle=False) as src:
        bulk=src['bulk_m3']; names=list(map(str,src['phase_names']))
    if bulk.ndim!=3:
        bulk=bulk.reshape(meta['shape_zyx'])
    options={'porosity':'孔隙率 (m³/m³)',**{p:f'{p} (mol/m³ 岩体)' for p in names}}
    coordinates=_coordinates(reg,meta)
    flow_available=bool(info['stages'][index].get('applied_interval') and
                        (reference is None or other_info['stages'][reference].get('applied_interval')))
    if flow_available:
        options.update(_FLOW_QUANTITIES)
    def read(i,owner,stages):
        _,state=registered_input(reg,owner,f'fields/stage-{i:02d}/state.npz')
        with np.load(state,allow_pickle=False) as data:
            options.update({k:v for k,v in _CELL_QUANTITIES.items() if k in data})
            selected=material_field(data,options,name,names,bulk)
            if selected is not None:
                return selected
            if name in _CELL_QUANTITIES and name in data:
                return data[name].reshape(bulk.shape)
            if name in _FLOW_QUANTITIES and flow_available:
                row=history._read(reg,owner,f'fields/stage-{i:02d}/ledger.json')
                start=stages[i-1]['time_s'] if i else 0.
                _,velocity,_=_applied_faces(data,row,start,meta,coordinates)
                if name=='Darcy_speed_m_s':
                    return np.linalg.norm(velocity,axis=-1)
                return velocity[..., 'xyz'.index(name.split('_')[1])]
            if name in names:
                return data['stock_mol'][:,names.index(name)].reshape(bulk.shape)/bulk
            if name=='porosity':
                return data['pore_capacity_m3'].reshape(bulk.shape)/bulk
        raise ValueError('所选阶段没有该变量。')
    val=read(index,run,info['stages'])
    if reference is not None:
        if other_info.get('grid')!=grid:
            raise ValueError('待比较的项目历史必须共用原化学网格。')
        val=val-read(reference,reference_run or run,other_info['stages'])
    return val,dict(coordinates,options=options,stage=info['stages'][index],
                    reference=reference,units=options[name],field=name)


def preview(reg,run,index,name,reference=None,reference_run=None):
    val,meta=field(reg,run,index,name,reference,reference_run)
    valid=val.compressed() if np.ma.isMaskedArray(val) else val
    if not np.all(np.isfinite(valid)):
        raise ValueError('此变量含未定义值，无法作为连续体显示。')
    result=g1_events.volume_payload({name:np.ma.filled(val,0.)},meta['spacing_xyz'][0],name)
    if np.ma.isMaskedArray(val):
        step=result['step']
        result['values']=val[::step,::step,::step].ravel().tolist()
        result['support']='occupied_class_cells'
        result['color_limits']=np.percentile(valid,[2,98]).tolist() if valid.size else [0.,0.]
    limits=[float(np.min(valid)),float(np.max(valid))] if valid.size else [0.,0.]
    return result|meta|dict(range=limits)


def export(reg,stream,run,index,name,reference=None,reference_run=None):
    val,meta=field(reg,run,index,name,reference,reference_run)
    buffer=BytesIO()
    fields={('delta_' if reference is not None else '')+name:np.ma.filled(val,0.)}
    if np.ma.isMaskedArray(val):
        fields['class_present']=(~np.ma.getmaskarray(val)).astype(float)
    g1_fields.write_vti(buffer,fields,meta['spacing_xyz'][0])
    doc=ElementTree.fromstring(buffer.getvalue())
    image=doc.find('ImageData')
    for key,values in [('Origin',meta['origin_xyz']),('Spacing',meta['spacing_xyz']),('Direction',meta['direction'])]:
        image.set(key,' '.join(map(str,values)))
    if np.ma.isMaskedArray(val):
        import base64
        import struct
        # VTK HIDDENCELL prevents absent material from rendering with a false K or porosity.
        hidden=np.where(np.ma.getmaskarray(val),32,0).astype('uint8').tobytes(order='C')
        ghost=ElementTree.SubElement(image.find('Piece/CellData'),'DataArray',type='UInt8',Name='vtkGhostType',format='binary')
        ghost.text=base64.b64encode(struct.pack('<I',len(hidden))+hidden).decode('ascii')
    ElementTree.ElementTree(doc).write(stream,encoding='utf-8',xml_declaration=True)
