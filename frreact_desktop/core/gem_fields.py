"""Export fixed CT endpoints for the shared NPZ result reader and Analysis Studio."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from io import BytesIO
import numpy as np
from geochemistry.v250.ct_verification_store import hashfile,load
from geochemistry.v250.runtime_checkpoint import Checkpoint as Native
from geochemistry.v250.gem_system import require,fingerprint
from .object_model import FieldSet,VariableDescriptor,Checkpoint


def _snapshot_faces(snapshot, add):
    """Carry signed face rates beyond checkpoint rotation, in native ZYX."""
    from geochemistry.v250.gem_faces import internal
    shape = tuple(snapshot.manifest['shape_zyx'])
    hydraulic = json.loads(snapshot.read_artifact('feedback.json'))['after']
    with np.load(BytesIO(snapshot.read_artifact('darcy.npz')), allow_pickle=False) as data:
        faces = internal(data, shape, hydraulic, exact=True)
    for i, (axis, face) in enumerate(zip('zyx', faces, strict=True)):
        padded = np.full(shape, np.nan)
        np.moveaxis(padded, i, 0)[:-1] = np.moveaxis(face, i, 0)
        add(f'darcy_q{axis}_m3_s', padded, 'm³/s', 'hydraulics', f'Darcy +{axis} · 内面有向流量')


def register(cat,root,tag,*,snapshot=None,explicit=False):
    directory = root/'endpoints'/tag if snapshot is None else snapshot.directory
    path = directory/'manifest.json'
    man = load(path)
    model = man['metadata']['model']
    req = load(root/(root.name+'.json'))
    require(model['request']==root.name==fingerprint(req) and model['scope']=='CT_PRODUCTION'
            and (model['chemistry_engine']=='GEMS3K' or
                 model['chemistry_engine']=='PhreeqcRM' and req['schema']=='frreact.phreeqcrm-hydrothermal/1'),
            'Wrong CT origin')
    Native(directory,man).verify()
    rid = 'run_'+root.name[:16]
    ident = 'fld_'+man['id']
    if not explicit and cat.scalar("SELECT 1 FROM settings WHERE key=?",('removed_field/'+ident,)):
        return None
    shape = tuple(man['shape_zyx'])
    grid = req['plan']['physical']['grid']
    xyz = grid['native_coordinates']
    factor = grid.get('factor')
    require(type(factor) is int and factor >= 1
            and list(xyz.get('shape_zyx') or []) == [int(v)*factor for v in shape],
            '原始 CT 与网格不对应')
    fine = np.asarray(xyz['spacing'])
    center = np.array(xyz['origin'])+np.array(xyz['direction'])@(0.5*(factor-1)*fine)
    target = root/('fields-'+man['id']+'.npz')
    views,arrays = {},{}
    def add(key,values,unit,domain,label):
        arrays[key] = values.reshape(shape)
        views[key] = dict(member=key,label=label,unit=unit,domain=domain)
    phases = list(model.get('phases') or [])
    film = model.get('film_phases')
    generic = bool(model.get('generic_ct') or model.get('generic_grid')
                   or model.get('source_capabilities'))
    if film is None:
        require(not generic and len(phases) >= 2
                and phases[-2:] == ['Anhydrite','Halite'],
                '原生矿相、孔喉或水相标识不符')
        film = ['Anhydrite','Halite']
    else:
        require(isinstance(film, list) and film
                and all(isinstance(k,str) and k for k in film)
                and len(set(film)) == len(film)
                and set(film) <= set(phases)
                and phases[-len(film):] == list(film),
                '原生矿相、孔喉或水相标识不符')
        film = list(film)
    with np.load(directory/'trial.npz') as z:
        if 'throat_phases' in z:
            columns=z['throat_phases'].tolist()
            require(isinstance(columns,list) and columns[:len(film)]==film
                    and len(set(columns))==len(columns) and set(columns)<=set(phases),
                    '原生孔喉矿相顺序不符')
            film=columns
        require(list(z['phase'])==phases and list(z['components'])==model['components']
                and z['throat_mol'].ndim==2
                and z['throat_mol'].shape[1]==len(film),'原生矿相、孔喉或水相标识不符')
        n = int(np.prod(shape))
        add('pressure_Pa',z['pressure_Pa'],'Pa','hydraulics','储水后绝压')
        add('pore_m3',z['pore_m3'].sum(1),'m³','pore','剩余孔容')
        cells = z['film_cells']
        def expand(values,owners=cells):
            v = np.full(n,np.nan)
            v[owners] = values
            return v
        add('pH',z['native_pH'][:n],'','aqueous','移动水反应末 pH')
        reaction_cells=z['reaction_film_cells'] if 'reaction_film_cells' in z else cells
        add('film_pH',expand(z['native_pH'][n:],reaction_cells),'','aqueous','膜水反应末 pH')
        for k,x in zip(model['phases'],z['solid_mol'].sum(1).T,strict=True):
            add('mineral_'+k+'_stock_mol',x,'mol','mineral',k+' 可反应库存')
        for k,x in zip(film,z['throat_mol'].T,strict=True):
            add('throat_'+k,x,'mol','pore',k+' 孔喉库存')
        for k,x in zip(model['components'],z['storage_mol'].T,strict=True):
            add('mobile_'+k,x[:n],'mol','aqueous',k+' 移动水储量')
            add('film_'+k,expand(x[n:]),'mol','aqueous',k+' 膜水储量')
    if snapshot is not None and 'darcy.npz' in man['artifacts']:
        _snapshot_faces(snapshot, add)
    require(not target.is_symlink(),'Invalid field path')
    if not target.exists():
        with NamedTemporaryFile(dir=root,delete=False) as f:
            try:
                np.savez_compressed(f,**arrays)
                f.flush()
                os.fsync(f.fileno())
                os.replace(f.name,target)
            finally:
                Path(f.name).unlink(missing_ok=True)
    with np.load(target) as archive:
        require(all(np.array_equal(archive[k],x,equal_nan=True) for k,x in arrays.items()),'Field mismatch')
    title = tag+' · '+model['chemistry_engine']+' · '+str(man['clock_s']/86400)+' d'
    if snapshot is not None:
        # Keep the source receipt. No restart files are retained for a field.
        from .geo_request import store
        source=path.read_bytes()
        path=root/'snapshot-receipts'/(man['id']+'.json')
        require(not path.is_symlink() and path.parent.resolve()==path.parent,'Invalid receipt location')
        store(path,source)
        title=tag+' · '+model['chemistry_engine']
    meta = dict(sha256=hashfile(target),axis_order='ZYX',direction=xyz['direction'],npz_views=views,
        gem_checkpoint=man['id'],manifest_path=str(path),manifest_sha256=hashfile(path),
        database_sha256=req.get('database_sha256',req['plan']['table']['sha256']),a0_initial=tag=='A0')
    with cat.transaction():
        if snapshot is None:
            cat.upsert_checkpoint(Checkpoint('cp_'+man['id'],title,run_id=rid,path=str(path),
                time_s=man['clock_s'],sha256=meta['manifest_sha256']))
        else:
            meta['snapshot']=True
        if explicit:
            cat.execute("DELETE FROM settings WHERE key=?",('removed_field/'+ident,))
        cat.upsert_field_set(FieldSet(ident,title,run_id=rid,path=str(target),format='npz',stage=tag,
            time_s=man['clock_s'],shape=shape[::-1],origin=center.tolist(),spacing=(fine*factor).tolist(),meta=meta))
        for key,v in views.items():
            cat.upsert_variable(VariableDescriptor(key=key,label=v['label'],unit=v['unit'],domain=v['domain'],
                shape=shape[::-1],field_set_id=ident,source=str(target)+'::'+key),run_id=rid)
    return ident


def registered(cat, run_id, field_id):
    """Validate the binding of a published CT field, even after HEAD rotation."""
    from hashlib import sha256
    row = cat.get_field_set(field_id)
    run = cat.get_run(run_id)
    require(run and row and row['run_id']==run_id, '所选阶段与工单不符')
    root = Path(run['output_dir'])
    req = load(root/(root.name+'.json'))
    require(fingerprint(req)==root.name==run['identity_hash'] and run_id=='run_'+root.name[:16]
            and req['revision']==run['model_revision_id'], '模型修订或输入摘要不符')
    tag = row['stage']
    clocks = {'A0':0,**{s['bath']:s['end_s'] for s in req['schedule']}}
    meta = json.loads(row['meta_json'])
    if meta.get('snapshot'):
        from .ct_snapshots import receipt
        path=receipt(root,meta['gem_checkpoint'],row['time_s'],meta['manifest_sha256'])
    else:
        require(tag in clocks and row['time_s']==clocks[tag], '没有该时刻的已接受结果')
        path=root/'endpoints'/tag/'manifest.json'
    require(run['accepted_s'] is not None and row['time_s']<=run['accepted_s'], '没有该时刻的已接受结果')
    raw = path.read_bytes()
    man = json.loads(raw)
    require(sha256(raw).hexdigest()==meta['manifest_sha256'] and str(path)==meta['manifest_path']
            and man['clock_s']==row['time_s'] and man['id']==meta['gem_checkpoint']
            and field_id=='fld_'+man['id'] and meta['axis_order']=='ZYX'
            and man['metadata']['model']==dict(req['plan']['model'],request=root.name)
            and req.get('database_sha256',req['plan']['table']['sha256'])==meta['database_sha256']==run['database_sha256'],
            '阶段归档与模型、数据库或时钟不符')
    field = root/('fields-'+man['id']+'.npz')
    require(str(field)==row['path'] and hashfile(field)==meta['sha256'],'逐格场文件缺失或摘要不符')
    return Native(path.parent,man),row,meta


def grid_csv(cat, run_id, field_id, destination):
    """Empty cells mark absent film domains or unsaved outer face values."""
    import csv
    cp,row,meta = registered(cat,run_id,field_id)
    dest = Path(destination)
    require(dest.suffix.lower()=='.csv' and not dest.is_symlink() and
            not dest.resolve().is_relative_to(cp.directory.parents[1].resolve()),
            '请在计算归档之外保存为 CSV 文件')
    model = cp.manifest['metadata']['model']
    keys = meta['npz_views']
    shape = tuple(cp.manifest['shape_zyx'])
    with np.load(row['path'],allow_pickle=False) as z:
        require(set(keys)==set(z.files) and all(v['member']==k for k,v in keys.items()),
                '逐格变量与已登记清单不符')
        values = [z[k] for k in keys]
    def valid(key, values):
        if values.shape != shape or np.isinf(values).any():
            return False
        for i, axis in enumerate('zyx'):
            if key == f'darcy_q{axis}_m3_s':
                faces = np.moveaxis(values, i, 0)
                return np.isfinite(faces[:-1]).all() and np.isnan(faces[-1]).all()
        return key.startswith('film_') or not np.isnan(values).any()
    require(all(valid(k, v) for k,v in zip(keys, values)),
            '场维度或数值异常')
    _,ny,nx=shape
    prefix = [run_id,model['sample'],row['stage'],row['time_s'],cp.manifest['id']]
    temp = None
    try:
        with NamedTemporaryFile(mode='w',dir=dest.parent,encoding='utf-8-sig',newline='',delete=False) as f:
            temp=Path(f.name)
            writer=csv.writer(f)
            writer.writerow(['run','sample','stage','time_s','checkpoint','cell','x','y','z']+list(keys))
            for i,record in enumerate(zip(*(v.ravel() for v in values),strict=True)):
                z,rem=divmod(i,ny*nx)
                y,x=divmod(rem,nx)
                writer.writerow(prefix+[i,x,y,z]+['' if v!=v else float(v) for v in record])
        os.replace(temp,dest)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
    return cp.cells


def responses(cat,run_id):
    """Compute signed interval inventories from like-for-like registered endpoints."""
    run = cat.get_run(run_id)
    root = Path(run['output_dir'])
    req = load(root/(root.name+'.json'))
    require(fingerprint(req)==root.name,'工单内容已改变')
    plan=req['plan']
    model=plan['model']
    phases=model['phases']
    atoms={r['key']:r['atoms'] for r in plan['table']['species'] if r['state']=='Solid'}
    rows={r['stage']:r for r in cat.field_sets(run_id) if not json.loads(r['meta_json']).get('snapshot')}
    sequence=[]
    result=[]
    for i,bath in enumerate(['A0']+[s['bath'] for s in req['schedule']]):
        if bath not in rows:
            if len(rows)>i:
                # A deliberate deletion must not bridge the missing stage
                # or make the remaining field list unusable.
                source=root/'endpoints'/bath/'manifest.json'
                if source.is_file() and cat.scalar(
                    "SELECT 1 FROM settings WHERE key=? AND value=?",
                    ('removed_field/fld_'+load(source)['id'],run_id)):
                    break
                raise ValueError('阶段归档不连续，请核对 '+bath)
            break
        cp,row,meta=registered(cat,run_id,rows[bath]['id'])
        report=json.loads(cp.read_artifact('feedback.json'))
        require(report['solid_phases']==phases and report['chemical_time_s']==row['time_s']
                and (not i or report['bath']==bath),'反馈时钟或矿物登记不符')
        with np.load(row['path']) as z:
            amounts=np.stack([z['mineral_'+k+'_stock_mol'].ravel() for k in phases])
            def aqueous(name):
                return {k:float(np.nansum(z[name+'_'+k])) for k in model['components'] if k!='water_tracer'}
            w=aqueous('mobile')
            film=aqueous('film')
        h=report['after']
        hyd=[('渗透率','m²',h['effective_K_m2']),('压差','Pa',h['required_pressure_drop_Pa']),
             ('入口流量','m³/s',h['inflow_m3_s']),('出口流量','m³/s',h['outflow_m3_s']),
             ('孔体积','m³',report['pore_after_m3']),('孔喉占用','m³',report['throat_fill_m3']),
             ('指定孔喉容量','m³',report['throat_capacity_m3'])]
        current=dict(checkpoint=cp.manifest['id'],solid=amounts,mobile=w,film=film,hyd=hyd)
        sequence.append(current)
        if not i:
            continue
        start=sequence[-2]
        a0=sequence[0]
        tag=dict(stage=i,fluid=bath,elapsed_s=row['time_s'],checkpoint=current['checkpoint'])
        provenance=dict(task=run_id,sample=model['sample'],fluid=bath,time_s=row['time_s'],
            stage_start=start['checkpoint'],checkpoint=tag['checkpoint'],database_sha256=meta['database_sha256'],
            A0=a0['checkpoint'],checkpoint_sha256=meta['manifest_sha256'],backend=run['solver'])
        def record(**values):
            return dict(**provenance,**{k:str(v) for k,v in values.items()})
        change=amounts-start['solid']
        minerals=[]
        for j,k in enumerate(phases):
            delta=change[j]
            minerals.append(record(mineral=k,stage_mol=delta.sum(),from_A0_mol=(amounts[j]-a0['solid'][j]).sum(),
                start_mol=start['solid'][j].sum(),end_mol=amounts[j].sum(),A0_mol=a0['solid'][j].sum(),
                gain=delta[delta>0].sum(),loss=abs(delta[delta<0].sum()),
                appeared=np.count_nonzero((amounts[j]>0)&(start['solid'][j]==0)),
                disappeared=np.count_nonzero((amounts[j]==0)&(start['solid'][j]>0))))
        elements=[]
        for k in w:
            if k in ('H','O'):
                continue
            coeff=np.array([atoms[p].get(k,0.) for p in phases])
            elements.append(record(element=k,start_mol=coeff@start['solid'].sum(1),
                end_mol=coeff@amounts.sum(1),stage_mol=coeff@change.sum(1),
                from_A0_mol=coeff@(amounts-a0['solid']).sum(1),
                mobile_mol=w[k]-start['mobile'][k],film_mol=film[k]-start['film'][k]))
        feedback=[record(quantity=k,unit=u,start=previous[2],end=v,delta=v-previous[2],A0_value=initial[2])
                  for (k,u,v),previous,initial in zip(hyd,start['hyd'],a0['hyd'],strict=True)]
        result.append(dict(marker=tag,previous=start['checkpoint'],minerals=minerals,elements=elements,
                           feedback=feedback))
    return result


def mineral_target(cat,run_id,item,phase,basis):
    record,=[r for r in item['minerals'] if r['mineral']==phase]
    checkpoint={'end':record['checkpoint'],'start':record['stage_start'],'A0':record['A0']}[basis]
    fid='fld_'+checkpoint
    cp,row,meta=registered(cat,run_id,fid)
    key='mineral_'+phase+'_stock_mol'
    require(record['task']==run_id and meta['npz_views'][key]['member']==key,
            '变量或工单不匹配')
    return dict(run_id=run_id,field_set_id=fid,variable=key)


def cell_changes(cat, run_id, record):
    """Solid changes at fixed CT cells. Bind each end to the original run and schedule."""
    import io
    from hashlib import sha256
    from .rm_ht_queue import ct_request as frozen
    require(record['task']==run_id,'阶段记录不属于所选工单')
    req=frozen(cat,run_id)
    p=req['plan']
    model=p['model']
    stages=['A0']+[s['bath'] for s in req['schedule']]
    tag=record['fluid']
    require(tag in stages[1:] and record['sample']==model['sample'],'样品或阶段不符')
    initial=stages[stages.index(tag)-1]
    before,after=[registered(cat,run_id,'fld_'+record[k]) for k in ('stage_start','checkpoint')]
    require((before[1]['stage'],after[1]['stage'])==(initial,tag)
            and after[2]['manifest_sha256']==record['checkpoint_sha256']
            and after[2]['database_sha256']==record['database_sha256'],'请重新选择同一工单的相邻阶段')
    shape=tuple(model['shape_zyx'])
    grid=p['physical']['grid']
    f=grid['factor']
    require(grid['native_coordinates']['axis_order']=='ZYX' and
            list(grid['native_coordinates']['shape_zyx'])==[v*f for v in shape],'原始 CT 与网格不对应')
    def source(name):
        entry=p['inputs'][name]
        buf=Path(entry['path']).read_bytes()
        require(sha256(buf).hexdigest()==entry['sha256'],'原始 CT 输入摘要不符 · '+name)
        return buf
    with np.load(io.BytesIO(source('grid')),allow_pickle=False) as g:
        ids=g['class_ids'].tolist()
        film=np.zeros(np.prod(shape),bool)
        film[g['film_parent']]=True
    roles=p['initial']['roles']
    raw=np.frombuffer(source('labels'),dtype=np.uint8)
    require(len(ids)==len(roles) and set(np.unique(raw))<=set(ids),'原始标签与材料角色不符')
    blocks=tuple(w for v in shape for w in (v,f))
    matrix=[i for i,role in zip(ids,roles,strict=True) if role=='rock']
    counts=np.isin(raw,matrix).reshape(blocks).sum((1,3,5)).ravel()
    phases=model['phases']
    if 'mineral' in record:
        kind,key='mineral',record['mineral']
        require(key in phases,'此矿物未启用')
        hosts={key:1.}
    else:
        kind,key='element',record['element']
        require(key in model['components'] and key!='water_tracer','体系无此元素')
        atoms={s['key']:s['atoms'] for s in p['table']['species'] if s['state']=='Solid'}
        hosts={k:atoms[k][key] for k in phases if atoms[k].get(key)}
        require(hosts,'当前体系无该组分的固相载体 · '+key)
    def inventory(entry):
        cp,row,meta=entry
        require(tuple(cp.manifest['shape_zyx'])==shape,'两期网格不符')
        with np.load(row['path'],allow_pickle=False) as fields:
            require(np.array_equal(np.isfinite(fields['film_pH'].ravel()),film),'膜水位置变化')
            total=np.zeros(shape)
            for phase,coeff in hosts.items():
                member='mineral_'+phase+'_stock_mol'
                view=meta['npz_views'][member]
                a=fields[member]
                require(view['member']==member and view['unit']=='mol' and a.shape==shape
                        and np.isfinite(a).all() and (a>=0).all(),'矿物场异常 · '+phase)
                total+=a*coeff
            return total.ravel()
    a,b=inventory(before),inventory(after)
    z,y,x=np.indices(shape).reshape(3,-1)
    data=dict(cell=np.arange(len(a)),x=x,y=y,z=z,start_mol=a,end_mol=b,delta_mol=b-a,
              matrix_voxels=counts,film=film.astype(int))
    meta=dict(run=run_id,sample=model['sample'],revision=req['revision'],kind=kind,variable=key,
              start_stage=initial,stage=tag,start_s=before[1]['time_s'],end_s=after[1]['time_s'],
              parent=record['stage_start'],checkpoint=record['checkpoint'],voxels_per_cell=f**3,
              labels_sha256=p['inputs']['labels']['sha256'],matrix_labels='|'.join(map(str,matrix)))
    return data,meta,(before[0],after[0])


def mineral_pairs(result):
    """Index both registered endpoints by phase key for same-cell filters."""
    import io
    data,meta,pair=result
    layers=[]
    for cp,expected in zip(pair,(meta['parent'],meta['checkpoint']),strict=True):
        model=cp.manifest['metadata']['model']
        require(cp.manifest['id']==expected and model==pair[0].manifest['metadata']['model'],
                '同格筛选的模型或时点不匹配')
        with np.load(io.BytesIO(cp.read_artifact('trial.npz')),allow_pickle=False) as z:
            phases=z['phase'].tolist()
            solid=z['solid_mol']
            require(phases==model['phases'] and len(set(phases))==len(phases)
                    and solid.ndim==3 and solid.shape[0]==len(data['cell']) and solid.shape[2]==len(phases)
                    and np.isfinite(solid).all() and (solid>=0).all(),'同格矿物库存或标识不符')
            layers.append(dict(zip(phases,solid.sum(axis=1).T,strict=True)))
    return {phase:(layers[0][phase],layers[1][phase]) for phase in layers[0]}


def change_csv(result, indices, destination):
    """Export exactly the filtered cell IDs with the two registered endpoints."""
    import csv
    data,meta,checkpoints=result
    dest=Path(destination)
    require(dest.suffix.lower()=='.csv' and not dest.is_symlink() and
            not dest.resolve().is_relative_to(checkpoints[0].directory.parents[2].resolve()),
            '请在计算归档之外保存为 CSV 文件')
    temp=None
    try:
        with NamedTemporaryFile(mode='w',dir=dest.parent,encoding='utf-8-sig',newline='',delete=False) as f:
            temp=Path(f.name)
            w=csv.writer(f)
            w.writerow([*meta,*data])
            for i in indices:
                w.writerow([*meta.values(),*(v[i].item() for v in data.values())])
        os.replace(temp,dest)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return len(indices)
