"""Resolve migrated desktop fields only by recorded identity, retaining original provenance."""
from collections import defaultdict
import json
import os
from pathlib import Path

from frreact_core.locations import ROOT,asset_path
from .accepted_fields import digest
from .fields import inspect_field_set
from .object_model import FieldSet,VariableDescriptor,stable_id


def register_pressure(catalog, run, folder, manifest):
    """A native Darcy field belongs to the signed flow diagnostic, outside fields/."""
    if manifest.get('scenario_id')!='v250_petsc_project_flow':
        return
    note=folder/'diagnostics/project_flow.json'
    expected=next((a.get('sha256') for a in manifest['artifacts'] if a['path']=='diagnostics/project_flow.json'),None)
    if not expected or not note.is_file() or digest(note)!=expected:
        return
    flow=json.loads(note.read_bytes())
    path=asset_path(flow['path'])
    geometry=flow['geometry']
    grid=geometry['coordinates']
    if (not path.is_file() or path.suffix!='.npz' or grid['axis_order']!='ZYX' or
            geometry['project']!=manifest['project_id'] or geometry['package']!=manifest['source_package_hash']):
        return
    fid=stable_id('fld',run,flow['sha256'],'darcy-grid')
    if catalog.get_field_set(fid) and Path(catalog.get_field_set(fid)['path'])==path:
        return
    info=inspect_field_set(path,deep=False)
    if digest(path)!=flow['sha256'] or any(info.array_shapes.get(k)!=tuple(grid['shape_zyx']) for k in ('pressure_Pa','phi')):
        raise ValueError('水力场指纹或网格与原生收据不符')
    shape=tuple(grid['shape_zyx'][::-1])
    views={'pressure_Pa':dict(member='pressure_Pa',label='水力压力',unit='Pa',domain='hydraulics'),
           'phi':dict(member='phi',label='水力孔隙率',unit='m³/m³',domain='pore')}
    catalog.upsert_field_set(FieldSet(id=fid,run_id=run,name=path.name,title='原生 Darcy 水力场',path=str(path),
        format='npz',shape=shape,spacing=grid['spacing'],origin=grid['origin'],meta=dict(direction=grid['direction'],
        npz_views=views,sha256=flow['sha256'],diagnostic=str(note),diagnostic_sha256=expected,axis_order='ZYX')))
    for key,view in views.items():
        catalog.upsert_variable(VariableDescriptor(key=key,label=view['label'],unit=view['unit'],domain=view['domain'],
            shape=shape,field_set_id=fid,source=f"{path}::{key}"),run_id=run)


def reconcile(catalog):
    """Recover old imported paths with matching project, run, time and stored artifact digests."""
    rows=catalog.query("SELECT r.*,p.store_path FROM runs r JOIN projects p ON p.id=r.project_id"
                       " WHERE r.source='imported' AND json_extract(r.meta_json,'$.run_type') IN ('analysis','basic_analysis','flow')")
    pending=[]
    sizes=set()
    for row in rows:
        old=Path(row['manifest_path'])
        meta=json.loads(row['meta_json'])
        if (old.is_file() and 'previous_manifest' not in meta) or not row['store_path']:
            continue
        new=Path(row['store_path'])/'results'/row['id']/'run_manifest.json'
        if not new.resolve().is_relative_to(Path(row['store_path']).resolve()):
            continue
        files={a['path']:dict(a) for a in catalog.artifacts(row['id']) if a['sha256']}
        for name,a in files.items():
            if name.endswith(('.npz','.vti')):
                sizes.add(a['size_bytes'])
        pending.append((row,meta,old,new,files))
    equivalent=defaultdict(list)
    if sizes:
        for directory,_,files in os.walk(ROOT/'research'):
            for name in files:
                path=Path(directory)/name
                if path.suffix not in ('.npz','.vti') or path.is_symlink() or not path.is_file():
                    continue
                if path.stat().st_size in sizes:
                    equivalent[digest(path)].append(path)
    report={}
    for r,meta,old,new,files in pending:
        rid=r['id']
        updated={}
        issues=[]
        manifest=None
        if new.is_file():
            obj=json.loads(new.read_bytes())
            hashes={a['path']:a.get('sha256') for a in obj.get('artifacts',[])}
            if (obj.get('run_id')!=rid or obj.get('project_id')!=r['project_id'] or obj.get('creation_time')!=r['started_at']
                    or not files or any(hashes.get(k)!=a['sha256'] for k,a in files.items())):
                raise ValueError('迁移清单与原运行身份不符 '+rid)
            manifest=obj
        else:
            issues.append('原运行清单未在当前存储找到')
        meta.setdefault('previous_manifest',str(old))
        for f in catalog.query('SELECT * FROM field_sets WHERE run_id=?',(rid,)):
            buf=json.loads(f['meta_json'])
            if buf.get('diagnostic'):
                continue
            origin=Path(buf.get('previous_path',f['path']))
            base=Path(meta['previous_manifest']).parent
            if not origin.is_relative_to(base):
                continue
            name=str(origin.relative_to(base))
            sha=files.get(name,{}).get('sha256')
            direct=new.parent/name
            found=direct if sha and direct.is_file() and digest(direct)==sha else next(iter(sorted(equivalent.get(sha,[]))),None)
            buf.update(previous_path=str(origin),source_unavailable=not bool(found))
            if found:
                buf.update(sha256=sha)
                updated[name]=dict(path=str(found),sha256=sha,original=str(origin))
                catalog.execute('UPDATE variables SET source=replace(source,?,?) WHERE field_set_id=?',
                                (str(origin),str(found),f['id']))
            else:
                issues.append(name+' 缺少指纹相同的场文件')
            catalog.execute('UPDATE field_sets SET path=?,meta_json=? WHERE id=?',
                            (str(found or origin),json.dumps(buf),f['id']))
        if manifest:
            register_pressure(catalog,rid,new.parent,manifest)
        meta.update(field_issue='。'.join(issues))
        catalog.execute('UPDATE runs SET manifest_path=?,output_dir=?,meta_json=? WHERE id=?',
                        (str(new if manifest else old),str(new.parent if manifest else old.parent),json.dumps(meta),rid))
        report[rid]=dict(project=r['project_id'],previous=meta['previous_manifest'],manifest=str(new) if manifest else None,
                         fields=updated,issues=issues,available=len(catalog.field_sets(rid)))
    return report
