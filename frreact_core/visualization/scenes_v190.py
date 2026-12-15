"""Physical scientific scenes for v1.9; reusable data, camera and world scale."""
from __future__ import annotations
from collections import OrderedDict
import hashlib
from pathlib import Path
import numpy as np
from .render_3d import get_pv,_base_plotter,_scale_bar

_CACHE=OrderedDict();_CACHE_LIMIT=256*1024**2


def _remember(key,build):
    if key in _CACHE:
        value,size=_CACHE.pop(key);_CACHE[key]=(value,size);return value
    value=build();size=int(value.GetActualMemorySize())*1024
    while _CACHE and sum(v[1] for v in _CACHE.values())+size>_CACHE_LIMIT:_CACHE.popitem(last=False)
    if size<=_CACHE_LIMIT:_CACHE[key]=(value,size)
    return value


def mask_grid(pv,mask,spacing,origin):
    mask=np.asarray(mask,bool)
    grid=pv.ImageData(dimensions=np.asarray(mask.shape[::-1])+1,spacing=spacing,origin=np.asarray(origin)-.5*np.asarray(spacing))
    grid.cell_data['active']=mask.ravel(order='C').astype(np.uint8)
    return grid


def voxel_surface(pv,mask,spacing,origin):
    key=('surface',hashlib.sha256(np.packbits(mask).tobytes()).hexdigest(),tuple(mask.shape),tuple(spacing),tuple(origin))
    return _remember(key,lambda:mask_grid(pv,mask,spacing,origin).threshold((.5,1.5),scalars='active',preference='cell').extract_surface(algorithm='dataset_surface'))


def physical_network(arrays,spacing,origin,out,style,*,component_ids=None,mode='structural',camera=None):
    pv=get_pv();centers=np.asarray(arrays['centers_xyz_m']);conn=np.asarray(arrays['throat_conns'],int)
    included=np.ones(len(centers),bool) if component_ids is None else np.isin(arrays['original_component'],component_ids)
    ids=np.flatnonzero(included)
    data=pv.PolyData(centers[ids]);diameter=np.asarray(arrays['volume_equivalent_diameter_m'] if mode=='structural' else arrays['inscribed_diameter_m'])[ids]
    data.point_data['diameter_m']=diameter
    glyph=data.glyph(scale='diameter_m',orient=False,geom=pv.Sphere(radius=.5,theta_resolution=12,phi_resolution=10)) if len(ids) else None
    pl=_base_plotter(pv,style,size=(1800,1600))
    mask=np.asarray(arrays['regions'])>0
    surface=voxel_surface(pv,mask,spacing,origin)
    pl.add_mesh(surface,color='#9DAFB7',opacity=.08,lighting=True)
    if glyph is not None:pl.add_mesh(glyph,color='#0072B2',smooth_shading=True,specular=.08)
    visible=conn[included[conn[:,0]]&included[conn[:,1]]]
    if mode=='structural':
        lines=pv.PolyData(centers);lines.lines=np.column_stack([np.full(len(visible),2),visible]).ravel()
        if len(visible):pl.add_mesh(lines,color='#58636B',line_width=.65,lighting=False)
    else:
        points=[];lines=[];total=0;offset=arrays['path_offsets'];flat=arrays['path_flat_indices']
        for i,(a,b) in enumerate(conn):
            if not included[a] or not included[b]:continue
            idx=flat[offset[i]:offset[i+1]];zyx=np.array(np.unravel_index(idx,mask.shape)).T
            xyz=np.asarray(origin)+zyx[:,::-1]*np.asarray(spacing)
            points.append(xyz);lines.extend([len(xyz),*range(total,total+len(xyz))]);total+=len(xyz)
        if points:
            path=pv.PolyData(np.concatenate(points));path.lines=np.array(lines)
            pl.add_mesh(path,color='#9C6B40',line_width=1.2,lighting=False)
    grid=mask_grid(pv,mask,spacing,origin)
    pl.add_mesh(grid.outline(),color='#7A858C',line_width=.7)
    pl.view_isometric();pl.reset_camera(bounds=grid.bounds);pl.camera.zoom(1.04)
    if camera is not None:pl.camera_position=camera
    scale=_scale_bar(pl,grid.bounds,pv,length_m=.4e-3,style=style)
    recipe={'camera_position':[list(p) for p in pl.camera_position],'projection':'orthographic','bounds_m':list(grid.bounds),
            'mode':mode,'node_count':len(ids),'edge_count':len(visible),'scale_bar':scale,
            'glyph_diameter':'exact region-volume-equivalent diameter' if mode=='structural' else 'declared digital region-local EDT inscribed diameter',
            'edge_style':'fixed-width neutral adjacency line' if mode=='structural' else 'actual face-connected in-pore path, fixed width; no hydraulic radius implied'}
    pl.screenshot(str(out));pl.close();return recipe


def block_cutaway(blocks,out,style,cmap=None):
    pv=get_pv();edges=blocks['edges_xyz_m'];phi=blocks['phi']
    grid=pv.RectilinearGrid(*edges);grid.cell_data['porosity']=phi.ravel(order='C')
    centers=grid.cell_centers().points;mid=np.array([(e[0]+e[-1])/2 for e in edges])
    # Remove only an octant for display; exact complete data remain in the grid.
    cut=~((centers[:,0]>mid[0])&(centers[:,1]<mid[1])&(centers[:,2]>mid[2]))
    shown=grid.extract_cells(cut&np.isfinite(grid.cell_data['porosity']))
    pl=_base_plotter(pv,style,size=(1800,1600))
    pl.add_mesh(shown,scalars='porosity',cmap=cmap or style.values['sequential_palette'],clim=(0,max(float(np.nanmax(phi)),np.finfo(float).eps)),show_scalar_bar=False,
                show_edges=True,edge_color='#CED4D7',line_width=.35,lighting=False)
    pl.add_mesh(grid.outline(),color='#65747B',line_width=.7)
    pl.view_isometric();pl.camera.zoom(1.04)
    scale=_scale_bar(pl,grid.bounds,pv,length_m=.4e-3,style=style)
    recipe={'camera_position':[list(p) for p in pl.camera_position],'projection':'orthographic','bounds_m':list(grid.bounds),
            'cutaway':'display removes upper/front/right octant only','scale_bar':scale,'partial_edges_preserved':True,'block_shape':list(phi.shape)}
    pl.screenshot(str(out));pl.close();return recipe

def structure_surface(labels,spacing,origin,out,style,*,crop=None,window=None,cutaway=False):
    pv=get_pv();mask=np.asarray(labels)==1
    if crop is not None:
        z0,z1,y0,y1,x0,x1=crop;mask=mask[z0:z1,y0:y1,x0:x1]
        origin=np.asarray(origin)+np.asarray([x0,y0,z0])*np.asarray(spacing)
    grid=mask_grid(pv,mask,spacing,origin);surface=voxel_surface(pv,mask,spacing,origin)
    pl=_base_plotter(pv,style,size=(1800,1600))
    if cutaway:
        bounds=grid.bounds;middle=[(bounds[2*i]+bounds[2*i+1])/2 for i in range(3)]
        surface=surface.clip(normal=(1,-1,1),origin=middle,invert=True)
    pl.add_mesh(surface,color='#0072B2',opacity=1,lighting=True,smooth_shading=False)
    pl.add_mesh(grid.outline(),color='#6F7C84',line_width=.8)
    if window is not None:
        z0,z1,y0,y1,x0,x1=window
        lo=np.asarray(origin)+(np.asarray([x0,y0,z0])-.5)*np.asarray(spacing)
        hi=np.asarray(origin)+(np.asarray([x1,y1,z1])-.5)*np.asarray(spacing)
        box=pv.Box(bounds=[lo[0],hi[0],lo[1],hi[1],lo[2],hi[2]])
        pl.add_mesh(box.outline(),color='#D55E00',line_width=3,lighting=False)
    pl.view_isometric();pl.camera.zoom(1.04)
    scale=_scale_bar(pl,grid.bounds,pv,length_m=.4e-3 if crop is None else .2e-3,style=style)
    projected_window=None
    if window is not None:
        from vtkmodules.vtkRenderingCore import vtkActor2D,vtkPolyDataMapper2D
        outline=box.outline();projected=[]
        for point in outline.points:
            pl.renderer.SetWorldPoint(*point,1);pl.renderer.WorldToDisplay();v=pl.renderer.GetDisplayPoint();projected.append([v[0],v[1],0])
        overlay=pv.PolyData(np.array(projected));overlay.lines=outline.lines
        mapper=vtkPolyDataMapper2D();mapper.SetInputData(overlay)
        actor=vtkActor2D();actor.SetMapper(mapper);actor.GetProperty().SetColor(0.835,.369,0)
        actor.GetProperty().SetLineWidth(3);pl.add_actor(actor,reset_camera=False)
        projected_window=projected
    recipe={'camera_position':[list(p) for p in pl.camera_position],'projection':'orthographic','bounds_m':list(grid.bounds),
      'voxel_support_surface':True,'smoothing':False,'decimation':0,'cutaway_plane':{'normal':[1,-1,1],'origin':middle} if cutaway else None,
      'window_bbox_zyx':list(window) if window else None,'window_projected_outline_px':projected_window,'crop_zyx':list(crop) if crop else None,'scale_bar':scale}
    pl.screenshot(str(out));pl.close();return recipe

def flow_scene(velocity,active,spacing,origin,streams,out,style,*,mode='speed',clim=None):
    pv=get_pv();v=np.asarray(velocity,float);mask=np.asarray(active,bool);speed=np.linalg.norm(v,axis=-1)
    limits=list(clim or [float(speed[mask].min()),float(speed[mask].max())])
    grid=mask_grid(pv,mask,spacing,origin);grid.cell_data['speed']=speed.ravel(order='C')
    surface=voxel_surface(pv,mask,spacing,origin)
    pl=_base_plotter(pv,style,size=(1800,1600))
    pl.add_mesh(surface,color='#B7C1C6',opacity=.055,lighting=False)
    if mode=='speed':
        points=grid.cell_centers().points;mid=np.mean(np.array(grid.bounds).reshape(3,2),axis=1)
        shown=mask.ravel(order='C') & ~((points[:,0]>mid[0])&(points[:,1]<mid[1])&(points[:,2]>mid[2]))
        cells=grid.extract_cells(shown)
        pl.add_mesh(cells,scalars='speed',cmap=style.values['sequential_palette'],clim=limits,show_scalar_bar=False,lighting=False)
    elif mode=='streamlines':
        points=streams['points_xyz_m'];offset=streams['offsets'];line_data=[]
        for lo,hi in zip(offset[:-1],offset[1:]):
            if hi-lo>=2:line_data.extend([int(hi-lo),*range(int(lo),int(hi))])
        if len(line_data):
            line=pv.PolyData(points);line.lines=np.asarray(line_data);line.point_data['speed']=streams['speed_m_s']
            pl.add_mesh(line,scalars='speed',cmap=style.values['sequential_palette'],clim=limits,show_scalar_bar=False,line_width=2,lighting=False)
    else:raise ValueError('unknown flow scene mode')
    pl.add_mesh(grid.outline(),color='#7A858C',line_width=.7)
    pl.view_isometric();pl.camera.zoom(1.05)
    scale=_scale_bar(pl,grid.bounds,pv,length_m=.2e-3,style=style)
    recipe={'camera_position':[list(p) for p in pl.camera_position],'projection':'orthographic','bounds_m':list(grid.bounds),'mode':mode,
      'speed_limits_m_s':limits,'real_speed_range_m_s':[float(speed[mask].min()),float(speed[mask].max())],
      'cutaway':'remove one display octant' if mode=='speed' else None,'scale_bar':scale}
    pl.screenshot(str(out));pl.close();return recipe

def component_surfaces(components,spacing,origin,out,style,top_n=6):
    pv=get_pv();cc=np.asarray(components);counts=np.bincount(cc.ravel());counts[0]=0
    ids=[int(i) for i in np.argsort(counts)[::-1][:top_n] if counts[i]>0]
    pl=_base_plotter(pv,style,size=(1800,1600));colors=['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9','#D55E00']
    for i,cid in enumerate(ids):
        surface=voxel_surface(pv,cc==cid,spacing,origin)
        if surface.n_points:pl.add_mesh(surface,color=colors[i%len(colors)],opacity=.93,smooth_shading=False)
    grid=mask_grid(pv,cc>0,spacing,origin);pl.add_mesh(grid.outline(),color='#7A858C',line_width=.7)
    pl.view_isometric();pl.camera.zoom(1.04)
    scale=_scale_bar(pl,grid.bounds,pv,length_m=.4e-3,style=style)
    recipe={'camera_position':[list(p) for p in pl.camera_position],'projection':'orthographic','bounds_m':list(grid.bounds),
            'scale_bar':scale,'display_stride':1,'original_component_ids':ids,'original_counts':[int(counts[i]) for i in ids]}
    pl.screenshot(str(out));pl.close()
    return {'voxels_total':int(counts.sum()),'components_total':len(counts)-1,'component_sizes_shown':recipe['original_counts'],'display_stride':1,'scene_recipe':recipe}

def scalar_cutaway(values,active,spacing,origin,out,style,*,cmap='cividis'):
    pv=get_pv();arr=np.asarray(values,float);mask=np.asarray(active,bool);finite=mask&np.isfinite(arr)
    if not finite.any():raise ValueError('scalar scene has no finite active data')
    limits=[float(arr[finite].min()),float(arr[finite].max())];display_limits=limits if limits[0]!=limits[1] else [0,max(limits[1],1e-15)]
    grid=mask_grid(pv,mask,spacing,origin);grid.cell_data['scalar']=arr.ravel(order='C')
    centers=grid.cell_centers().points;mid=np.mean(np.array(grid.bounds).reshape(3,2),axis=1)
    visible=finite.ravel(order='C')&~((centers[:,0]>mid[0])&(centers[:,1]<mid[1])&(centers[:,2]>mid[2]))
    pl=_base_plotter(pv,style,size=(1600,1450))
    pl.add_mesh(voxel_surface(pv,mask,spacing,origin),color='#B7C1C6',opacity=.045,lighting=False)
    pl.add_mesh(grid.extract_cells(visible),scalars='scalar',cmap=cmap,clim=display_limits,show_scalar_bar=False,lighting=False)
    pl.add_mesh(grid.outline(),color='#7A858C',line_width=.7);pl.view_isometric();pl.camera.zoom(1.05)
    scale=_scale_bar(pl,grid.bounds,pv,length_m=.2e-3,style=style)
    recipe={'camera_position':[list(p) for p in pl.camera_position],'projection':'orthographic','bounds_m':list(grid.bounds),'native_range':limits,'color_limits':display_limits,
       'constant_range_expanded':limits[0]==limits[1],'display_cutaway':True,'scale_bar':scale,'missing_values_retained':int((mask&~np.isfinite(arr)).sum())}
    pl.screenshot(str(out));pl.close();return recipe
