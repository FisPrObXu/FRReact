"""v1.9 builders: exact support and physical, region-addressable scenes."""
from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm,colors
from matplotlib.ticker import MaxNLocator
from .block_statistics import block_statistics
from .figure_layout import panel_label,panel_label_inside,embed_raster
from .scenes_v190 import physical_network,block_cutaway
from .figure_data import sha256

ROOT=Path(__file__).resolve().parents[1]


def verified_geometry(data):
    selected=data.run_manifest();params=selected.get('parameters',{})
    source_id=params.get('geometry_source_run_id') or (data.run_id if params.get('geometry_validation') else None)
    if not source_id:raise ValueError('select a geometry run or bind geometry_source_run_id')
    source=data.store.run_dir(data.project_id,source_id)
    path=source/'diagnostics/geometry_validation.json'
    report=json.loads(path.read_text())
    for dep in report['inputs']:
        if dep.get('scope')=='project':p=data.project_dir/dep['path']
        elif dep.get('scope')=='software':p=ROOT/dep['path']
        else:raise ValueError('geometry inputs must use scoped relative references')
        if not p.is_file() or sha256(p)!=dep['sha256']:raise ValueError('geometry input hash changed: '+dep['path'])
    for dep in report['artifacts']:
        p=(source/dep['path']).resolve()
        if source.resolve() not in p.parents or not p.is_file() or sha256(p)!=dep['sha256']:raise ValueError('geometry artifact hash changed: '+dep['path'])
    needed=['all_centers_inside_own_region','volume_conservation','all_contacts_from_original_faces','all_paths_inside_pair','all_paths_face_connected','independent_face_graph','independent_exact_blocks','region_labels_bijective','shared_face_graph_matches']
    if not all(report['checks'].get(k) is True for k in needed):raise ValueError('geometry scientific gates have not all passed')
    with np.load(source/'fields/pore_geometry.npz',allow_pickle=False) as z:arrays={k:np.asarray(z[k]) for k in z.files}
    return source,report,arrays


def _finish(data,style,tmp,fid,fig,*,title,caption,result,sources,processing,arrays,variables,units,limitations,rows,status='RESEARCH_QC_PASSED'):
    from .engine import _save,_src
    identity=data.run_manifest()
    if identity.get('run_type')=='test' or identity.get('status')=='TEST_ONLY':status='TEST_ONLY'
    fig.set_size_inches(*style.size_inches,forward=True);fig.canvas.draw()
    renderer=fig.canvas.get_renderer();legends=list(fig.legends)+[ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    boxes=[];overlaps=[]
    for legend in legends:
        bbox=legend.get_window_extent(renderer);hit=[i for i,ax in enumerate(fig.axes) if bbox.overlaps(ax.get_window_extent(renderer))]
        boxes.append({'bbox_px':list(bbox.bounds),'overlapping_axes':hit});overlaps.extend(hit)
    processing['legend_bbox_px']=boxes;processing['legend_overlap_axes']=sorted(set(overlaps))
    if overlaps:raise ValueError('legend overlaps data or colourbar axes at final physical size: '+str(overlaps))
    files,texts,ok,bad=_save(fig,tmp,fid,style,('pdf','svg','png'))
    return {'figure':files,'status':status,'title':title,'caption':caption,'result':result,
      'data_sources':[_src(p,role) for p,role in sources],'processing':processing,'arrays':arrays,'variables':variables,'units':units,
      'limitations':limitations,'source_rows':rows,'texts':texts,'text_within_canvas':ok,'text_overflow':bad}


def build_spatial_property(data,style,tmp,run):
    valid=data.roi_mask()>0;hydraulic=data.a_root/'arrays/hydraulic_domain_labels.uint8.raw'
    if hydraulic.is_file():
        labels=data.hydraulic();pore=labels==1;source_labels=hydraulic;property_name='resolved porosity'
    else:
        source_labels=data.a_root/'arrays/pore_candidate.uint8.raw';pore=data.array('arrays/pore_candidate.uint8.raw',np.uint8).astype(bool);labels=pore;property_name='candidate voxel fraction'
    blocks=block_statistics(pore,valid,(16,16,16),data.spacing,data.origin)
    return render_spatial_property(data,style,tmp,blocks,property_name,
        [(source_labels,'structural mask basis'),(data.a_root/'arrays/roi_mask.uint8.raw','valid ROI mask'),
         (data.receipt_path,'import coordinate contract')])


def render_spatial_property(data,style,tmp,blocks,property_name,sources,*,status='RESEARCH_QC_PASSED'):
    phi=blocks['phi'];iz=phi.shape[0]//2
    block_size='×'.join(map(str,blocks['block_zyx']))
    fig=plt.figure();gs=fig.add_gridspec(1,2,width_ratios=[1.35,1],left=.02,right=.96,bottom=.20,top=.92,wspace=.22)
    axa=fig.add_subplot(gs[0]);png=tmp/'block_cutaway.png'
    recipe=block_cutaway(blocks,png,style);embed_raster(axa,png);panel_label_inside(axa,'a',style)
    cax=fig.add_axes([.08,.13,.35,.018])
    cb=fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(0,max(float(np.nanmax(phi)),np.finfo(float).eps)),cmap=style.values['sequential_palette']),cax=cax,orientation='horizontal')
    cb.set_label(property_name+' (–)',fontsize=float(style.values['axis_label_size']))
    axb=fig.add_subplot(gs[1]);pv=blocks['pore_voxels'].sum((1,2));nv=blocks['valid_voxels'].sum((1,2))
    profile=np.divide(pv,nv,out=np.full(len(pv),np.nan),where=nv>0)
    z=blocks['centers_xyz_m'][2]*1e3
    axb.plot(profile,z,'o-',ms=2.2,lw=.8,color='#0072B2')
    axb.set_xlabel(('volume-weighted porosity' if property_name=='resolved porosity' else 'volume-weighted candidate fraction')+' (–)');axb.set_ylabel('ROI z (mm)')
    axb.spines[['top','right']].set_visible(False);panel_label(axb,'b',style)
    return _finish(data,style,tmp,'Fig07_Spatial_Property',fig,title='Full-support '+property_name,
      caption=f'(a) Exact nominal {block_size} block {property_name} over the entire original ROI, shown with a display cutaway. Terminal blocks retain their true physical sizes; all terminal voxel layers are included. (b) ROI-coordinate profile, weighted by valid voxel volume within each z slab. This coordinate is not assumed to be geological depth.',
      result=f"{len(blocks['rows']):,} blocks cover all {int(blocks['voxel_count'].sum()):,} original voxels. Valid voxels: {int(blocks['valid_voxels'].sum()):,}; {property_name} mask voxels: {int(blocks['pore_voxels'].sum()):,}. The valid-volume-weighted {property_name} is {blocks['weighted_porosity']:.9f}. Counts are exactly conserved; empty-valid blocks are null, and no edge block is expanded to a full 16³ cell.",
      sources=sources,
      processing={'block_size':blocks['block_zyx'],'block_shape':list(phi.shape),'coverage_checks':blocks['checks'],'weighted_porosity':blocks['weighted_porosity'],'property_definition':property_name,
                  'support_definition':'origin is first voxel centre; boundaries at half voxel offsets','scene_recipe':recipe,'slice_index':iz},
      arrays=[('porosity',phi)],variables=[property_name,'ROI x/y/z (mm)'],units={'porosity':'-','coordinates':'mm'},
      limitations=['Structural resolved-void fraction, not experimentally calibrated total porosity.','Missing permeability is not replaced by porosity or speed.','The cutaway affects display only; all block rows and full counts are exported.'],rows=blocks['rows'],status=status)


def build_network(data,style,tmp,run,*,figure_id='Fig03_Pore_Network'):
    source,report,a=verified_geometry(data)
    mode=style.values.get('network_mode','structural')
    if mode not in ('structural','geometry'):raise ValueError('network_mode must be structural or geometry')
    regs=a['regions'];low=np.unique(regs[0]);high=np.unique(regs[-1]);low=low[low>0];high=high[high>0]
    component_ids=np.intersect1d(a['original_component'][low.astype(int)-1],a['original_component'][high.astype(int)-1])
    full=tmp/'network_full.png';span=tmp/'network_spanning.png'
    rfull=physical_network(a,data.spacing,data.origin,full,style,mode=mode)
    rspan=physical_network(a,data.spacing,data.origin,span,style,component_ids=component_ids,camera=rfull['camera_position'],mode=mode)
    fig,axes=plt.subplots(1,2);fig.subplots_adjust(left=.01,right=.99,bottom=.04,top=.94,wspace=.02)
    for ax,png,label in zip(axes,[full,span],'ab'):embed_raster(ax,png);panel_label_inside(ax,label,style)
    rows=list(csv.DictReader((source/'tables/pore_geometry.csv').open()))
    return _finish(data,style,tmp,figure_id,fig,title='Physical-coordinate structural region network' if mode=='structural' else 'Digital pore spheres and in-pore paths',
      caption=('Digital geometry mode: node size is the explicitly defined digital EDT inscribed diameter; connections follow the actual 6-face in-pore paths and have fixed display width, not an inferred hydraulic radius. ' if mode=='geometry' else '')+'(a) All validated pore regions at their original physical ROI coordinates. Sphere centres are maximum-EDT points verified inside their own regions; sphere diameters encode the diameter definition declared in the scene recipe. (b) Regions belonging to original components that connect the two z crop faces. The full ROI bounds, camera and scale are identical. Fixed-width neutral connections represent verified adjacency, not throat radii or physical straight-line channels; isolated regions are retained in the full view. The original pore surface is shown faintly for registration.',
      result=f"All {len(a['region_ids']):,} node centres lie inside their own region and map to preserved region IDs and original component IDs. All {len(a['throat_conns']):,} connections match original shared voxel faces. Views use original spacing/origin and identical camera bounds; the z-connected subset is selected by original ROI face contact, not graph-layout coordinates.",
      sources=[(source/'fields/pore_geometry.npz','physical pore centres and exact graph'),(source/'diagnostics/geometry_validation.json','independent geometry checks')],
      processing={'network_mode':mode,'scene_recipe_full':rfull,'scene_recipe_spanning':rspan,'region_ids_preserved':True,'neutral_edge_width':True,'geometry_source_run':source.name,'mask_definition':report.get('mask_definition')},
      arrays=[('node_centres_m',a['centers_xyz_m']),('region_volume_diameter_m',a['volume_equivalent_diameter_m'])],variables=['physical XYZ (m)','declared glyph diameter (m)','adjacency'],units={'coordinates':'m','diameter':'m'},
      limitations=['Volume-equivalent spheres are structural symbols, not physical pore surfaces.','Neutral straight adjacency lines do not assert a channel through the intervening solid.','Hydraulic conductance and PNM permeability require a separately validated model.',report.get('mask_definition','conditional CT segmentation')],rows=rows)


def build_statistics(data,style,tmp,run):
    source,report,a=verified_geometry(data)
    pores=list(csv.DictReader((source/'tables/pore_geometry.csv').open()));edges=list(csv.DictReader((source/'tables/throat_geometry.csv').open()))
    fig,axes=plt.subplots(2,2);fig.subplots_adjust(left=.09,right=.96,bottom=.10,top=.93,wspace=.33,hspace=.46)
    quantities=[(np.asarray(a['volume_equivalent_diameter_m'])*1e6,'volume-equivalent pore diameter (µm)'),
                (np.asarray(a['inscribed_diameter_m'])*1e6,'digital pore inscribed diameter (µm)'),
                (np.array([float(r['digital_saddle_inscribed_diameter_m']) for r in edges])*1e6,'digital saddle diameter (µm)')]
    for ax,(values,label),letter in zip(axes.ravel()[:3],quantities,'abc'):
        if values.size:
            ax.hist(values,bins=30,color='#0072B2',edgecolor='white',linewidth=.3);ax.set_xlabel(label);ax.set_ylabel('count');panel_label(ax,letter,style)
        else:ax.set_visible(False)
        ax.spines[['top','right']].set_visible(False)
    ax=axes.ravel()[3];degree=np.asarray(a['degree']);x,n=np.unique(degree,return_counts=True)
    ax.bar(x,n,color='#009E73');ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.set_xlabel('coordination');ax.set_ylabel('count');panel_label(ax,'d',style)
    ax.spines[['top','right']].set_visible(False)
    rows=[{'entity':'pore',**r} for r in pores]+[{'entity':'contact',**r} for r in edges]
    return _finish(data,style,tmp,'Fig04_PNM_Statistics',fig,title='Declared digital pore and contact geometry',
      caption='Count-weighted distributions of (a) exact region-volume-equivalent pore diameter, (b) region-local EDT pore inscribed diameter at a verified in-region centre, (c) digital shared-face saddle diameter, and (d) distinct-neighbour coordination including zero-degree regions. All lengths are expressed in µm. Contact patches, shared stair-face area-equivalent diameter, Euclidean centre distance and actual in-pore face-path lengths are separately defined and exported without conflation.',
      result=f"Metrics retain all {len(pores):,} pore regions and {len(edges):,} adjacency edges. Every reported in-pore path is composed of original 6-neighbour void voxels. The shortest face-geodesic z tortuosity is {report['tortuosity']['z'].get('tortuosity')}; x/y have no spanning path and retain null tortuosity. One-to-two-voxel contacts are flagged as resolution-sensitive rather than deleted.",
      sources=[(source/'tables/pore_geometry.csv','pore geometry'),(source/'tables/throat_geometry.csv','throat and in-pore path definitions'),(source/'tables/contact_patches.csv','separate contact patches'),(source/'diagnostics/geometry_validation.json','multi-resolution and independent checks')],
      processing={'weighting':'count','diameter_units':'µm','definitions':report['definitions'],'metrics':report['metrics'],'geometric_tortuosity':report['tortuosity'],'histogram_bins':30},
      arrays=[('pore_diameter',a['inscribed_diameter_m']),('coordination',degree)],variables=['diameter (µm)','coordination'],units={'diameter':'µm','coordination':'count'},
      limitations=['Digital diameters have voxel-scale uncertainty and are not calibrated hydraulic radii.','Shared stair-face area is not assumed to be a hydraulic minimum cross-section.','Six-face geometric tortuosity is not hydraulic or diffusion tortuosity.','All metrics remain conditional on the declared segmentation and partition.',report.get('mask_definition','conditional CT segmentation')],rows=rows)

def build_structure(data,style,tmp,run):
    from matplotlib.patches import Patch
    from .style import color_for_domain
    from .scenes_v190 import structure_surface
    gray=data.gray();label_source=data.a_root/'arrays/hydraulic_domain_labels.uint8.raw'
    candidate_only=not label_source.is_file()
    if candidate_only:
        label_source=data.a_root/'arrays/pore_candidate.uint8.raw'
        labels=(data.array('arrays/pore_candidate.uint8.raw',np.uint8).astype(bool)&(data.roi_mask()>0)).astype(np.uint8)
    else:labels=data.hydraulic()
    label_basis='unvalidated candidate mask' if candidate_only else 'hydraulic-domain labels'
    nz,ny,nx=labels.shape;sx,sy,sz=data.spacing
    origin=np.asarray(data.origin)
    extent=((origin[0]-.5*sx)*1e3,(origin[0]+(nx-.5)*sx)*1e3,(origin[1]-.5*sy)*1e3,(origin[1]+(ny-.5)*sy)*1e3)
    z=nz//2;window=(0,min(64,nz),min(128,max(0,ny-64)),min(192,ny),min(128,max(0,nx-64)),min(192,nx))
    fig=plt.figure();gs=fig.add_gridspec(2,2,left=.08,right=.96,bottom=.035,top=.95,hspace=.36,wspace=.28)
    axa=fig.add_subplot(gs[0,0]);lo,hi=np.percentile(gray[z],[1,99.5])
    axa.imshow(gray[z],origin='lower',extent=extent,cmap='gray',vmin=lo,vmax=hi)
    axb=fig.add_subplot(gs[0,1]);palette=colors.ListedColormap([color_for_domain(c) for c in range(6)])
    axb.imshow(labels[z],origin='lower',extent=extent,cmap=palette,norm=colors.BoundaryNorm(np.arange(-.5,6.5),6),interpolation='nearest')
    from .figure_layout import style_geo_axis,scale_bar
    for ax,letter in zip([axa,axb],'ab'):
        style_geo_axis(ax,extent);panel_label(ax,letter,style)
    scale_bar(axa,.2,text='0.2 mm')
    handles=[Patch(color=color_for_domain(int(c)),label=({0:'Other / outside',1:'Unvalidated candidate'}.get(int(c)) if candidate_only else data.domain_names().get(int(c),'Outside'))) for c in np.unique(labels[z])]
    legend=fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.53),ncol=3,frameon=False,
                     fontsize=float(style.values['legend_size']),handlelength=1,columnspacing=1.1)
    axc=fig.add_subplot(gs[1,0]);axd=fig.add_subplot(gs[1,1])
    whole=tmp/'structure_roi.png';small=tmp/'structure_window.png'
    rc=structure_surface(labels,data.spacing,data.origin,whole,style,window=window,cutaway=True)
    rd=structure_surface(labels,data.spacing,data.origin,small,style,crop=window)
    for ax,png,letter in zip([axc,axd],[whole,small],'cd'):embed_raster(ax,png);panel_label_inside(ax,letter,style)
    fig.canvas.draw();lb=legend.get_window_extent(fig.canvas.get_renderer());overlap=[]
    for i,ax in enumerate([axa,axb,axc,axd]):
        box=ax.get_window_extent()
        if lb.overlaps(box):overlap.append(i)
    if overlap:raise ValueError('outside legend overlaps data axes: '+str(overlap))
    unique,count=np.unique(labels,return_counts=True)
    rows=[{'domain_code':int(c),'voxels':int(n)} for c,n in zip(unique,count)]
    return _finish(data,style,tmp,'Fig01_CT_ROI_REV',fig,title='CT structure and registered ROI/window',
      caption=f'(a) CT intensity at the middle z slice. (b) {label_basis} at the same slice, physical origin and scale; the legend sits outside all data panels and contains only slice-present categories. (c) Exact original pore-support surface with a display cutaway; the orange outline registers the 64³ window within the full ROI. (d) The original pore-support surface within that window, shown at its own explicitly measured scale. Panels follow a,b,c,d reading order. Surfaces are neither smoothed nor decimated across pore openings.',
      result=f"The full ROI shape is {tuple(labels.shape)} ZYX, with {int((labels==1).sum()):,} {'unvalidated candidate' if candidate_only else 'resolved-void'} voxels. The selected window is {list(window)} (half-open ZYX). All views share the import receipt's spacing/origin. Cropping for display does not alter the source segmentation or imply a REV.",
      sources=[(data.a_root/'arrays/roi_gray.uint16.raw','CT intensity'),(label_source,label_basis),(data.receipt_path,'physical coordinate contract')],
      processing={'mask_definition':label_basis,'candidate_only':candidate_only,'slice_index_z':z,'ct_percentiles':[1,99.5],'window_bbox_zyx':list(window),'scene_recipe_ROI':rc,'scene_recipe_window':rd,'legend_bbox_px':list(lb.bounds),'legend_overlap_axes':overlap,'panel_order':['a','b','c','d']},
      arrays=[('CT slice',gray[z]),('domain slice',labels[z])],variables=['CT intensity','domain label','ROI coordinates (mm)'],units={'coordinates':'mm','intensity':'a.u.'},
      limitations=[label_basis+'; candidate-only geometry is not a validated hydraulic assignment.','Hydraulic-domain interpretation is not mineral identification or an experimental K measurement.','The displayed 64³ window is a finite control volume, not a representative volume.'],rows=rows)

def build_flow(data,style,tmp,run):
    from .flow_paths import integrate_streamlines
    from .scenes_v190 import flow_scene
    from project_results.dependencies import artifact_validity
    import hashlib
    arrays=data.m0_arrays();meta=arrays['meta'];field=data._field['npz'];field_root=data._field['meta_path'].parent.parent
    source_manifest=data.store.read_manifest(data.project_id,field_root.name)
    relative_field=field.relative_to(field_root).as_posix()
    registration=next((r for r in source_manifest.get('artifacts',[]) if r.get('path')==relative_field),None)
    expected_hash=registration.get('sha256') if registration else (meta.get('field_sha256') or meta.get('arrays_sha256'))
    if not isinstance(expected_hash,str) or sha256(field)!=expected_hash:raise ValueError('source field is missing its immutable content-hash binding or has changed')
    validity=artifact_validity(data.project_dir,field)
    if not validity['valid']:raise ValueError(validity['reason'])
    coordinate=meta.get('coordinate_validation') or {}
    if coordinate.get('passed') is not True:raise ValueError('A-to-native-to-field coordinate validation is required before field rendering')
    evidence=(field_root/coordinate['evidence']).resolve()
    if field_root.resolve() not in evidence.parents or not evidence.is_file():raise ValueError('coordinate evidence path is missing or escapes its field run')
    proof=json.loads(evidence.read_text())
    checks=proof.get('checks') or {}
    if proof.get('passed') is not True or not checks or not all(v is True for v in checks.values()):raise ValueError('independent coordinate evidence did not pass every check')
    numerical=meta.get('numerical_validation') or meta.get('flow_validation') or {}
    numerical_proof=numerical
    if numerical.get('evidence'):
        numerical_path=(field_root/numerical['evidence']).resolve()
        if field_root.resolve() not in numerical_path.parents or not numerical_path.is_file():raise ValueError('numerical validation evidence is missing')
        numerical_proof=json.loads(numerical_path.read_text())
    numerical_checks=numerical_proof.get('checks') or {}
    numerical_passed=numerical.get('passed') is True and numerical_proof.get('passed') is True and bool(numerical_checks) and all(v is True for v in numerical_checks.values())
    flow_status='RESEARCH_QC_PASSED' if numerical_passed else 'DIAGNOSTIC_ONLY'
    v=np.asarray(arrays['velocity_m_s'],float);active=np.asarray(arrays['active_mask'],bool);p=np.asarray(arrays['pressure_Pa'],float)
    spacing=arrays['spacing_xyz'];origin=arrays['origin_xyz'];speed=np.linalg.norm(v,axis=-1)
    cc=meta.get('coordinate_contract',{});flow_axis=cc.get('flow_axis_original')
    if not isinstance(flow_axis,str) or len(flow_axis)!=2 or flow_axis[0] not in 'xyz' or flow_axis[1] not in '+-':raise ValueError('field coordinate contract must declare flow_axis_original, e.g. z+')
    axis=flow_axis[0];direction=-1 if '-' in flow_axis else 1
    config={'axis':axis,'direction':direction,'max_seeds':72,'max_steps':6000,'step_fraction':.30}
    signature=hashlib.sha256(json.dumps({'field_sha256':sha256(field),'coordinate_evidence':sha256(evidence),'integration_code':sha256(ROOT/'visualization/flow_paths.py'),'config':config},sort_keys=True).encode()).hexdigest()
    name='streamlines_'+signature[:16]
    cache=data.run_dir/'fields'/(name+'.npz');record=data.run_dir/'diagnostics'/(name+'.json')
    if cache.is_file() and record.is_file():
        with np.load(cache,allow_pickle=False) as z:streams={k:np.asarray(z[k]) for k in z.files}
        path_report=json.loads(record.read_text())
        if path_report.get('signature')!=signature or path_report.get('cache_sha256')!=sha256(cache):raise ValueError('streamline cache failed its content/dependency signature')
        streams['records']=path_report['records']
    else:
        streams=integrate_streamlines(v,active,spacing,origin,**config)
        path_report={k:value for k,value in streams.items() if k not in ['points_xyz_m','speed_m_s','path_time_s','offsets']}
        path_report['signature']=signature;path_report['field_sha256']=sha256(field)
        data.store.save_field(data.project_id,data.run_id,name+'.npz',{k:streams[k] for k in ['points_xyz_m','speed_m_s','path_time_s','offsets']})
        path_report['cache_sha256']=sha256(cache)
        data.store.save_diagnostic(data.project_id,data.run_id,name+'.json',path_report)
    native=speed[active];realrange=[float(native.min()),float(native.max())]
    explicit=style.values.get('flow_clip_percentiles')
    if explicit is not None:
        if len(explicit)!=2 or not 0<=explicit[0]<explicit[1]<=100:raise ValueError('explicit flow percentiles must be ordered within 0..100')
        limits=[float(x) for x in np.percentile(native,explicit)]
    else:limits=realrange
    if limits[0]==limits[1]:limits=[0,max(limits[1],1e-15)]
    clipped={'below':float(np.count_nonzero(native<limits[0])/native.size),'above':float(np.count_nonzero(native>limits[1])/native.size)}
    extend='both' if clipped['below'] and clipped['above'] else ('min' if clipped['below'] else ('max' if clipped['above'] else 'neither'))
    png_speed=tmp/'flow_speed.png';png_stream=tmp/'flow_streamlines.png'
    rs=flow_scene(v,active,spacing,origin,streams,png_speed,style,mode='speed',clim=limits)
    rt=flow_scene(v,active,spacing,origin,streams,png_stream,style,mode='streamlines',clim=limits)
    fig=plt.figure();gs=fig.add_gridspec(1,3,width_ratios=[1.05,1.05,1],left=.015,right=.97,bottom=.26,top=.91,wspace=.12)
    a=fig.add_subplot(gs[0]);b=fig.add_subplot(gs[1]);c=fig.add_subplot(gs[2])
    embed_raster(a,png_speed);embed_raster(b,png_stream);panel_label_inside(a,'a',style);panel_label_inside(b,'b',style)
    z=active.shape[0]//2;ny,nx=active.shape[1:];sx,sy,_=spacing;ox,oy,_=origin
    extent=((ox-.5*sx)*1e3,(ox+(nx-.5)*sx)*1e3,(oy-.5*sy)*1e3,(oy+(ny-.5)*sy)*1e3)
    pressure=np.ma.masked_where(~active[z],p[z]);pmin=float(p[active].min());pmax=float(p[active].max())
    im=c.imshow(pressure,origin='lower',interpolation='nearest',extent=extent,cmap=style.values['diverging_palette'],vmin=pmin,vmax=pmax)
    c.set_xlabel('ROI x (mm)');c.set_ylabel('ROI y (mm)');panel_label(c,'c',style)
    cbax=fig.add_axes([.08,.15,.53,.019]);cb=fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(*limits),cmap=style.values['sequential_palette']),cax=cbax,orientation='horizontal',extend=extend)
    cb.set_label('speed (m s$^{-1}$)',fontsize=float(style.values['axis_label_size']))
    cpax=fig.add_axes([.72,.15,.22,.019]);cp=fig.colorbar(im,cax=cpax,orientation='horizontal');cp.set_label('gauge pressure (Pa)',fontsize=float(style.values['axis_label_size']))
    counts={key:sum(r['status']==key for r in streams['records']) for key in sorted({r['status'] for r in streams['records']})}
    from .numerical_sensitivity import relaxation_evidence
    sensitivity,sensitivity_sources,sensitivity_limits=relaxation_evidence(data,field_root)
    return _finish(data,style,tmp,'Fig06_Velocity_Pressure',fig,title='Coordinate-verified flow and constrained streamlines',
      caption='(a) Native velocity magnitude shown on the original active pore support with a display cutaway. (b) Steady streamlines integrated from the actual physical XYZ velocity vectors in the same geometry, with every segment checked against the original voxel support. (c) A pressure slice through the same field. Speed panels share one full-range colour scale by default; any explicitly requested percentile clipping and its excluded fractions are recorded. A streamline is classified as reaching the outlet only when it crosses the specified outlet face.',
      result=f"Coordinate evidence passes every source/native/scalar/vector check. The active-cell speed range is {realrange[0]:.9e} to {realrange[1]:.9e} m/s; pressure range is {pmin:.9e} to {pmax:.9e} Pa. Streamline termination counts: {counts}. Other-domain exits, solid hits and stagnation are retained as separate outcomes and are not counted as successful outlet arrivals.",
      sources=[(field,'native-derived physical velocity/pressure field'),(data._field['meta_path'],'field coordinate contract'),(evidence,'independent coordinate validation'),(cache,'all traced streamline points and speeds'),(record,'all streamline termination records')]+sensitivity_sources,
      processing={'relaxation_sensitivity':sensitivity,'coordinate_checks':checks,'numerical_checks':numerical_checks,'numerical_validation_passed':numerical_passed,'scene_recipe_speed':rs,'scene_recipe_streamlines':rt,'color_limits_m_s':limits,'real_speed_range_m_s':realrange,
                  'explicit_percentile_clip':explicit,'clipped_fractions':clipped,'colorbar_extend':extend,'pressure_slice_z':z,'streamline_signature':signature,
                  'streamline_status_counts':counts,'streamline_config':config,'all_path_segments_checked':True},
      arrays=[('speed',speed[active]),('pressure',p[active])],variables=['speed (m/s)','gauge pressure (Pa)','physical XYZ (m)'],units={'speed':'m/s','pressure':'Pa','length':'m'},
      limitations=['Steady streamlines are geometric diagnostics, not a transport breakthrough or calibrated residence-time distribution.',
                   'The field scope is its explicitly validated control volume; it is not automatically a whole-ROI prediction.',
                   'Coordinate correctness alone does not establish steady-flow numerical convergence; unbound or failed numerical gates keep this figure diagnostic.']+sensitivity_limits,rows=streams['records'],status=flow_status)

def build_voxel(data,style,tmp,run):
    from .scenes_v190 import component_surfaces
    source,report,a=verified_geometry(data);voxel=report.get('voxel')
    if not voxel:raise ValueError('full-resolution independent voxel evidence is required')
    mask=a['regions']>0;png=tmp/'voxel_components.png'
    with np.load(source/'fields/voxel_components.npz',allow_pickle=False) as z:components=z['components']
    info=component_surfaces(components,data.spacing,data.origin,png,style,top_n=6)
    if info['voxels_total']!=voxel['mask_voxels'] or info['components_total']!=voxel['components']:raise ValueError('render counts differ from independent full-resolution evidence')
    fig,axes=plt.subplots(1,2,gridspec_kw={'width_ratios':[1.4,1]});fig.subplots_adjust(left=.03,right=.96,bottom=.17,top=.90,wspace=.25)
    embed_raster(axes[0],png);panel_label_inside(axes[0],'a',style)
    sizes=np.asarray(info['component_sizes_shown']);axes[1].bar(np.arange(1,len(sizes)+1),sizes,color='#0072B2')
    axes[1].set_yscale('log');axes[1].set_xlabel('component rank');axes[1].set_ylabel('original voxel count');axes[1].spines[['top','right']].set_visible(False);panel_label(axes[1],'b',style)
    rows=[{'rank':i+1,'voxels':int(v)} for i,v in enumerate(sizes)]
    return _finish(data,style,tmp,'Fig03b_Voxel_Connectivity',fig,title='Full-resolution CT-mask connectivity',
      caption='(a) The six largest original 6-connected components. Voxel-support surfaces retain the original spatial resolution without smoothing or decimation. (b) Exact original voxel counts for those same components. Independent labelling and face-seeded flood fill verify the full mask; no display geometry determines any structural statistic.',
      result=f"The source mask contains {voxel['mask_voxels']:,} pore/candidate voxels and {voxel['components']:,} six-connected components. The definition is: {report.get('mask_definition','A hydraulic RESOLVED_VOID intersected ROI')}. All declared coordinate, graph and volume evidence remains tied to original input hashes.",
      sources=[(source/'fields/voxel_components.npz','full-resolution component labels'),(source/'diagnostics/voxel_validation.json','independent component and face verification'),(source/'diagnostics/geometry_validation.json','mask and input dependency contract')],
      processing={'counting_stride':1,'display_stride':1,'scene_recipe':info['scene_recipe'],'validation_checks':voxel['checks'],'mask_definition':report.get('mask_definition')},
      arrays=[('original component counts',sizes)],variables=['component rank','original voxel count'],units={'voxel_count':'count'},
      limitations=['Mask- and resolution-specific structural result, not a mineral identity or hydraulic calibration.','6-connectivity is explicit; a different link convention is a separate model.'],rows=rows)


def build_geometric_network(data,style,tmp,run):
    return build_network(data,style.with_overrides({'network_mode':'geometry'}),tmp,run,figure_id='Fig03c_Geometric_Paths')

def reactive_availability(data):
    selected=data.run_manifest();source_id=selected.get('parameters',{}).get('chemistry_source_run_id') or data.run_id
    source=data.store.run_dir(data.project_id,source_id);report_path=source/'diagnostics/reactive_transport_result.json'
    if not report_path.is_file():
        # A flow figure page is often opened on the flow run, while the
        # completed chemistry result is a separate run whose source_run_id is
        # that flow run.  Resolve that bound result instead of requiring the
        # user to manually switch the figure run selector.
        candidates=[]
        for item in data.store.list_runs(data.project_id):
            rid=item.get('run_id')
            try:
                m=data.store.read_manifest(data.project_id,rid)
            except Exception:
                continue
            if m.get('run_type')!='reactive_transport':
                continue
            if item.get('status')!='COMPLETED':
                continue
            params=m.get('parameters') or {}
            bound=params.get('source_run_id') or (m.get('source_context') or {}).get('source_run_id')
            if bound==data.run_id:
                candidates.append((m.get('creation_time') or '',rid))
        if candidates:
            source_id=max(candidates)[1]
            source=data.store.run_dir(data.project_id,source_id)
            report_path=source/'diagnostics/reactive_transport_result.json'
    if not report_path.is_file():raise ValueError('no completed thermodynamic reactive-transport artifact is bound to this flow run')
    report=json.loads(report_path.read_text())
    if report.get('execution')!='COMPLETED' or report.get('scientific_validation') is not True or report.get('chemistry')!='COUPLED_THERMODYNAMIC_RM':raise ValueError('thermodynamic loop execution and independent element/inventory validation must pass before reaction figures')
    db=report.get('actual_database') or {}
    if db.get('load_return_code')!=0 or len(db.get('actual_sha256',''))!=64:raise ValueError('actual database load/hash evidence is incomplete')
    manifest=data.store.read_manifest(data.project_id,source_id)
    paths=['fields/reactive_transport.npz','tables/breakthrough_and_inventory.csv','diagnostics/reactive_transport_result.json']
    for relative in paths:
        path=source/relative
        if not path.is_file():raise ValueError('reaction artifact missing: '+relative)
        rec=next((a for a in manifest.get('artifacts',[]) if a.get('path')==relative),None)
        if rec is None or sha256(path)!=rec['sha256']:raise ValueError('reaction artifact is unregistered or hash changed: '+relative)
    return source,report


def build_reactive(data,style,tmp,run):
    from .scenes_v190 import scalar_cutaway
    source,report=reactive_availability(data)
    with np.load(source/'fields/reactive_transport.npz',allow_pickle=False) as z:fields={k:np.asarray(z[k]) for k in z.files}
    active=fields['active_mask'].astype(bool);spacing=fields['spacing_xyz_m'];origin=fields['origin_xyz_m']
    initial=fields['initial_mineral_mol']
    mineral_inventory_defined=bool(np.any(initial>0))
    if mineral_inventory_defined:
        remaining=np.divide(fields['mineral_mol'],initial,out=np.full(initial.shape,np.nan),where=initial>0)
    else:
        # A valid chemistry ROI can declare zero initial mineral inventory.
        # Plot a finite zero field instead of failing the entire figure on an
        # all-NaN mineral-fraction panel; the limitation is recorded below.
        remaining=np.zeros_like(initial)
    rows=list(csv.DictReader((source/'tables/breakthrough_and_inventory.csv').open()))
    if not rows:raise ValueError('reactive transport has no time/PV history')
    columns={key:np.array([float(r[key]) for r in rows]) for key in rows[0] if key in ['time_s','PV','step_outlet_c','pulse_outlet_c','Ca_outlet_reactive_mol_m3','Ca_outlet_control_mol_m3','Ca_mass_relative_error','C_mass_relative_error','tracer_mass_relative_error']}
    fig,axes=plt.subplots(2,3);fig.subplots_adjust(left=.07,right=.97,bottom=.09,top=.94,wspace=.42,hspace=.48)
    settings=[(fields['Ca_mol_m3'],'Ca (mol m$^{-3}$)',style.values['sequential_palette']),(fields['pH'],'pH',style.values['sequential_palette']),(remaining,'mineral $n/n_0$',style.values['sequential_palette'])]
    recipes=[]
    for i,(values,label,cmap) in enumerate(settings):
        png=tmp/f'reaction_{i}.png';recipe=scalar_cutaway(values,active,spacing,origin,png,style,cmap=cmap);recipes.append(recipe)
        ax=axes[0,i];embed_raster(ax,png);panel_label_inside(ax,'abc'[i],style)
        pos=ax.get_position();cax=fig.add_axes([pos.x0+.04*pos.width,pos.y0-.030,.91*pos.width,.011])
        cb=fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(*recipe['color_limits']),cmap=cmap),cax=cax,orientation='horizontal')
        cb.set_label(label,fontsize=float(style.values['axis_label_size']))
    ax=axes[1,0];ax.plot(columns['PV'],columns['step_outlet_c'],label='step',lw=.9);ax.plot(columns['PV'],columns['pulse_outlet_c'],label='pulse',lw=.9)
    ax.set_xlabel('injected pore volumes (PV)');ax.set_ylabel('tracer (mol m$^{-3}$)');ax.legend(frameon=False,fontsize=float(style.values['legend_size']),loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2)
    ax=axes[1,1];ax.plot(columns['PV'],columns['Ca_outlet_reactive_mol_m3'],label='reactive',lw=.9);ax.plot(columns['PV'],columns['Ca_outlet_control_mol_m3'],label='conservative',lw=.9)
    ax.set_xlabel('PV');ax.set_ylabel('outlet Ca (mol m$^{-3}$)');ax.legend(frameon=False,fontsize=float(style.values['legend_size']),loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2)
    ax=axes[1,2]
    for key,label in [('Ca_mass_relative_error','Ca'),('C_mass_relative_error','C'),('tracer_mass_relative_error','tracer')]:ax.plot(columns['PV'],columns[key],label=label,lw=.8)
    ax.set_xlabel('PV');ax.set_ylabel('relative mass residual');ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));ax.legend(frameon=False,fontsize=float(style.values['legend_size']),loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2)
    for ax,letter in zip(axes[1],'def'):panel_label(ax,letter,style);ax.spines[['top','right']].set_visible(False)
    scope=report.get('model_scope','TEST_ONLY finite Calcite micro-inventory')
    flux_path=source/'diagnostics/flow_flux_applicability.json'
    flux=json.loads(flux_path.read_text()) if flux_path.is_file() else {}
    return _finish(data,style,tmp,'Fig17_Reactive_Transport',fig,title='Thermodynamic three-dimensional reactive transport',
      caption='(a–c) Ca concentration, actual PhreeqcRM pH and mineral inventory fraction at the same saved time, on the same original active geometry and coordinates. If the selected ROI declares no initial mineral inventory, panel (c) is shown as zero and must not be interpreted as observed mineral. (d) Flux-weighted step and pulse response at the explicitly designated physical outlet versus injected PV. (e) Reactive/conservative paired Ca response. (f) Independently recomputed aqueous-plus-mineral element and tracer mass residuals. Display cutaways affect only visibility, never the mass inventory.',
      result=f"The actual {report.get('database_id')} database SHA-256 {report['actual_database']['actual_sha256']} was loaded into the RM instance with return code 0. {report.get('active_independent_chemistry_cells')} independent spatial reaction cells advanced for {report.get('chemistry_steps')} chemistry steps and {report.get('transport_steps')} transport steps to {report.get('final_time_s')} s ({report.get('final_PV')} PV). Scope: {scope}. The paired and whole-inventory validation is retained in the source diagnostic; the diagram is not a natural-mineral identification or a geological calibration.",
      sources=[(source/'fields/reactive_transport.npz','actual spatial thermodynamic fields'),(source/'tables/breakthrough_and_inventory.csv','flux-weighted outlet and inventory ledger'),(source/'diagnostics/reactive_transport_result.json','actual RM database and coupled-loop validation')]+([(flux_path,'parent flux physical applicability')] if flux_path.is_file() else []),
      processing={'parent_flux_applicability':flux,'scene_recipes':recipes,'actual_database':report['actual_database'],'model_scope':scope,'mineral_inventory_defined':mineral_inventory_defined,'final_time_s':report.get('final_time_s'),'final_PV':report.get('final_PV'),
                  'chemistry_steps':report.get('chemistry_steps'),'transport_steps':report.get('transport_steps'),'designated_outlet_face':report.get('designated_outlet_face'),'selected_database':report.get('database_id')},
      arrays=[('actual RM pH',fields['pH'][active]),('Ca concentration',fields['Ca_mol_m3'][active])],variables=['Ca (mol/m³)','pH','mineral mol/mol_initial','PV','relative mass residual'],
      units={'Ca':'mol/m^3','pH':'-','inventory_fraction':'-','time':'s'},
      limitations=[scope,'Specified reconstructed/projected density-weighted flux is not native LBM face flux; physical accuracy remains pending refinement and breakthrough comparison. Chemical mass closure alone does not validate that flux.','Each declared chemical inventory is TEST_ONLY unless independently calibrated; no natural mineral identity is inferred.','Only the selected database, temperature/salinity and model applicability are represented.'],rows=rows,status='TEST_ONLY')

def flow_availability(data):
    from project_results.dependencies import artifact_validity
    data.field_run();field=data._field['npz'];meta=data._field['meta'];source=data._field['meta_path'].parent.parent
    manifest=data.store.read_manifest(data.project_id,source.name);relative=field.relative_to(source).as_posix()
    record=next((a for a in manifest.get('artifacts',[]) if a.get('path')==relative),None)
    expected=record.get('sha256') if record else (meta.get('field_sha256') or meta.get('arrays_sha256'))
    if not isinstance(expected,str) or sha256(field)!=expected:raise ValueError('field artifact content-hash binding is missing or changed')
    current=artifact_validity(data.project_dir,field)
    if not current['valid']:raise ValueError(current['reason'])
    contract=meta.get('coordinate_contract',{});axis=contract.get('flow_axis_original')
    if not isinstance(axis,str) or len(axis)!=2 or axis[0] not in 'xyz' or axis[1] not in '+-':raise ValueError('driving axis/face contract is missing')
    coordinate=meta.get('coordinate_validation') or {}
    path=(source/coordinate.get('evidence','missing_coordinate_evidence')).resolve()
    if coordinate.get('passed') is not True or source.resolve() not in path.parents or not path.is_file():raise ValueError('independent A/native/field coordinate evidence is required')
    proof=json.loads(path.read_text());checks=proof.get('checks') or {}
    if proof.get('passed') is not True or not checks or not all(v is True for v in checks.values()):raise ValueError('coordinate evidence did not pass')
    numerical=meta.get('numerical_validation') or meta.get('flow_validation') or {};numeric=numerical
    if numerical.get('evidence'):
        npth=(source/numerical['evidence']).resolve()
        if source.resolve() not in npth.parents or not npth.is_file():raise ValueError('numerical evidence missing')
        numeric=json.loads(npth.read_text())
    nchecks=numeric.get('checks') or {}
    passed=numerical.get('passed') is True and numeric.get('passed') is True and bool(nchecks) and all(v is True for v in nchecks.values())
    return source,{'status':'RESEARCH_QC_PASSED' if passed else 'DIAGNOSTIC_ONLY','coordinate_checks':checks,'numerical_checks':nchecks,'coordinate_evidence':coordinate['evidence'],'numerical_passed':passed}
