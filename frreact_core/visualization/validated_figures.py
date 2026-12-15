"""Targeted figure builders gated by hash-bound scientific validation."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from .validation_state import require
from .figure_layout import panel_label


def graph_arrays(data):
    with np.load(data.run_dir/'fields/structural_graph.npz',allow_pickle=False) as z:
        return {k:np.asarray(z[k]) for k in z.files}


def sources(data,group):
    from .engine import _src
    names=['diagnostics/validation_bundle.json','diagnostics/'+group+'_validation.json']
    if group=='graph':names+=['fields/structural_graph.npz','tables/pores.csv','tables/adjacencies.csv']
    if group=='voxel':names+=['fields/voxel_components.npz','tables/voxel_components.csv']
    if group=='conditional_k':names+=['solver/attempt_002/summary.json','solver/attempt_002/convergence.csv',
                                    'diagnostics/window_plan.json','diagnostics/baseline_run_record.json']
    return [_src(data.run_dir/name,Path(name).name) for name in names]


def finish(data,style,tmp,fid,fig,b,state,*,title,caption,result,processing,arrays,variables,units,limitations,rows,group):
    from .engine import _save
    files,texts,ok,bad=_save(fig,tmp,fid,style,('pdf','svg','png'))
    return {'figure':files,'status':state['status'],'title':title,'caption':caption,'result':result,
      'data_sources':sources(data,group),'processing':{'input_mask_hash':b['input_mask_hash'],'validation_checks':state.get('checks',{}),**processing},
      'arrays':arrays,'variables':variables,'units':units,'limitations':limitations,'source_rows':rows,
      'texts':texts,'text_within_canvas':ok,'text_overflow':bad}


def build_voxel(data,style,tmp,run):
    if run.get('parameters',{}).get('geometry_validation') or run.get('parameters',{}).get('geometry_source_run_id'):
        from .figures_v190 import build_voxel as v190_builder
        return v190_builder(data,style,tmp,run)
    from .engine import build_fig03
    b,state=require(data,'Fig03b_Voxel_Connectivity')
    built=build_fig03(data,style,tmp,run)
    v=b['voxel']
    built.update(status=state['status'],title='CT-mask voxel connectivity structure',
      caption='(a) The six largest full-resolution 6-connected resolved-void components, coloured by component. Surfaces are subsampled only for display. (b) Exact original voxel counts of those same components. The sampled CT mask and ROI crop faces define the scope.',
      result=f"The unchanged CT mask contains {v['mask_voxels']:,} resolved-void voxels in {v['components']:,} six-connected components. Independent SciPy/skimage labelling and face-seeded flood fills agree. Spanning: "+str({a:bool(v['faces'][a]['spanning_ids']) for a in 'xyz'})+'. This is a validated structural result for this mask, without a hydraulic claim.',
      limitations=['Specific to this CT segmentation, resolution and 6-neighbour convention; not experimental validation.',
                   'ROI crop faces are not asserted to be physical sample surfaces.',
                   'Surface subsampling is visual only; all counts and face connections use the original full-resolution mask.'])
    built['data_sources']+=sources(data,'voxel')
    built['processing'].update(input_mask_hash=b['input_mask_hash'],validation_checks=v['checks'],counting_stride=1)
    return built


def build_network(data,style,tmp,run):
    if run.get('parameters',{}).get('geometry_validation') or run.get('parameters',{}).get('geometry_source_run_id'):
        from .figures_v190 import build_network as v190_builder
        return v190_builder(data,style,tmp,run)
    import networkx as nx
    fid='Fig03_Pore_Network';b,state=require(data,fid);a=graph_arrays(data)
    fig,axes=plt.subplots(1,2,gridspec_kw={'width_ratios':[1,1.1]})
    fig.subplots_adjust(left=.08,right=.97,bottom=.18,top=.88,wspace=.25)
    regs=a['regions'];z=regs.shape[0]//2
    img=np.ma.masked_where(regs[z]==0,regs[z]%20)
    sx,sy,_=data.spacing
    axes[0].imshow(img,origin='lower',interpolation='nearest',cmap='tab20',extent=(0,regs.shape[2]*sx*1e3,0,regs.shape[1]*sy*1e3),vmin=0,vmax=19)
    axes[0].set_xlabel('x (mm)');axes[0].set_ylabel('y (mm)')
    gc=a['graph_component'];ids=np.flatnonzero(gc==np.argmax(np.bincount(gc)))
    G=nx.Graph();G.add_nodes_from(ids.tolist())
    keep=set(ids.tolist());G.add_edges_from((int(x),int(y)) for x,y in a['throat_conns'] if int(x) in keep)
    pos=nx.spring_layout(G,seed=182,iterations=100)
    nx.draw_networkx_edges(G,pos,ax=axes[1],width=.45,edge_color='#667085')
    nx.draw_networkx_nodes(G,pos,ax=axes[1],node_size=9,node_color='#0072B2')
    axes[1].set_axis_off()
    for ax,letter in zip(axes,'ab'):panel_label(ax,letter,style)
    rows=[{'entity':'pore','id':i+1,'voxels':int(v),'coordination':int(d)} for i,(v,d) in enumerate(zip(a['pore_voxels'],a['degree']))]
    rows += [{'entity':'adjacency','region_a':int(x)+1,'region_b':int(y)+1,'shared_faces':int(n)} for (x,y),n in zip(a['throat_conns'],a['contact_face_count'])]
    return finish(data,style,tmp,fid,fig,b,state,title='Connectivity-preserving structural pore-region graph',
      caption='(a) Full-resolution watershed region labels at the middle z slice, in local physical coordinates; colours cycle between regions. (b) Schematic adjacency graph of the largest original connected component. Each node is a connected watershed pore region; each edge is backed by at least one shared voxel face. Graph positions and node sizes are schematic, not throat paths, lengths or diameters.',
      result=f"{b['graph']['pores']:,} connected pore regions and {b['graph']['edges']:,} shared-face adjacencies exactly conserve {b['voxel']['mask_voxels']:,} mask voxels and {b['graph']['graph_components']:,} original components. All three directional face connections match the voxel result; no virtual boundary nodes or fabricated mask voxels are used.",
      processing={'partition':'masked 6-connected watershed; split peak plateaux and seed every original component','slice_z':z,'displayed_graph_nodes':len(ids),'graph_layout_seed':182,'virtual_boundaries':False},
      arrays=[('pore_volumes',a['pore_volume_m3'])],variables=['region label','region adjacency','x,y (mm)'],units={'length':'mm','adjacency':'count'},
      limitations=['The partition is an algorithm-dependent structural model, not a unique physical pore decomposition.',
                   'Adjacency is validated; throat radius, throat length and tortuosity remain unvalidated.',
                   'No PNM hydraulic conductivity or permeability is inferred.'],rows=rows,group='graph')


def build_statistics(data,style,tmp,run):
    if run.get('parameters',{}).get('geometry_validation') or run.get('parameters',{}).get('geometry_source_run_id'):
        from .figures_v190 import build_statistics as v190_builder
        return v190_builder(data,style,tmp,run)
    fid='Fig04_PNM_Statistics';b,state=require(data,fid);a=graph_arrays(data)
    metrics=b['graph']['metrics']
    available=[m for m in ('pore_volume','coordination') if metrics[m]['passed']]
    if not available:raise ValueError('No independently passed structural statistic')
    fig,axs=plt.subplots(1,len(available),squeeze=False)
    axes=axs.ravel()
    fig.subplots_adjust(left=.10,right=.96,bottom=.22,top=.86,wspace=.40)
    for ax,metric,letter in zip(axes,available,'ab'):
        if metric=='pore_volume':
            ax.hist(np.log10(a['pore_volume_m3']),bins=30,color='#0072B2',edgecolor='white',linewidth=.25)
            ax.set_xlabel(r'log$_{10}$(region volume / m$^3$)')
        else:
            deg,count=np.unique(a['degree'],return_counts=True)
            ax.bar(deg,count,color='#009E73',width=.75)
            ax.set_xlabel('coordination number')
        ax.set_ylabel('region count');panel_label(ax,letter,style)
        ax.spines[['top','right']].set_visible(False)
    rows=[]
    for i in range(len(a['pore_voxels'])):
        row={'region_id':i+1}
        if 'pore_volume' in available:row.update(voxel_count=int(a['pore_voxels'][i]),volume_m3=float(a['pore_volume_m3'][i]))
        if 'coordination' in available:row['coordination']=int(a['degree'][i])
        rows.append(row)
    captions={'pore_volume':'Distribution of exact voxel-based watershed pore-region volumes.',
              'coordination':'Distribution of distinct face-adjacent neighbouring regions, including isolated regions with zero coordination.'}
    caption=' '.join(f'({letter}) '+captions[m] for letter,m in zip('ab',available))
    caption+=' Each metric is accepted independently of hydraulic-network solving. Unvalidated throat and path metrics are not plotted.'
    return finish(data,style,tmp,fid,fig,b,state,title='Validated structural region statistics',caption=caption,
      result=f"Independently accepted metrics: {', '.join(available)}. The partition contains {len(a['pore_voxels']):,} regions and total pore volume {a['pore_volume_m3'].sum():.9e} m³. Metric-specific conservation, connected-region and adjacency tests are retained in graph_validation.json. Throat diameter, throat length and tortuosity remain separate validation tasks.",
      processing={'metrics':metrics,'plotted_metrics':available,'volume_definition':b['graph']['volume_definition'],'coordination_definition':b['graph']['coordination_definition']},
      arrays=[('volume',a['pore_volume_m3'])] if available==['pore_volume'] else [('degree',a['degree'])],
      variables=['region volume (m³)','coordination (count)'],units={'volume':'m^3','coordination':'count'},
      limitations=['Region volume and coordination depend on the declared watershed partition and 6-face connectivity.',
                   *[f"{k}: {v.get('reason','metric-specific gate not passed')}" for k,v in metrics.items() if not v['passed']],
                   'Passing structural statistics does not establish hydraulic throat conductance or network K.'],rows=rows,group='graph')


def build_local_k(data,style,tmp,run):
    from .engine import _read_conv
    fid='Fig05_Local_K_REV';b,state=require(data,fid);k=b['K']
    hist=_read_conv(data.convergence_root()/'attempt_002/convergence.csv')
    fig,axes=plt.subplots(1,2)
    fig.subplots_adjust(left=.10,right=.97,bottom=.25,top=.85,wspace=.42)
    axes[0].plot(hist['steps'],hist['k'],color='#0072B2',lw=.9)
    axes[0].set_xlabel('iteration');axes[0].set_ylabel(r'$k_{\rm segment}$ (m$^2$)')
    kvals=[k['conditional_K_m2'],k['field_reconstruction']['K_m2']]
    axes[1].scatter([0,1],kvals,color=['#0072B2','#009E73'],s=22)
    axes[1].set_xticks([0,1],['summary formula','field planes'],rotation=15)
    axes[1].set_xlim(-.5,1.5);axes[1].set_ylim(0,max(kvals)*1.25)
    axes[1].set_ylabel(r'$k_{\rm segment}$ (m$^2$)')
    for ax,letter in zip(axes,'ab'):
        panel_label(ax,letter,style);ax.spines[['top','right']].set_visible(False)
    rows=[{'entity':'convergence','step':int(s),'K_m2':float(v)} for s,v in zip(hist['steps'],hist['k'])]
    rows += [{'entity':'independent_reconstruction','method':label,'K_m2':float(v)} for label,v in zip(['summary_formula','field_planes'],kvals)]
    rows += [{'entity':'numerical_case',**case} for case in k['sensitivity_cases']]
    built=finish(data,style,tmp,fid,fig,b,state,title='Conditional local permeability of the frozen 64³ M0 window',
      caption='(a) Central-segment apparent permeability convergence for the accepted frozen 64³ M0 attempt 002. (b) Two reconstructions of the same solve: dimensional summary formula and integration of the original velocity/pressure field at z=16 and z=48. These are not independent rock-sample repeats. The gross 64×64 cross-section and central-segment pressure drop are used; the reservoirs are excluded from the measurement length.',
      result=f"Conditional local segment K = {k['conditional_K_m2']:.12e} m² for the stated M0 geometry, fluid and boundary conditions. L={k['length_m']:.12e} m; A={k['gross_area_m2']:.12e} m²; Q={k['Qmean_m3_s']:.12e} m³/s; Δp={k['delta_p_segment_Pa']:.12e} Pa. Independent field reconstruction differs by {k['field_reconstruction']['K_relative_error']:.3e} relative. Three-interval stability, mass balance, Mach and density gates pass. Pressure/reservoir sensitivity cases are retained separately in source_data.csv; they do not increase the independent sample count above one.",
      processing={'numerical_checks':k['checks'],'SI_formula':k['units'],'measurement':k['measurement'],'conditions':k['boundary_conditions'],'field_reconstruction':k['field_reconstruction'],'independent_windows':1,'sensitivity_cases':k['sensitivity_cases']},
      arrays=[('convergence_K',hist['k']),('local_K',kvals)],variables=['iteration','central segment K (m²)'],units={'K':'m^2','Q':'m^3/s','length':'m','pressure':'Pa'},
      limitations=['Conditional on the frozen segmentation, no-slip transverse walls, M0 model and stated fluid/boundary conditions.',
                   'Central-segment local K is not whole-ROI, core-plug, experimental or REV permeability.',
                   'One independent window. SVE and REV are evaluated separately and remain unestablished.'],rows=rows,group='conditional_k')
    from .engine import _src
    data.field_run()
    built['data_sources'] += [_src(data._field['npz'],'independent velocity/pressure field'),_src(data._field['meta_path'],'field coordinate contract')]
    return built
