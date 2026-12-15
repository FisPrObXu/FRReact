"""Hash-bound spatial window observations, with rejected and pending cases retained."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
from .figure_data import sha256
from .figures_v190 import _finish
from .figure_layout import panel_label

def observations(data):
    params=data.run_manifest().get('parameters',{})
    rid=params.get('sve_source_run_id') or data.run_id
    root=data.store.run_dir(data.project_id,rid);path=root/'tables/sve_observations.csv'
    with path.open() as stream:rows=list(csv.DictReader(stream))
    summary=json.loads((root/'diagnostics/sve_summary.json').read_text())
    if not rows:raise ValueError('No registered spatial observations')
    accepted=[]
    for r in rows:
        ref=r['source_ref'];proof=None
        if ref:
            p=(data.project_dir/ref).resolve()
            if data.project_dir.resolve() not in p.parents or not p.is_file() or sha256(p)!=r['source_sha256']:raise ValueError('SVE source changed: '+ref)
            proof=json.loads(p.read_text())
        kval=None;kind='missing'
        if r['model_zero']=='True':
            if proof is None or proof.get('model_zero_K_m2')!=0 or set(proof.get('topology',{}))!={'6','18','26'} or any(proof['topology'].values()):raise ValueError('Model-zero proof must rule out all 6/18/26 paths')
            kval=0.;kind='model zero'
        elif r['accepted_segment_K_m2']:
            if r['program_status']!='CONVERGED' or r['coordinate_valid']!='True' or r['numerical_valid']!='True':raise ValueError('Rejected SVE row contains accepted K')
            run=data.store.run_dir(data.project_id,r['run_id']);gate=json.loads((run/'diagnostics/flow_validation.json').read_text())
            if gate.get('passed') is not True or not gate.get('checks') or not all(v is True for v in gate['checks'].values()):raise ValueError('Per-run numerical K gate failed')
            kval=float(r['accepted_segment_K_m2']);kind='accepted'
            if not np.isfinite(kval) or kval<0:raise ValueError('Invalid accepted K')
        elif r['program_status']=='NOT_CONVERGED':kind='numerical rejection'
        elif r['program_status']=='RUNNING':kind='running'
        elif r['program_status']=='QUEUED':kind='queued'
        r=dict(r);r.update(qualified_K_m2=kval,observation_kind=kind);accepted.append(r)
    return root,summary,accepted

def build_sve(data,style,tmp,run):
    root,summary,rows=observations(data)
    fig=plt.figure();gs=fig.add_gridspec(2,3,left=.10,right=.96,bottom=.17,top=.94,hspace=.57,wspace=.35,height_ratios=[1,1.45])
    sizes=sorted({int(r['size_vox']) for r in rows})
    for i,axis in enumerate('xyz'):
        ax=fig.add_subplot(gs[0,i]);rr=[r for r in rows if r['axis']==axis and r['qualified_K_m2'] is not None]
        for r in rr:
            x=int(r['size_vox'])+(int(r['location_index'])-2.5)*.65
            ax.scatter(x,r['qualified_K_m2'],s=17,marker='v' if r['model_zero']=='True' else 'o',color='#009E73' if r['model_zero']=='True' else '#0072B2',linewidths=.4)
        ax.set_yscale('symlog',linthresh=1e-15);ax.set_xticks(sizes);ax.set_xlabel('window size (voxels)');ax.set_title(axis.upper()+' direction',fontsize=float(style.values['axis_label_size']))
        if i==0:ax.set_ylabel('conditional segment K (m$^2$)')
        ax.spines[['top','right']].set_visible(False);panel_label(ax,'abc'[i],style)
    windows=sorted({(int(r['size_vox']),int(r['location_index'])) for r in rows})
    kinds=['accepted','model zero','numerical rejection','running','queued','missing'];colors=['#0072B2','#009E73','#D55E00','#E69F00','#DDDDDD','#FFFFFF']
    matrix=np.full((len(windows),3),5)
    for r in rows:matrix[windows.index((int(r['size_vox']),int(r['location_index']))),'xyz'.index(r['axis'])]=kinds.index(r['observation_kind'])
    ax=fig.add_subplot(gs[1,:]);ax.imshow(matrix,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,6.5),6),aspect='auto',interpolation='nearest')
    ax.set_xticks(range(3),['X','Y','Z']);ax.set_yticks(range(len(windows)),[f'{s}: L{p}' for s,p in windows]);ax.set_ylabel('size: location index');ax.set_xlabel('physical driving direction');panel_label(ax,'d',style)
    fig.legend(handles=[Patch(facecolor=c,label=k) for k,c in zip(kinds,colors)],loc='lower center',bbox_to_anchor=(.53,.015),ncol=3,frameon=False,fontsize=float(style.values['legend_size']))
    qualified=[r for r in rows if r['qualified_K_m2'] is not None]
    return _finish(data,style,tmp,'Fig05b_SVE_REV',fig,title='Spatial finite-window observations; REV unestablished',
      caption='(a-c) Conditional central-segment K by nominal voxel window size and physical driving direction. Small horizontal offsets separate distinct locations at the same size. Circles are independently accepted flow solutions; downward triangles at exactly zero denote unchanged binary models with no path under 6/18/26 connectivity. (d) Every preregistered size/location/direction, including unsuccessful and pending calculations. Symlog axes retain exact zeros. No convergence history is used as a spatial replicate.',
      result=f"{len(rows)} direction-window observations, {len(qualified)} currently qualified values including proven model zeros. REV is not established. {summary.get('overlap','Locations can overlap and are not assumed statistically independent.')}",
      sources=[(root/'tables/sve_observations.csv','hash-bound spatial observations'),(root/'diagnostics/sve_summary.json','batch scope and incomplete outcomes')],
      processing={'validation_checks':{'every_source_hash_matches':True,'accepted_K_numerical_gates':True,'zero_K_topology_proofs':True},'REV_established':False,'program_outcomes':summary.get('program_outcomes'),'window_outcomes':matrix.tolist(),'location_horizontal_offset_voxels':.65,'axis_scale':'symlog, linear threshold 1e-15 m2','qualified_values':len(qualified)},
      arrays=[('qualified segment K',np.array([r['qualified_K_m2'] for r in qualified]))],variables=['conditional segment K','size','physical axis','program outcome'],units={'K':'m2','size':'voxels'},
      limitations=['Distinct locations and overlapping sizes are spatial observations, not assumed independent statistical replicates.','Pressure/reservoir sensitivity is excluded from spatial-repeat counts.','Rejected and missing K values remain null; no REV plateau or confidence interval is asserted.','Model zero applies only to the unchanged binary resolved-void, sealed-side model.'],rows=rows,status='RESEARCH_QC_PASSED')
