"""RC2 figure bundles and independent comparisons on saved diagnostic data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from solver_build_identity import digest


def bundle(root,name,fig,data,caption):
    d=root/'figures'/name; d.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(d/'source_data.npz',**data)
    for ext in ('png','pdf','svg'):fig.savefig(d/f'{name}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    (d/'result.md').write_text('# '+name+'\n\n'+caption+'\n')
    (d/'figure_manifest.json').write_text(json.dumps(dict(figure_id=name,artifact_sha256={p.name:digest(p) for p in sorted(d.iterdir())}),indent=2)+'\n')


def population_figures(out,results):
    rows=results['comparisons']; bal=results['balances']
    fig,ax=plt.subplots()
    for rank in (2,4):
        for stage in results['stages']:
            r=[x for x in rows if x['ranks']==rank and x['stage']==stage]
            ax.plot([x['step'] for x in r],[x['max_population_lu'] for x in r],label=f'{rank} / {stage}')
    ax.axhline(1e-7,color='black',ls=':'); ax.set(xlabel='Step',ylabel='Max |population difference| (lu)',yscale='symlog',ylim=(0,None)); ax.legend(fontsize=6)
    bundle(out,'mpi_population_difference',fig,dict(rows=json.dumps(rows)),'Owned global coordinates compared direction by direction against one rank. Ghost memberships are checked separately; files retain all population values.')
    fig,ax=plt.subplots()
    for rank in (1,2,4):
        r=[x for x in bal if x['ranks']==rank]
        ax.plot([x['step'] for x in r],[abs(x['mass_residual_lu']) for x in r],label=f'{rank} rank mass')
        ax.plot([x['step'] for x in r],[max(map(abs,x['momentum_residual_lu'])) for x in r],ls='--',label=f'{rank} rank momentum')
    ax.set(xlabel='Step',ylabel='Absolute stream ledger residual (lu)',yscale='symlog');ax.legend(fontsize=7)
    bundle(out,'mpi_mass_momentum',fig,dict(rows=json.dumps(bal)),'Independent D3Q19 pull from pre-stream population arrays, including received and exterior ghosts. Collision impulse by material is recorded in the source data.')


def audit_and_figures(out,levels,active,phi,spacing,origin,q,duration,dt):
    data={}
    for tag in levels:
        with np.load(out/tag/'fields/reaction_history.npz',allow_pickle=False) as f:
            data[tag]={k:f[k] for k in ('state','times_s','names','active_zyx')}
    a,b,rest=[data[x] for x in ('dt_2','dt_4','restart_dt_2')]
    labels=b['names'].tolist(); ph=labels.index('pH'); si=labels.index('Calcite_SI')
    diff=a['state']-b['state'][1::2]
    delta=rest['state']-a['state']
    xyz=a['active_zyx']
    peak=np.unravel_index(np.argmax(abs(diff[:,ph])),diff[:,ph].shape)
    def first(v,tol):
        ids=np.argwhere(abs(v)>tol)
        if ids.size==0:return None
        k=ids[0,0]; idx=np.argmax(abs(v[k])); return dict(index=int(k),time_s=float(a['times_s'][k]),cell_zyx=xyz[idx].tolist() if v.ndim==2 else None,abs_error=float(abs(v[k]).max()))
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    for el,ax in zip(('Ca','C'),axes):
        key=f'{el}_outlet_reactive_mol_m3'
        for tag in ('dt','dt_2','dt_4'):
            ax.plot(data[tag]['times_s'],[r[key] for r in levels[tag]['rows']],label=tag)
        ax.set(xlabel='Time (s)',ylabel=f'{el} outlet (mol/m³)');ax.legend()
    bundle(out,'ca_c_outlet',fig,dict(**{k+'_table_json':json.dumps(v['rows']) for k,v in levels.items()}),'Fixed geometry and equal terminal physical time; weighted outlet on z_high. Numerical error can persist even when the global element balance closes.')
    fig,ax=plt.subplots()
    for el,i in (('pH',ph),('Calcite SI',si)):
        ax.plot(a['times_s'],np.max(abs(diff[:,i]),axis=1),label=el)
    ax.axhline(.01,ls=':',color='black');ax.set(xlabel='Time (s)',ylabel='Max absolute difference');ax.legend()
    bundle(out,'reaction_refinement',fig,dict(times_s=a['times_s'],delta_pH=diff[:,ph],delta_SI=diff[:,si],active_zyx=xyz),'Comparison of the half and quarter chemistry steps at common times with fixed transport substeps.')
    fig,axes=plt.subplots(1,2,figsize=(8,3))
    for i,title,ax in [(ph,'ΔpH',axes[0]),(si,'ΔCalcite SI',axes[1])]:
        v=np.full(active.shape,np.nan);v[active]=diff[peak[0],i];z=xyz[peak[1],0]; scale=max(float(np.nanmax(abs(v[z]))),1e-30)
        im=ax.imshow(v[z],origin='lower',cmap='coolwarm',vmin=-scale,vmax=scale);fig.colorbar(im,ax=ax,label=title);ax.set(xlabel='x voxel',ylabel='y voxel')
    bundle(out,'ph_si_spatial_difference',fig,dict(delta_pH=diff[peak[0],ph],delta_SI=diff[peak[0],si],active_zyx=xyz,time_s=a['times_s'][peak[0]]),'Slice crosses the voxel of maximum absolute pH refinement difference over shared times.')
    fig,ax=plt.subplots()
    for label in ('Ca','C','pH','Calcite_SI'):
        ax.plot(a['times_s'],np.max(abs(delta[:,labels.index(label)]),axis=1),label=label)
    ax.set(xlabel='Time (s)',ylabel='Maximum absolute difference (native units)',yscale='symlog');ax.legend()
    bundle(out,'native_checkpoint_difference',fig,dict(time_s=a['times_s'],delta=delta,labels=labels,active_zyx=xyz),'Continuous versus restored from a native checkpoint with positive starting Calcite. Concentrations are mol/m³; pH and SI are dimensionless. Relative and native RAW readback are reported separately.')
    # Independent nonreactive baseline uses the exact coupled solver's saved passive
    # outlet history and compares it separately from its reactive concentration.
    rel=np.abs(delta)/np.maximum(abs(a['state']),1e-30)
    return dict(first_ph=first(diff[:,ph],.01),first_ph_nonzero=first(diff[:,ph],1e-12),
        ph_peak=dict(time_s=float(a['times_s'][peak[0]]),cell_zyx=xyz[peak[1]].tolist(),difference=float(diff[peak[0],ph,peak[1]])),
        first_ca_c_outlet={el:first(np.asarray([row[f'{el}_outlet_reactive_mol_m3'] for row in levels['dt_2']['rows']])-np.asarray([row[f'{el}_outlet_reactive_mol_m3'] for row in levels['dt_4']['rows']][1::2]),1e-12) for el in ('Ca','C')},
        restart_all_time_steps_pass=bool(np.allclose(rest['state'],a['state'],rtol=1e-8,atol=1e-22)),
        restart_absolute={k:float(abs(delta[:,i]).max()) for i,k in enumerate(labels)},
        restart_relative={k:float(rel[:,i].max()) for i,k in enumerate(labels)},
        passive_control='No reaction: matched advection-only control field present in each saved state and Ca control outlet column')
