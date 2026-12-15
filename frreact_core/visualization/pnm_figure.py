"""Actual uncalibrated OpenPNM model comparison; distinct from structural validity."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors,cm
from .figure_data import sha256
from .figures_v190 import _finish
from .figure_layout import panel_label

def comparison(data):
 rid=data.run_manifest().get('parameters',{}).get('pnm_comparison_source_run_id') or data.run_id
 root=data.store.run_dir(data.project_id,rid);report=json.loads((root/'diagnostics/PNM_LBM_comparison.json').read_text());manifest=data.store.read_manifest(data.project_id,rid)
 if report.get('execution')!='COMPLETED' or report.get('OpenPNM_executed') is not True or report.get('idealized_formula_and_port_benchmarks_passed') is not True:raise ValueError('Actual OpenPNM execution and conduit/port benchmarks required')
 for relative in ['diagnostics/PNM_LBM_comparison.json','diagnostics/conduit_benchmarks.json','fields/whole_window.npz','fields/central_segment.npz']:
  p=root/relative;rec=next((r for r in manifest['artifacts'] if r['path']==relative),None)
  if rec is None or sha256(p)!=rec['sha256']:raise ValueError('PNM calculation evidence unregistered or changed: '+relative)
 for relative,expected in report['source_input_hashes'].items():
  p=data.project_dir/relative
  if not p.is_file() or sha256(p)!=expected:raise ValueError('PNM/LBM source input changed: '+relative)
 return root,report

def build_comparison(data,style,tmp,run):
 root,report=comparison(data);rows=[]
 for r in report['comparisons']:
  rows.append({'measurement':r['measurement'],'PNM_K_m2':r['K_m2'],'LBM_K_m2':r['LBM_conditional_K_m2'],'PNM_to_LBM_ratio':r['PNM_to_LBM_ratio'],'relative_difference_to_LBM':r['relative_difference_to_LBM'],'length_m':r['length_m'],'gross_area_m2':r['gross_area_m2'],'delta_p_Pa':r['delta_p_Pa'],'OpenPNM_Qin_m3_s':r['Qin_m3_s'],'OpenPNM_Qout_m3_s':r['Qout_m3_s']})
 with np.load(root/'fields/whole_window.npz',allow_pickle=False) as z:a={k:np.asarray(z[k]) for k in z.files}
 fig,axes=plt.subplots(1,2,figsize=style.size_inches);fig.subplots_adjust(left=.10,right=.96,bottom=.30,top=.90,wspace=.37)
 x=np.arange(len(rows));axes[0].bar(x-.17,[r['PNM_K_m2'] for r in rows],width=.32,color='#E69F00',label='digital cylinder PNM');axes[0].bar(x+.17,[r['LBM_K_m2'] for r in rows],width=.32,color='#0072B2',label='voxel LBM');axes[0].set_xticks(x,['whole window','central segment']);axes[0].set_ylabel('conditional K (m$^2$)');axes[0].ticklabel_format(axis='y',style='sci',scilimits=(0,0));axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=float(style.values['legend_size']));panel_label(axes[0],'a',style)
 xyz=a['coords_m']*1e3;p=a['pressure_Pa'];valid=np.isfinite(p);c=a['conns'];live=valid[c].all(axis=1)
 for conn in c[live]:axes[1].plot(xyz[conn,1],xyz[conn,2],color='#BBBBBB',lw=.35,zorder=1)
 axes[1].scatter(xyz[valid,1],xyz[valid,2],c=p[valid],s=6,cmap=style.values['diverging_palette'],zorder=2)
 axes[1].set_xlabel('registered node y (mm)');axes[1].set_ylabel('registered node z (mm)');axes[1].set_aspect('equal',adjustable='box');panel_label(axes[1],'b',style)
 fig.canvas.draw();cax=fig.add_axes([.60,.13,.35,.015]);cb=fig.colorbar(cm.ScalarMappable(norm=colors.Normalize(float(p[valid].min()),float(p[valid].max())),cmap=style.values['diverging_palette']),cax=cax,orientation='horizontal');cb.set_label('PNM pressure difference (Pa)',fontsize=float(style.values['axis_label_size']))
 for ax in axes:ax.spines[['top','right']].set_visible(False)
 return _finish(data,style,tmp,'Fig03d_PNM_LBM_Comparison',fig,title='Uncalibrated cylindrical PNM / LBM comparison',
 caption='(a) Actual OpenPNM StokesFlow calculations versus qualified voxel LBM for the same original-coordinate whole-window and central measurement control volumes, gross area and measurement-plane lengths. (b) Orthogonal yz projection of solved whole-window model nodes and straight virtual conduit connections, coloured by computed relative pressure; these lines do not assert real straight channels. Boundary nodes are registered to actual measurement planes. No radius or conductance was fitted to LBM.',
 result='Actual OpenPNM '+report['OpenPNM_version']+' execution and idealized formula/port benchmarks completed. '+json.dumps(rows)+'. The retained large mismatch is evidence against treating this digital cylindrical approximation as validated hydraulic geometry.',
 sources=[(root/'diagnostics/PNM_LBM_comparison.json','actual uncalibrated OpenPNM comparison'),(root/'diagnostics/conduit_benchmarks.json','idealized conduit/port benchmarks'),(root/'fields/whole_window.npz','actual model nodes, conductances and solved pressures'),(root/'fields/central_segment.npz','independently cropped central model')],
 processing={'OpenPNM_executed':True,'physical_hydraulic_validation':False,'fitted_to_LBM':False,'definitions':report['definitions'],'comparisons':rows,'validation_checks':{'executed':True,'idealized_formula_ports':True,'input_hashes':True}},
 arrays=[('PNM K',np.array([r['PNM_K_m2'] for r in rows])),('LBM K',np.array([r['LBM_K_m2'] for r in rows]))],variables=['PNM K','LBM K','original yz','model pressure'],units={'K':'m2','coordinates':'mm','pressure':'Pa'},limitations=report['limitations'],rows=rows,status='TEST_ONLY')
