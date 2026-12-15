"""Native-coordinate conditional K and explicit measurement planes."""
import json
import numpy as np
import matplotlib.pyplot as plt
from .figures_v190 import flow_availability,_finish
from .figure_data import sha256
from .figure_layout import panel_label

def local_measurement(data):
 source,state=flow_availability(data)
 manifest=data.store.read_manifest(data.project_id,source.name)
 for relative in ['diagnostics/flow_validation.json','diagnostics/independent_measurement_audit.json','diagnostics/drive_linearity.json']:
  p=source/relative
  if not p.is_file():continue
  rec=next((r for r in manifest.get('artifacts',[]) if r.get('path')==relative),None)
  if rec is None or sha256(p)!=rec['sha256']:raise ValueError('Local K evidence hash changed or unregistered: '+relative)
 if not state['numerical_passed']:raise ValueError('Conditional K requires all independent flow gates')
 proof=json.loads((source/'diagnostics/flow_validation.json').read_text())
 audit_path=source/'diagnostics/independent_measurement_audit.json'
 audit=json.loads(audit_path.read_text()) if audit_path.is_file() else None
 if audit and (audit.get('passed') is not True or not all(v is True for v in audit.get('checks',{}).values())):raise ValueError('Independent measurement audit failed')
 return source,proof,audit

def build_local_k(data,style,tmp,run):
 source,proof,audit=local_measurement(data);meta=data._field['meta'];contract=meta['coordinate_contract'];axis=contract['flow_axis_original'][0];ia='xyz'.index(axis)
 spacing=np.asarray(contract['spacing_xyz_m']);origin=np.asarray(contract['origin_xyz_m'])
 pp=proof['independent_planes'];whole=proof['whole_window'];central_K=float(proof['K_segment_m2']);whole_K=float(whole['K_m2'])
 plane_indices=[int(whole['planes_internal_x'][0])]+[int(p['cell']) for p in pp]+[int(whole['planes_internal_x'][1])]
 # Native driving coordinate has already been independently restored to the original axis.
 positions=origin[ia]+np.array(plane_indices)*spacing[ia]
 field=data.m0_arrays();pressure=np.asarray(field['pressure_Pa']);active=np.asarray(field['active_mask']).astype(bool)
 array_axis={'x':2,'y':1,'z':0}[axis]
 plane_pressure=[]
 for idx in plane_indices:
  value=np.take(pressure,idx,axis=array_axis);mask=np.take(active,idx,axis=array_axis);plane_pressure.append(float(np.mean(value[mask])))
 fig,axes=plt.subplots(1,2);fig.subplots_adjust(left=.10,right=.96,bottom=.22,top=.90,wspace=.40)
 axes[0].bar([0,1],[central_K,whole_K],width=.55,color=['#0072B2','#009E73']);axes[0].set_xticks([0,1],['central segment','whole window']);axes[0].set_ylabel('conditional K (m$^2$)');axes[0].ticklabel_format(axis='y',style='sci',scilimits=(0,0));panel_label(axes[0],'a',style)
 axes[1].plot(positions*1e3,plane_pressure,'o-',lw=.8,ms=3,color='#0072B2');axes[1].set_xlabel('measurement-plane '+axis+' (mm)');axes[1].set_ylabel('mean fluid-site pressure (Pa)');panel_label(axes[1],'b',style)
 for ax in axes:ax.spines[['top','right']].set_visible(False)
 rows=[]
 for name,kval,length,dp,qin,qout in [('central_segment',central_K,abs(positions[2]-positions[1]),pp[0]['pressure_Pa']-pp[1]['pressure_Pa'],pp[0]['Q_m3_s'],pp[1]['Q_m3_s']),('whole_window',whole_K,whole['length_m'],whole['delta_p_Pa'],whole['Qin_m3_s'],whole['Qout_m3_s'])]:
  a,b=(1,2) if name=='central_segment' else (0,3)
  rows.append({'measurement':name,'axis':axis,'plane_low_index':plane_indices[a],'plane_high_index':plane_indices[b],'plane_low_m':positions[a],'plane_high_m':positions[b],'length_m':length,'gross_area_m2':whole['gross_area_m2'],'pressure_drop_Pa':dp,'Qin_m3_s':qin,'Qout_m3_s':qout,'K_m2':kval})
 from .numerical_sensitivity import relaxation_evidence
 sensitivity,sensitivity_sources,sensitivity_limits=relaxation_evidence(data,source)
 drive_path=source/'diagnostics/drive_linearity.json';drive=json.loads(drive_path.read_text()) if drive_path.is_file() else None
 sources=[(source/'diagnostics/flow_validation.json','independent SI K and numerical gates'),(data._field['npz'],'coordinate-verified native field'),(data._field['meta_path'],'native field coordinate contract')]
 if audit:sources.append((source/'diagnostics/independent_measurement_audit.json','independent measurement audit'))
 if drive:sources.append((drive_path,'drive sensitivity, not spatial repeat'))
 sources+=sensitivity_sources
 return _finish(data,style,tmp,'Fig05_Local_K_REV',fig,title='Conditional finite-window permeability',
  caption='(a) Conditional central-segment and whole-window Darcy K from the same original-coordinate frozen field, using the corresponding pressure drops, flow rates, gross cross-sectional area and measured node-plane lengths. (b) Actual fluid-site pressure at the first, two internal and final sample node planes in physical coordinates. Reservoirs are excluded. These are distinct measurement definitions within one window, not independent specimens or a REV analysis.',
  result=f"Central K={central_K:.12g} m²; whole-window K={whole_K:.12g} m². All coordinate, convergence, mass, Mach, density and independent SI reconstruction gates pass. Measurement quantities and physical plane coordinates are exported per definition. Independent measurement audit: {bool(audit)}. Drive sensitivity: {json.dumps(drive)}; it is not counted as an independent spatial replicate.",
  sources=sources,processing={'relaxation_sensitivity':sensitivity,'validation_checks':proof['checks'],'measurements':rows,'independent_measurement_audit':audit,'drive_sensitivity':drive,'flow_axis_original':contract['flow_axis_original'],'native_coordinate_gate':meta['coordinate_validation'],'REV_established':False},
  arrays=[('conditional K',np.array([central_K,whole_K])),('measurement-plane pressure',np.array(plane_pressure))],variables=['K','physical measurement plane','fluid-site pressure'],units={'K':'m2','length':'m','area':'m2','pressure':'Pa','Q':'m3/s'},
  limitations=['Conditional binary resolved-void M0 finite window; no core-scale or experimental calibration.','Central and whole-window values use different finite-boundary measurement definitions.','Pressure and reservoir sensitivity are numerical controls, not independent rock samples.','SVE/REV representativeness is evaluated separately from this accepted local K.']+sensitivity_limits,rows=rows)
