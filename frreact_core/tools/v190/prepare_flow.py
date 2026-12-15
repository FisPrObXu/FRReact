"""Project-owned original-coordinate field preparation and explicit FV flux reconstruction."""
from pathlib import Path
import csv,json,re,sys
import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from tools.v190.coordinate_contract import restore_native,hash_file,read_vti
from tools.v190.numerical_contract import convergence_audit, validation_levels, volume_flux_audit, water_fraction_grid
from project_results import ProjectResultStore
from visualization.figure_data import ProjectFigureData


def conservative_faces(active,v,rho,spacing,flow_axis):
 """Minimum-norm shared-face projection, including explicitly measured boundary change.

 Raw volume and density-weighted fluxes remain intact. This is a declared FV
 reconstruction, not an exported native D3Q19 link flux or a cure for failed LBM.
 """
 from v18.transport import build_face_fluxes
 mass_v=v*rho[...,None]
 rawv=build_face_fluxes(active,v,tuple(spacing),boundary_mode='open')
 raw=build_face_fluxes(active,mass_v,tuple(spacing),boundary_mode='open')
 q=[raw.Qz.copy(),raw.Qy.copy(),raw.Qx.copy()]
 qv=[rawv.Qz.copy(),rawv.Qy.copy(),rawv.Qx.copy()]
 axis_index='zyx'.index(flow_axis)
 for ax in range(3):
  if ax!=axis_index:
   for value in (q[ax],qv[ax]):
    lo=[slice(None)]*3;hi=lo.copy();lo[ax]=0;hi[ax]=-1;value[tuple(lo)]=0;value[tuple(hi)]=0
 n=int(active.sum());idx=np.full(active.shape,-1,int);idx[active]=np.arange(n)
 row_chunks=[];col_chunks=[];val_chunks=[];diagonal=np.zeros(n);degree=np.zeros(n)
 div=np.zeros(active.shape)
 for ax,faces in enumerate(q):
  div+=np.diff(faces,axis=ax)
  sl=[slice(None)]*3;sr=sl.copy();sl[ax]=slice(None,-1);sr[ax]=slice(1,None)
  ia=idx[tuple(sl)];ib=idx[tuple(sr)];hit=(ia>=0)&(ib>=0);a=ia[hit];b=ib[hit]
  row_chunks.extend([a,b]);col_chunks.extend([b,a]);val_chunks.extend([-np.ones(len(a)),-np.ones(len(a))]);np.add.at(diagonal,a,1);np.add.at(diagonal,b,1)
  if ax==axis_index:
   for side in (0,-1):
    ids=np.take(idx,side,axis=ax);ids=ids[ids>=0];diagonal[ids]+=1;degree[ids]+=1
 rows_all=np.concatenate(row_chunks) if row_chunks else np.empty(0,np.int64)
 cols_all=np.concatenate(col_chunks) if col_chunks else np.empty(0,np.int64)
 values_all=np.concatenate(val_chunks) if val_chunks else np.empty(0,np.float64)
 del row_chunks,col_chunks,val_chunks
 mat=sparse.coo_matrix((values_all,(rows_all,cols_all)),shape=(n,n)).tocsr()
 del rows_all,cols_all,values_all
 ncc,cc=csgraph.connected_components(mat,directed=False)
 boundary_components=np.unique(cc[degree>0]);_,roots=np.unique(cc,return_index=True)
 for comp,root in enumerate(roots):
  if comp not in boundary_components:diagonal[root]+=1
 L=mat+sparse.diags(diagonal)
 scale=max(float(np.max(np.abs(div))),1e-30)
 rhs=div[active]/scale
 if n > 1_500_000:
  from scipy.sparse.linalg import cg
  diag=np.asarray(L.diagonal(),dtype=np.float64)
  M=sparse.diags(1.0/np.where(diag>0,diag,1.0))
  potential,info=cg(L,rhs,rtol=1.0e-7,atol=0.0,maxiter=5000,M=M)
  if info!=0:
   raise ValueError(f'conservative flux projection did not converge (CG info={info}, n={n}); '
                    'use a smaller ROI or release memory before retrying')
 else:
  potential=spsolve(L,rhs)
 potential=potential*scale
 phi=np.zeros(active.shape);phi[active]=potential
 projected=[]
 for ax,faces in enumerate(q):
  out=faces.copy();left=[slice(None)]*3;right=left.copy();middle=left.copy()
  left[ax]=slice(None,-1);right[ax]=slice(1,None);middle[ax]=slice(1,-1)
  hit=active[tuple(left)]&active[tuple(right)]
  out[tuple(middle)]-=np.where(hit,phi[tuple(left)]-phi[tuple(right)],0)
  if ax==axis_index:
   lo=[slice(None)]*3;hi=lo.copy();lo[ax]=0;hi[ax]=-1
   out[tuple(lo)]+=np.take(phi,0,axis=ax)*np.take(active,0,axis=ax)
   out[tuple(hi)]-=np.take(phi,-1,axis=ax)*np.take(active,-1,axis=ax)
  projected.append(out)
 flat=np.concatenate([v.ravel() for v in q]);new=np.concatenate([v.ravel() for v in projected]);vol=np.concatenate([v.ravel() for v in qv])
 after=sum(np.diff(f,axis=ax) for ax,f in enumerate(projected))
 report={'definition':'shared-face arithmetic reconstruction of rho_lattice*u; volumetric-equivalent flux at reference density; minimum-norm conservative projection on original 6-face active topology',
  'native_face_flux':False,'cell_velocity_unchanged':True,'geometry_unchanged':True,
  'relative_L1_change':float(np.abs(new-flat).sum()/max(np.abs(flat).sum(),1e-30)),
  'relative_L2_change':float(np.linalg.norm(new-flat)/max(np.linalg.norm(flat),1e-30)),
  'density_weighting_relative_L2':float(np.linalg.norm(flat-vol)/max(np.linalg.norm(vol),1e-30)),
  'max_cell_net_flux_before_m3_s':float(np.max(np.abs(div[active]))),'max_cell_net_flux_after_m3_s':float(np.max(np.abs(after[active]))),
  'boundary_changes':{},'physical_discretization_validation':'PENDING_REFINEMENT_AND_BREAKTHROUGH_COMPARISON; small divergence alone is not validation'}
 for side,name in [(0,'inlet'),(-1,'outlet')]:
  a=float(np.take(q[axis_index],side,axis=axis_index).sum());b=float(np.take(projected[axis_index],side,axis=axis_index).sum())
  report['boundary_changes'][name]={'raw_density_weighted_m3_s':a,'projected_m3_s':b,'relative_change':abs(b-a)/max(abs(a),1e-30)}
 arrays={}
 for ax,k in enumerate('zyx'):
  arrays['Q'+k]=projected[ax];arrays['raw_Q'+k]=q[ax];arrays['raw_volume_Q'+k]=qv[ax]
 return arrays,report


def raw_face_fluxes(active,v,rho,spacing,flow_axis):
 """Export reconstructed shared-face fluxes without a global projection.

 Large 400^3 M1 fields have tens of millions of active nodes; the global
 minimum-norm projection can exceed the memory of a direct sparse factorisation.
 Raw volume/density-weighted faces are kept explicitly and marked as such.
 """
 from v18.transport import build_face_fluxes
 mass_v=v*rho[...,None]
 raw=build_face_fluxes(active,mass_v,tuple(spacing),boundary_mode='open')
 volume=build_face_fluxes(active,v,tuple(spacing),boundary_mode='open')
 arrays={}
 for ax,k in enumerate('zyx'):
  arrays['Q'+k]=np.ascontiguousarray(getattr(raw,'Q'+k))
  arrays['raw_Q'+k]=arrays['Q'+k]
  arrays['raw_volume_Q'+k]=np.ascontiguousarray(getattr(volume,'Q'+k))
 report={'definition':'explicit shared-face arithmetic reconstruction of density-weighted cell velocities; no global projection',
  'native_face_flux':False,'projection':'SKIPPED_LARGE_DOMAIN',
  'projection_reason':'global Poisson projection would exceed memory for this active-node count',
  'cell_velocity_unchanged':True,'geometry_unchanged':True,
  'physical_discretization_validation':'PENDING_REFINEMENT_AND_BREAKTHROUGH_COMPARISON; raw face flux is not a conservative projection'}
 return arrays,report


def prepare_run(project_id,run_id,store=None,make_flux=True):
 store=store or ProjectResultStore();project=store.project_dir(project_id);run=store.run_dir(project_id,run_id);m=store.read_manifest(project_id,run_id)
 if m.get('status') in ('RUNNING','QUEUED','QUEUED_WAITING_FOR_SLOT','CANCELLING'):raise ValueError('wait for the flow job to finish before preparing its fields')
 attempt_rel=m.get('solver_attempt_directory') or (m.get('execution') or {}).get('solver_attempt_directory')
 if not attempt_rel:
  raise ValueError('该 run 不是求解 run（缺少 solver_attempt_directory）；请在结果页选择 flow_* 且已完成的流动 run')
 attempt=project/attempt_rel
 summary_path=attempt/'summary.json'
 if not summary_path.is_file():raise ValueError('求解 attempt 缺少 summary.json，不能准备流场：'+str(summary_path))
 summary=json.loads(summary_path.read_text())
 geom=run/'metadata/input_snapshot/geometry.vti';axis=summary['axis']
 sources=sorted(attempt.rglob('*iT*.vtm'),key=lambda p:int(re.search(r'iT(\d+)',p.name)[1]))
 if not sources:raise ValueError('solver exported no native field snapshot')
 label_path=run/'metadata/input_snapshot/labels.vti'
 input_active=None;input_labels=None
 if label_path.is_file():
  input_labels,_,_=read_vti(label_path,'ctpro_flow_label')
  input_active=np.isin(input_labels,[10,20,30])
 fields,active,spacing,origin,coord=restore_native(sources[-1],geom,axis,input_active=input_active)
 porous=bool(input_labels is not None and np.isin(input_labels,[20,30]).any())
 data=ProjectFigureData(project_id,None,root=store.root)
 low=np.rint((origin-np.array(data.origin))/np.array(data.spacing)).astype(int)[::-1];high=low+np.array(active.shape)
 bb=np.column_stack([low,high]).ravel().tolist();sl=tuple(slice(int(a),int(b)) for a,b in zip(low,high))
 try:expected=(data.hydraulic()[sl]==1)&(data.roi_mask()[sl]>0)
 except FileNotFoundError:
  candidate=data.a_root/'arrays/pore_candidate.uint8.raw'
  expected=(np.fromfile(candidate,dtype=np.uint8).reshape(data.shape)[sl]>0)&(data.roi_mask()[sl]>0) if candidate.is_file() else None
  coord['model_scope']='TEST_ONLY candidate binary; not confirmed hydraulic labels' 
 if porous:
  coord['checks']['registered_assignment_equals_native']=bool(np.array_equal(input_active,active))
  coord['checks']['assignment_on_original_A_lattice']=expected is not None and expected.shape==active.shape
  coord['model_scope']='M1 resolved plus explicitly assigned porous classes; A resolved-void mask remains unchanged, active flow domain differs by declared model'
 else:
  coord['checks']['A_window_matches_native']=expected is not None and bool(np.array_equal(expected,active))
 coord['checks']['input_origin_on_A_grid']=bool(np.allclose(np.array(data.origin)+low[::-1]*data.spacing,origin,atol=1e-12,rtol=0))
 coord['passed']=all(coord['checks'].values());coord['bbox_zyx']=bb
 store.save_diagnostic(project_id,run_id,'coordinate_validation.json',coord)
 if not coord['passed']:raise ValueError('coordinate validation failed: '+str(coord['checks']))
 v=fields['physVelocity'];p=fields['physPressure'];rho=fields['density']
 arrays={'active_mask':active,'velocity_m_s':v,'pressure_Pa':p,'density_lattice':rho,'density_kg_m3':rho*summary['rho_kg_m3'],
         'labels':input_labels.astype(np.uint8) if input_labels is not None else np.where(active,10,40).astype(np.uint8),'spacing_xyz_m':spacing,'origin_xyz_m':origin}
 if porous:
  frozen_job=json.loads((attempt/'job.json').read_text())
  arrays['porosity']=np.where(input_labels==10,1.,np.where(input_labels==20,float(frozen_job['high_phi']),np.where(input_labels==30,float(frozen_job['low_phi']),0.)))
 arrays['porosity']=water_fraction_grid(active,arrays.get('porosity',1.))
 if 'fPop' in fields:arrays['populations_internal_D3Q19']=fields['fPop']
 store.save_field(project_id,run_id,'flow_field.npz',arrays)
 with (attempt/'convergence.csv').open() as f:h=[row for row in csv.DictReader(f)]
 native_checks,relative,criteria,criteria_source=convergence_audit(summary,h)
 ai='zyx'.index(axis);vi='xyz'.index(axis);area=float(np.prod(np.delete(spacing,vi)));planes=[]
 def measure(cell):
  hit=np.take(active,cell,axis=ai);vel=np.take(v[...,vi],cell,axis=ai);den=np.take(rho,cell,axis=ai);pressure=np.take(p,cell,axis=ai)
  return {'cell':cell,'Q_m3_s':float(vel[hit].sum()*area),'M_kg_s':float((den[hit]*vel[hit]).sum()*area*summary['rho_kg_m3']),'pressure_Pa':float(pressure[hit].mean()) if hit.any() else None}
 planes=[measure(summary[key]) for key in ('k_app_segment_x_min_cell','k_app_segment_x_max_cell')]
 end_planes=[measure(0),measure(active.shape[ai]-1)]
 Q=(planes[0]['Q_m3_s']+planes[1]['Q_m3_s'])/2;dp=(planes[0]['pressure_Pa']-planes[1]['pressure_Pa']) if all(row['pressure_Pa'] is not None for row in planes) else 0.;L=(planes[1]['cell']-planes[0]['cell'])*spacing[vi];A=float(np.prod(np.array(active.shape)[[i for i in range(3) if i!=ai]])*area)
 A_effective=summary.get('A_effective_m2',A)
 K=summary['mu_Pa_s']*Q*L/(A_effective*dp) if dp!=0 and A_effective>0 else None
 close=lambda a,b:b is not None and bool(np.isclose(a,b,rtol=2e-5,atol=1e-24))
 checks={'coordinate_contract':coord['passed'],**native_checks,
  'field_Qin_matches_native':close(planes[0]['Q_m3_s'],summary['Qin_m3_s']),
  'field_Qout_matches_native':close(planes[1]['Q_m3_s'],summary['Qout_m3_s']),
  'field_mass_in_matches_native':close(planes[0]['M_kg_s'],summary['mass_flux_in_kg_s']),
  'field_mass_out_matches_native':close(planes[1]['M_kg_s'],summary['mass_flux_out_kg_s']),
  'independent_K_matches':K is not None and summary['k_app_segment_m2'] is not None and close(K,summary['k_app_segment_m2']),
  'actual_solver_completed':summary.get('exit_code')==0 and bool(summary.get('solver_completed'))}
 report={'passed':all(checks.values()),'checks':checks,'independent_planes':planes,'independent_sample_end_node_planes':end_planes,'K_segment_m2':K,'native_summary_K_segment_m2':summary['k_app_segment_m2'],
  'whole_window':summary.get('whole_window'),'relative_changes':relative,'mass_imbalance':summary['mass_imbalance'],'volume_flow_imbalance':abs(summary['Qin_m3_s']-summary['Qout_m3_s'])/max(abs(summary['Qin_m3_s']),abs(summary['Qout_m3_s']),1e-30),
  'solver_status':summary['status'],'criteria':criteria,'criteria_source':criteria_source,
  'measurement_scope':'two interior central-segment planes, not pressure-boundary fluxes','A_effective_m2':A_effective,
  'scope':('M1' if porous else 'M0')+' fixed original-coordinate window; not REV, core or experimental K','drive_half_test':'evaluated separately in batch index'}
 report['validation_levels']=validation_levels(checks['actual_solver_completed'],report['passed'])
 store.save_diagnostic(project_id,run_id,'flow_validation.json',report)
 fluxref=None
 if make_flux:
  if int(active.sum()) > 8_000_000:
   fluxes,flux_report=raw_face_fluxes(active,v,rho,spacing,axis)
  else:
   fluxes,flux_report=conservative_faces(active,v,rho,spacing,axis)
  flux_report['volume_flux_audit']=volume_flux_audit(active,[fluxes['raw_volume_Q'+k] for k in 'xyz'],spacing,arrays['porosity'])
  flux_report['raw_reference_density_equivalent_flux_audit']=volume_flux_audit(active,[fluxes['raw_Q'+k] for k in 'xyz'],spacing,arrays['porosity'])
  flux_report['boundary_scope']='outer voxel reconstruction; no native link-integrated boundary flux'
  store.save_field(project_id,run_id,'face_fluxes.npz',fluxes);store.save_diagnostic(project_id,run_id,'flux_reconstruction.json',flux_report);fluxref='fields/face_fluxes.npz'
 meta={'algorithm_hashes':{'coordinate_contract':hash_file(ROOT/'tools/v190/coordinate_contract.py'),'prepare_flow':hash_file(Path(__file__))},'schema':'ctpro-v190-flow-field/1.0','field_sha256':hash_file(run/'fields/flow_field.npz'),
  'coordinate_validation':{'passed':coord['passed'],'evidence':'diagnostics/coordinate_validation.json'},
  'numerical_validation':{'passed':report['passed'],'evidence':'diagnostics/flow_validation.json'},
  'coordinate_contract':{'array_order':'ZYX','velocity_components':'original XYZ','velocity_semantics':'superficial/Darcy in assigned porous labels; pore-fluid velocity in resolved void' if porous else 'resolved pore-fluid velocity','spacing_xyz_m':spacing.tolist(),'origin_xyz_m':origin.tolist(),'flow_axis_original':axis+'+'},
  'water_volume_contract':{'M0_resolved_phi':1.0,'M1_porous_phi':'frozen assignment per voxel','water_volume':'porosity * voxel volume','pore_velocity':'velocity_m_s / porosity on active cells; no second division in flux'},
  'source_native_vtm':sources[-1].relative_to(run).as_posix(),'source_input_geometry':'metadata/input_snapshot/geometry.vti','bbox_zyx':bb}
 store.save_diagnostic(project_id,run_id,'M0_FIELD.json',meta)
 context={**m.get('context',{}),'flow_field':'fields/flow_field.npz','flow_metadata':'diagnostics/M0_FIELD.json','face_flux':fluxref,'bbox_zyx':bb,
  'coordinate_validation':'diagnostics/coordinate_validation.json','flow_validation':'diagnostics/flow_validation.json','coordinate_valid':coord['passed'],'numerical_valid':report['passed'],'validation_levels':report['validation_levels'],
  'flux_definition':'raw_volume_Q* is volume flux; Q* and raw_Q* are reference-density-equivalent reconstructions; none is native D3Q19 link flux'}
 params=m['parameters']
 geometry_source=params.get('geometry_source_run_id') or m.get('context',{}).get('geometry_source_run_id')
 if geometry_source:context['geometry_source_run_id']=geometry_source
 store.update_run(project_id,run_id,context=context,parameters=params,scientific_validity={'state':'NUMERICAL_GATES_PASSED' if report['passed'] else 'DIAGNOSTIC_NOT_CONVERGED','coordinate_contract':coord['passed'],'numerical_checks':checks})
 return {'project_id':project_id,'run_id':run_id,'context':context,'validation':report}
