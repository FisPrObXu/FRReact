"""Conservative chemical-stage updates for the original Darcy voxels."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from geochemistry.v200.simulation import registered_input
from project_results import ProjectResultStore
from project_results.store import _path_lock, _write_json, sha256_file
from project_results.workflow import WorkflowRegistry
from . import history, mineral_basis, project_pipeline as pipeline


def scatter(labels, materials, factor, initial_mol, final_mol, *, allowed, exponent,
            phase_names=tuple(mineral_basis.LEGACY)):
    shape=tuple(n//factor for n in labels.shape)
    assigned=np.array(sorted(map(int,materials)))
    lookup=np.full(256,np.nan)
    lookup[assigned]=[materials[str(i)]['phi'] for i in assigned]
    phi=lookup[labels]
    if not np.isfinite(phi).all() or phi.min()<=0:
        raise ValueError('This fine update needs positive native reference water capacity')
    # Work in units of a native voxel volume. Inputs to this function are
    # coarse phase volumes on that same basis, one column per registered phase.
    dissolve=np.maximum(initial_mol-final_mol,0.)
    precip=np.maximum(final_mol-initial_mol,0.)
    available=phi.copy()
    actual_dissolved=[]
    def lift(value):
        return value.reshape(shape[0],1,shape[1],1,shape[2],1)
    tiled=tuple(v for n in shape for v in (n,factor))
    for j,phase in enumerate(phase_names):
        target=dissolve[:,j].reshape(shape)
        if not np.any(target):
            actual_dissolved.append(0.)
            continue
        fractions=np.zeros(256)
        fractions[assigned]=[(1-materials[str(i)]['phi'])*materials[str(i)]['solid_volume_fractions'].get(phase,0.)
                              for i in assigned]
        owned=fractions[labels]
        native_capacity=history._block_sum(owned,shape,factor)
        if np.any(target>native_capacity+1e-8):
            raise ValueError(f'{phase} dissolution exceeds original fine-cell inventory')
        ratio=np.divide(target,native_capacity,out=np.zeros_like(target),where=native_capacity>0)
        allocation=owned.reshape(tiled)*lift(ratio)
        actual_dissolved.append(float(allocation.sum()))
        available+=allocation.reshape(labels.shape)
    eligible=np.isin(labels,sorted(allowed))
    active=available*eligible
    capacity=history._block_sum(active,shape,factor)
    need=precip.sum(axis=1).reshape(shape)
    if np.any(need>capacity+1e-8):
        raise ValueError('Precipitation exceeds eligible native pore capacity')
    ratio=np.divide(need,capacity,out=np.zeros_like(need),where=capacity>0)
    deposition=(active.reshape(tiled)*lift(ratio)).reshape(labels.shape)
    phi_next=available-deposition
    if phi_next.min() < -1e-12 or phi_next.max() > 1+1e-12:
        raise ValueError('Native water capacity became nonphysical')
    expected=phi.reshape(tiled).sum(axis=(1,3,5)).ravel()+dissolve.sum(axis=1)-precip.sum(axis=1)
    projected=history._block_sum(phi_next,shape,factor).ravel()
    if not np.allclose(projected,expected,rtol=1e-12,atol=1e-9):
        raise ValueError('The native and coarse pore-volume increments disagree')
    # Every product occupies the same fraction of its eligible pore capacity;
    # its voxel-resolved share can be replayed from the coarse per-phase source.
    if not np.isclose(deposition.sum(),need.sum(),rtol=1e-12,atol=1e-9):
        raise ValueError('Precipitated volume failed native integral check')
    lookup[assigned]=[materials[str(i)]['K_m2'] for i in assigned]
    conductivity=lookup[labels]*np.maximum(phi_next/phi,1e-6)**exponent
    return phi_next,conductivity,dict(
        max_coarse_error_voxel=float(np.abs(projected-expected).max()),
        dissolved_voxel=actual_dissolved,precipitated_voxel=precip.sum(axis=0).tolist(),
        total_initial_phi=float(phi.mean()),total_updated_phi=float(phi_next.mean()),
        cell_phi_range=[float(phi_next.min()),float(phi_next.max())],
        placement='Per-phase dissolution proportional to its original local material. All products share eligible water capacity proportionally.')


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('project')
    parser.add_argument('pipeline_job')
    parser.add_argument('stage',type=int)
    parser.add_argument('--ranks',type=int,default=30)
    parser.add_argument('--exponent',type=float,default=3.)
    args=parser.parse_args()
    if not 1<=args.ranks<=30 or not 0<args.exponent<=10 or args.stage<1:
        parser.error('Invalid resource, positive exponent or saved stage index')
    db=ProjectResultStore(software_version='2.5-candidate')
    reg=WorkflowRegistry(db,args.project)
    job=db.read_manifest(args.project,args.pipeline_job)
    if job['scenario_id']!=pipeline.JOB or job['status']!='COMPLETED':
        raise ValueError('Use a completed user-configured run')
    with _path_lock(db.root/'v250_native_compute'):
        cfg=history._read(reg,args.pipeline_job,'diagnostics/project_configuration.json')
        if any(row.get('storage_phi',row['phi'])!=row['phi'] for row in cfg['classes'].values()):
            raise ValueError('Native projection requires a declared mapping from separate storage to hydraulic support')
        validated=pipeline.validate(reg,cfg)
        _,_,ref,mask_ref,raw,_,_,inputs=validated
        out=job['pipeline_outputs']
        grid=out['chemgrid']['run']
        source=out['reactions']['run']
        record=f'fields/stage-{args.stage:02d}/state.npz'
        end_ref,end=registered_input(reg,source,record)
        start_ref,start=registered_input(reg,grid,'fields/initial_grid.npz')
        old=history._read(reg,out['hydraulics']['run'],pipeline.REVIEW)
        factor=cfg['chemistry']['factor']
        native_voxel=float(np.prod(reg.spacing))
        with np.load(start,allow_pickle=False) as a,np.load(end,allow_pickle=False) as b:
            basis=mineral_basis.from_source(a)
            factor_vm=mineral_basis.volumes(basis)/native_voxel
            initial=a['stock_mol']*factor_vm
            final=b['stock_mol']*factor_vm
        run=db.create_run(args.project,scenario_id='v250_fine_feedback_projection',title='原生 PETSc 对应真实反应阶段',
             run_type='flow',status='RUNNING',parameters=dict(stage=args.stage,ranks=args.ranks,source=source,
                     source_run_id=source,exponent=args.exponent),
             input_hashes={ref['path']:ref['sha256'],mask_ref['path']:mask_ref['sha256'],
               f'results/{source}/{record}':end_ref['sha256'],
               f'results/{grid}/fields/initial_grid.npz':start_ref['sha256']})['run_id']
        print(run,flush=True)
        try:
            folder=db.run_dir(args.project,run)/'native'
            folder.mkdir()
            phi,k,budget=scatter(raw,cfg['classes'],factor,initial,final,allowed=set(map(int,cfg['classes'])),
                                  exponent=args.exponent,phase_names=tuple(basis))
            ppath,kpath=folder/'updated_phi.npy',folder/'updated_K_m2.npy'
            np.save(ppath,phi,allow_pickle=False)
            np.save(kpath,k,allow_pickle=False)
            hy=cfg['hydraulics']
            doc=dict(n=reg.shape[0],dx=reg.spacing[0],mu=hy['viscosity_Pa_s'],dp=hy['delta_p_Pa'],
                     native_phi=str(ppath),native_K_m2=str(kpath),source_shape=reg.shape,
                     **pipeline.native_petsc_input(hy))
            conf=folder/'native_input.json'
            _write_json(conf,doc)
            budget.update(voxel_m3=native_voxel,phase_order=list(basis),K_phi_exponent=args.exponent,
                          pressure_difference_Pa=doc['dp'],input_stock_sha256=end_ref['sha256'],
                          reference_flow=old['path'],reference_flow_sha256=old['sha256'],
                          updated_phi_sha256=sha256_file(ppath),updated_K_sha256=sha256_file(kpath),
                          material_identity=pipeline.identity(inputs),placement_scope='Modeled allocation to all declared pore-bearing classes')
            db.save_diagnostic(args.project,run,'fine_projection.json',budget)
            db.update_run(args.project,run,projection_state='COMPLETED',pid=__import__('os').getpid())
            subprocess.run([sys.executable,str(pipeline.HYD/'run_hydraulics.py'),'--project-input',str(conf),
               '--output-dir',str(folder),'--tag',run,'--rtol',str(hy['rtol']),'--ranks',str(args.ranks)],check=True)
            native=folder/f'{run}.npz'
            meta=folder/f'{run}.json'
            updated=json.loads(meta.read_text())
            with np.load(native,allow_pickle=False) as a,np.load(pipeline.ROOT/old['path'],allow_pickle=False) as b:
                before=float(b['qin'])
                after=float(a['qin'])
                change={name:float(np.abs(a[name]/after-b[name]/before).sum()) for name in ('qx','qy','qz')}
            db.save_diagnostic(args.project,run,'fine_feedback_result.json',dict(
                reference_Q_m3_s=before,updated_Q_m3_s=after,fractional_Q_change=after/before-1,
                reference_K_m2=old['solver_metadata']['K_eff'],updated_K_m2=updated['K_eff'],
                normalized_face_l1_difference=change,converged_reason=updated['converged_reason'],
                true_rel_residual=updated['true_rel_residual'],face_array=str(native.relative_to(pipeline.ROOT)),
                face_array_sha256=sha256_file(native),scope='Native PETSc re-solve for first event. Next reactive advection must read these faces.'))
            db.update_run(args.project,run,status='COMPLETED',scientific_validity={'state':'NATIVE_RE_SOLVE_DIAGNOSTIC'})
        except Exception as e:
            db.update_run(args.project,run,status='FAILED',error=str(e))
            raise


if __name__=='__main__':
    main()
