"""Register verified transient OpenLB forcing for an existing project."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from geochemistry.v200.simulation import registered_input
from geochemistry.v200.structure import load_layer, roi_bounds
from project_results.store import ProjectResultStore, _path_lock, sha256_file
from project_results.workflow import WorkflowRegistry

from . import history, mineral_basis, regional_pipeline
from .openlb_owned_faces import assemble_window_step, qualify_trial
from .openlb_reflection import read_reflection_step, verify_reflection_step
from .water_regions import WaterRegions


SCHEMA = 'frlbm.measured-openlb-grid/1'
FIELD = 'fields/initial_grid.npz'
DIAGNOSTIC = 'diagnostics/initial_grid.json'
QUALIFICATION = 'diagnostics/openlb_native_preflight.json'
GRAPH_FIELDS = ('internal_from', 'internal_to', 'internal_q_m3_s',
                'boundary_cell', 'boundary_face', 'boundary_outward_q_m3_s',
                'diffusion_endpoints', 'diffusion_m3_s')


def read(path):
    return json.loads(path.read_bytes())


def qualified_source(reg, source_run):
    """Read the original worker record with all capture paths inside that run."""
    source = reg.store.read_manifest(reg.project_id,source_run)
    if source['status']!='COMPLETED':
        raise ValueError('Choose a completed native OpenLB qualification')
    ref, file = registered_input(reg,source_run,QUALIFICATION)
    record = read(file)
    if record.get('status')!='PASSED' or not record.get('reflection'):
        raise ValueError('This native source has no verified transient wall and storage ledger')
    owner = reg.store.run_dir(reg.project_id,source_run).resolve()
    case = (owner / record['case']).resolve()
    if not case.is_relative_to(owner / 'solver' / 'openlb_native_preflight'):
        raise ValueError('Native OpenLB capture must be inside its project result')
    summary_path = case/'summary.json'
    if sha256_file(summary_path)!=record['native_summary_sha256']:
        raise ValueError('Native OpenLB summary changed after qualification')
    summary = read(summary_path)
    if (summary['axis']!='x' or summary['internal_to_original_index']!=[0,1,2]
            or summary['mpi_ranks']!=record['mpi_ranks']):
        raise ValueError('Unexpected axis order or MPI identity in the recorded native source')
    return case, summary, record, ref


def qualification_frames(case, summary, record):
    """Yield verified native arrays one time step at a time, with owner hashes."""
    first = summary['iterations']
    primary, reflection = record['steps'], record['reflection']['steps']
    if (not primary or len(primary)!=len(reflection)
            or record['first_step']!=first or record['last_step']!=first+len(primary)-1):
        raise ValueError('Qualification does not describe a contiguous native window')
    for index,(frame,wall) in enumerate(zip(primary,reflection,strict=True)):
        step=first+index
        directory=case if index==0 else case/'native_face_window'/f'step_{step}'
        manifest=directory/'native_faces_manifest.json'
        if frame['step']!=step or wall['step']!=step or sha256_file(manifest)!=frame['manifest_sha256']:
            raise ValueError('Qualified native frame list changed')
        capture=read(manifest)
        qualify_trial(summary,capture,expected_step=step)
        material,_,_,hashes,(_,_,delta)=assemble_window_step(directory,capture)
        if hashes!=frame['shards_sha256']:
            raise ValueError('Qualified native face shards changed')
        faces,terms,shas=read_reflection_step(directory,capture,hashes)
        if shas!=wall['reflection_shards_sha256']:
            raise ValueError('Qualified native wall storage changed')
        sample=(slice(1,-1),)*3
        delta=delta[sample]
        verify_reflection_step(faces,terms,delta)
        yield step,material[sample],faces,delta+terms[-1]-terms[0]


def build_grid(reg, source_run, config, material_ids):
    """Bind the native geometry and project every measured frame conservatively."""
    if config['layer']!='phase':
        raise ValueError('Measured OpenLB uses the declared original structural classes')
    phase_ref,classes=load_layer(reg,'phase')
    mask_ref,mask=load_layer(reg,'roi')
    if config['classification_version']!=phase_ref['sha256']:
        raise ValueError('Original project classification no longer matches the selection')
    bounds=roi_bounds(reg.shape,config['regional_bounds_zyx'])
    selected=tuple(slice(*span) for span in bounds)
    if not np.all(mask[selected]):
        raise ValueError('Measured OpenLB crop extends outside the registered ROI')
    coord=regional_pipeline.coordinates(reg,bounds)
    case, summary, record, ref=qualified_source(reg,source_run)
    shape=tuple(reversed(summary['sample_shape_zyx_internal']))
    dx,dt,rho=(float(summary[k]) for k in ('dx_m','dt_s','rho_kg_m3'))
    if (tuple(coord['shape_zyx'])!=shape or not np.array_equal(coord['spacing'],[dx]*3)
            or not np.array_equal(np.asarray(coord['direction']).reshape(3,3),np.eye(3))
            or not np.allclose(coord['origin'],summary['sample_world_origin_m_xyz'],rtol=0,atol=dx*1e-8)):
        raise ValueError('Selected project coordinates differ from the measured native OpenLB crop')
    hydro=config['hydraulics']
    for key,solver_key in (('delta_p_Pa','delta_p_applied_Pa'),('viscosity_Pa_s','mu_Pa_s'),
                           ('density_kg_m3','rho_kg_m3')):
        if hydro[key]!=summary[solver_key]:
            raise ValueError('Hydraulic forcing differs from the measured OpenLB source: '+key)
    members=classes[selected]
    declared=config['classes']
    observed=set(map(str,np.unique(members)))
    if not observed<=set(material_ids)<=set(declared):
        raise ValueError('Declare native OpenLB materials for each class inside the measured crop')
    if any(type(v) is not int or v not in (0,1,2,5,6,7,8) for v in material_ids.values()):
        raise ValueError('Invalid native OpenLB material ID')
    chem=config['chemistry']
    factor=chem['factor']
    if type(factor) is not int or factor<1 or any(n%factor for n in shape):
        raise ValueError('The reaction grid must divide the measured OpenLB crop')
    knobs=regional_pipeline.normalize(chem['regional_transport'])
    pitch=np.repeat(dx,3)
    basis=mineral_basis.for_config(config)
    phase_names=tuple(basis)
    vm=mineral_basis.volumes(basis)
    phi=np.zeros(shape)
    storage=np.zeros(shape)
    dry=np.zeros(shape)
    expected=np.zeros(shape,dtype='u1')
    fractions={}
    native_phi={1:1.,5:1.,6:1.,7:summary['porous_high_phi'],8:summary['porous_low_phi']}
    native_k={7:summary['porous_high_k_m2'],8:summary['porous_low_k_m2']}
    for k in sorted(observed,key=int):
        mid=material_ids[k]
        row=declared[k]
        where=members==int(k)
        expected[where]=mid
        wet=mid in native_phi
        if row['transport_active'] is not wet or (wet and row['phi']!=native_phi[mid]):
            raise ValueError('Declared pore support or porosity differs from native OpenLB material '+k)
        if mid in native_k and row['K_m2']!=native_k[mid]:
            raise ValueError('Declared permeability differs from native OpenLB material '+k)
        phi[where]=native_phi.get(mid,0.)
        capacity=row.get('storage_phi',row['phi'])
        (storage if wet else dry)[where]=capacity
        fractions[int(k)]=[row['solid_volume_fractions'].get(p,0.) for p in phase_names]
    atlas=WaterRegions.from_mask(phi>0,factor)
    stock=atlas.inventory(storage,members,fractions,vm,dx**3,dry_porosity=dry,spacing_zyx_m=pitch,
                           wall_geometry=knobs['wall_geometry'],wall_fraction=knobs['wall_fraction'])
    components,num=label(phi>0,structure=generate_binary_structure(3,1))
    owners=np.zeros(atlas.count,dtype=np.int32)
    wet=phi>0
    owners[atlas.native_region[wet]]=components[wet]-1
    input_ids={sub['path']:sub['sha256'] for sub in (phase_ref,mask_ref)}
    input_ids['input/import_receipt.json']=sha256_file(reg.receipt_path)
    input_ids[f'results/{source_run}/{ref["path"]}']=ref['sha256']
    budget=[]
    arrays=dict(native_region=atlas.native_region,native_classes=members,regional_cell=atlas.region_cell,
        regional_components=owners,spacing_zyx_m=pitch,phase_names=np.array(phase_names),**stock,
        **mineral_basis.source_fields(basis,config['chemistry']))
    for index,(step,ids,faces,delta) in enumerate(qualification_frames(case,summary,record)):
        np.testing.assert_array_equal(ids,expected,err_msg='Captured OpenLB materials differ from the native project')
        z,y,x=(a*dx**3/dt for a in faces)
        graph,ledger=atlas.graph(phi,pitch,native_faces=(z[1:-1],y[:,1:-1],x[...,1:-1]),
            native_x_outward=np.stack((-x[...,0],x[...,-1])),
            diffusion_m2_s=knobs['diffusion_m2_s'],dispersivity_m=knobs['dispersivity_m'],
            balance_rtol=summary['convergence_criteria']['mass_imbalance_limit'])
        amount=atlas.sum_native(delta)*dx**3*rho
        rates=np.bincount(graph.internal_to,weights=graph.internal_q_m3_s,minlength=atlas.count)
        rates-=np.bincount(graph.internal_from,weights=graph.internal_q_m3_s,minlength=atlas.count)
        rates-=np.bincount(graph.boundary_cell,weights=graph.boundary_outward_q_m3_s,minlength=atlas.count)
        error=float(np.max(abs(rates*dt*rho-amount)))
        if error > 2e-12*max(1,factor**3)*dx**3*rho:
            raise ValueError('Conservative projection does not reproduce measured regional storage')
        prefix=f'frame_{index:06d}_'
        arrays.update({prefix+key:getattr(graph,key) for key in GRAPH_FIELDS})
        arrays[prefix+'storage_kg']=amount
        budget.append(dict(native_step=step,relative_start_s=index*dt,relative_end_s=(index+1)*dt,
                           measured_mass_change_kg=float(amount.sum()),max_storage_residual_kg=error,
                           **ledger))
    meta=dict(model_schema=SCHEMA,project=reg.project_id,native_bounds_zyx=bounds,native_coordinates=coord,
        source_openlb_run=source_run,source_qualification_sha256=ref['sha256'],hydraulic_mpi_ranks=record['mpi_ranks'],
        density_kg_m3=rho,step_duration_s=dt,elapsed_s=len(budget)*dt,
        factor=factor,shape_zyx=atlas.coarse_shape,reactors=atlas.count,water_components=num,
        hydraulic={'backend':'OpenLB measured native window','backend_id':SCHEMA,
                   'flow_run':source_run,'driving_Pa':hydro['delta_p_Pa']},
        class_to_material=material_ids,wall_and_exchange=knobs,frames=budget,**mineral_basis.metadata(basis,config['chemistry']),
        scope='Measured window only, signed directed regional exchanges and independent native storage.')
    return arrays,meta,input_ids


def register(store, project, source_run, config, material_ids):
    """Persist a compact, immutable replay input in the ordinary project store."""
    reg=WorkflowRegistry(store,project)
    arrays,meta,inputs=build_grid(reg,source_run,config,material_ids)
    key=dict(inputs=inputs,registration=meta,classes=config['classes'],
             code=sha256_file(Path(__file__)))
    identity=sha256(json.dumps(key,sort_keys=True,allow_nan=False).encode()).hexdigest()
    with _path_lock(reg.root/'input/openlb_window_registration'):
        for item in store.list_runs(project,verify_dependencies=False):
            if (item['scenario_id']==history.INPUT and item['status']=='COMPLETED'
                    and item['parameters'].get('measured_window_identity')==identity):
                registered_input(reg,item['run_id'],FIELD)
                registered_input(reg,item['run_id'],DIAGNOSTIC)
                return item['run_id']
        run=store.create_run(project,scenario_id=history.INPUT,run_type='analysis',
            title='OpenLB 实测瞬态化学初态',status='RUNNING',input_hashes=inputs,
            parameters=dict(measured_window_identity=identity,source_run_id=source_run))['run_id']
        try:
            store.save_field(project,run,'initial_grid.npz',arrays)
            store.save_diagnostic(project,run,'initial_grid.json',meta|dict(run=run))
            store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'MEASURED_WINDOW_INPUT_VERIFIED'})
        except Exception as error:
            store.update_run(project,run,status='FAILED',error=str(error))
            raise
        return run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project')
    p.add_argument('source_run')
    p.add_argument('configuration',type=Path)
    p.add_argument('--projects-root',type=Path)
    args=p.parse_args()
    spec=read(args.configuration)
    print(register(ProjectResultStore(args.projects_root),args.project,args.source_run,
                   spec['configuration'],spec['material_ids']),flush=True)


if __name__=='__main__':
    main()
