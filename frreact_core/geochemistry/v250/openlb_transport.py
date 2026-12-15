"""Qualify archived OpenLB mass faces for steady single-liquid transport."""
import csv
from hashlib import file_digest, sha256
import json

BACKEND = 'openlb_registered'
SCENARIO = 'v250_openlb_steady_transport_source'
QUALIFICATION = 'diagnostics/openlb_qualification.json'
NATIVE_FACES = 'fields/openlb_native_faces.npz'
QUALIFIED = 'QUALIFIED_STEADY_TRANSPORT_INPUT'
HYDRAULIC_CLASS_FIELDS = ('transport_active','phi','K_m2')
STEADY_RESIDUAL_LIMIT = 1e-12

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, spsolve

from .openlb_owned_faces import SCHEMA as OWNED_FACE_SCHEMA, qualify_trial, solver_directory
from .openlb_owned_faces import export as export_owned_faces


def _digest(path):
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def _slices(axis):
    return (tuple(slice(None,-1) if d==axis else slice(None) for d in range(3)),
            tuple(slice(1,None) if d==axis else slice(None) for d in range(3)))


def read_capture(case):
    """Read a steady signed XYZ capture after matching its original solver and trace."""
    evidence=json.loads((case/'spatial_link_evidence.json').read_bytes())
    native_schema=evidence.get('native_capture_schema')
    layout=evidence.get('solver_layout','solver_subdirectory')
    if native_schema is None and layout!='solver_subdirectory':
        raise ValueError('The diagnostic archive uses a solver subdirectory')
    folder=solver_directory(case,layout)
    summary_path=folder/'summary.json'
    summary=json.loads(summary_path.read_bytes())
    criteria=summary['convergence_criteria']
    if (summary['status']!='CONVERGED' or not summary['solver_completed'] or not summary['converged']
            or summary['exit_code']!=0 or evidence['solver_status']!=summary['status']):
        raise ValueError('OpenLB flow has not passed its native convergence checks')
    if (summary['axis']!='x' or summary['internal_to_original_index']!=[0,1,2]
            or summary['transverse_boundary']!='sealed_no_slip' or any(summary['periodicity'])):
        raise ValueError('The adapter needs a non-periodic x-driven capture with sealed sides')
    if (summary['relative_density_change']>criteria['relative_density_max']
            or summary['max_Mach']>criteria['mach_max']
            or summary['mass_imbalance']>criteria['mass_imbalance_limit']
            or summary['Qmean_m3_s']<criteria['q_floor_m3_s']):
        raise ValueError('OpenLB state failed its native mass, flow or low-Mach qualification')
    if not 0.<=evidence['max_abs_stream_mass_residual_lu']<=2e-12:
        raise ValueError('Native per-site streaming balance is out of tolerance')
    path=case/'spatial_faces.npz'
    if _digest(path)!=evidence['output_faces_sha256']:
        raise ValueError('OpenLB projected face artifact changed')
    step=int(evidence['step'])
    # rock3d writes dimsInternal in XYZ despite the historical JSON key.
    zyx=tuple(reversed(summary['sample_shape_zyx_internal']))
    if native_schema is None:
        if step!=summary['iterations']-1:
            raise ValueError('The diagnostic capture must be the qualified terminal OpenLB step')
        ledger_path=folder/'native_link_ledger.csv'
        world_origin=summary.get('sample_world_origin_m_xyz',[0.,0.,0.])
        with ledger_path.open(encoding='utf8',newline='') as stream:
            record=next(row for row in csv.DictReader(stream)
                        if int(row['step'])==step and row['control_volume']=='sample')
        if (int(record['x_first']),int(record['x_last']))!=(0,zyx[2]-1):
            raise ValueError('The independent link budget does not bound the whole declared sample')
        direct=np.array([float(record['link_in_low_lu']),-float(record['link_in_high_lu'])])
    else:
        ledger_path=folder/'native_faces_manifest.json'
        native=json.loads(ledger_path.read_bytes())
        if (native_schema!=OWNED_FACE_SCHEMA or step!=native['step']
                or _digest(ledger_path)!=evidence['native_manifest_sha256']
                or _digest(summary_path)!=evidence['source_summary_sha256']
                or any(evidence[key]!=native[key] for key in (
                    'shape_xyz','extent_xyz','sample_world_origin_m_xyz'))):
            raise ValueError('Owned native face capture metadata changed')
        qualify_trial(summary,native)
        world_origin=native['sample_world_origin_m_xyz']
        live={p.name for p in ledger_path.parent.glob('native_faces_block_*.bin')}
        if live!=set(evidence['input_shards_sha256']) or len(live)!=native['blocks']:
            raise ValueError('Owned native face capture shards no longer match its manifest')
        direct=np.asarray(native['sample_cut_rates_lu'],float)
    for name,checksum in evidence['input_shards_sha256'].items():
        if name!=name.split('/')[-1] or name!=name.split('\\')[-1]:
            raise ValueError('Invalid native population shard name')
        if _digest(folder/name)!=checksum:
            raise ValueError('OpenLB native trace shard changed')
    density=float(summary['rho_kg_m3'])
    pitch=float(summary['dx_m'])
    dt=float(summary['dt_s'])
    if not all(np.isfinite(a) and a>0 for a in (density,pitch,dt)):
        raise ValueError('OpenLB density, spacing or step is invalid')
    conversion=density*pitch**3/dt
    if not np.isclose(conversion,evidence['mass_rate_scale_kg_s'],rtol=1e-12,atol=0.):
        raise ValueError('OpenLB mass conversion does not match the native solver')
    if direct.shape!=(2,) or not np.isfinite(direct).all():
        raise ValueError('Independent native cuts are invalid')
    link_reference=direct*conversion
    with np.load(path,allow_pickle=False) as arrays:
        if (int(arrays['native_step'])!=step or float(arrays['spacing_m'])!=pitch
                or tuple(arrays['lattice_origin_xyz'])!=tuple(evidence['extent_xyz'])
                or arrays['material_zyx'].shape!=tuple(evidence['shape_xyz'][::-1])):
            raise ValueError('Projected field coordinates differ from the native capture')
        start=-np.asarray(arrays['lattice_origin_xyz'][::-1],int)
        stop=start+zyx
        if np.any(start<1) or np.any(stop>=arrays['material_zyx'].shape):
            raise ValueError('Native capture must include complete exterior faces')
        interior=tuple(slice(int(a),int(b)) for a,b in zip(start,stop,strict=True))
        material=arrays['material_zyx'][interior].copy()
        fields=[]
        for axis,key in enumerate('zyx'):
            face=arrays[f'mass_q{key}_kg_s']
            expected=tuple(s-(axis==d) for d,s in enumerate(arrays['material_zyx'].shape))
            if face.shape!=expected or not np.isfinite(face).all():
                raise ValueError(f'Invalid native {key} array')
            segment=list(interior)
            segment[axis]=slice(int(start[axis]-1),int(stop[axis]))
            fields.append(face[tuple(segment)]/density)
    cuts=np.array([fields[2][...,0].sum(),fields[2][...,-1].sum()])*density
    gate=criteria['mass_imbalance_limit']
    disagreement=float(np.max(abs(cuts-link_reference))/np.max(abs(link_reference)))
    if np.any(link_reference<=0) or disagreement>gate:
        raise ValueError('Projected sample cut fluxes disagree with direct native population links')
    # The fluid-site material numbers follow the native rock3d model.
    phi=np.zeros(material.shape)
    for number,portion in ((1,1.),(7,summary['porous_high_phi']),(8,summary['porous_low_phi'])):
        phi[material==number]=portion
    if (np.any(~np.isin(material,(0,1,2,5,6,7,8))) or np.any((phi<0)|(phi>1))
            or np.count_nonzero(phi)!=summary['fluid_points']):
        raise ValueError('Captured native sample does not match the solver water support')
    return phi, material, fields, dict(density_kg_m3=density,dx_m=pitch,dt_s=dt,step=step,
        gate=gate,whole_sample_native_direct_kg_s=link_reference.tolist(),
        whole_sample_projected_kg_s=cuts.tolist(),relative_plane_disagreement=disagreement,
        scope='Native archived OpenLB; m3/s on the solver reference-density basis.',
        source_faces_sha256=evidence['output_faces_sha256'],
        source_summary_sha256=_digest(summary_path),
        source_link_ledger_sha256=_digest(ledger_path),native_capture_schema=native_schema,
        solver_layout=layout,sample_world_origin_m_xyz=world_origin)


def _flow_divergence(fields, reference):
    """Wet-site outflow minus inflow, plus the signed balance of both x ports."""
    shape=fields[0].shape
    div=np.zeros((shape[0]-1,*shape[1:]))
    for axis,field in enumerate(fields):
        low,high=_slices(axis)
        div+=field[high]
        div-=field[low]
    div/=reference
    ports=(fields[2][...,0].sum()-fields[2][...,-1].sum())/reference
    return div,float(ports)


def _connected_faces(fields, ids, reservoir):
    """Find native edges, including signed connections to a grounded reservoir."""
    for axis,field in enumerate(fields):
        low,high=_slices(axis)
        inside=tuple(slice(1,-1) if i==axis else slice(None) for i in range(3))
        yield ids[low],ids[high],field[inside]
    xmin,xmax=ids[...,0],ids[...,-1]
    port=np.full(xmin.shape,reservoir,dtype=ids.dtype)
    yield port,xmin,fields[2][...,0]
    yield xmax,port,fields[2][...,-1]


def _projection_potential(fields, wet, raw, port_error, reference):
    """Solve the weighted graph Laplacian without materializing its incidence matrix."""
    reservoir=int(wet.sum())
    nodes=reservoir+1
    ids=np.full(wet.shape,-1,dtype=np.int32 if nodes<=np.iinfo(np.int32).max else np.int64)
    ids[wet]=np.arange(reservoir,dtype=ids.dtype)
    edges=tuple(_connected_faces(fields,ids,reservoir))
    nedge=sum(np.count_nonzero(f) for _,_,f in edges)
    rows=np.empty(2*nedge,dtype=ids.dtype)
    columns=np.empty_like(rows)
    conductance=np.empty(2*nedge)
    pos=0
    for low,high,face in edges:
        nonzero=face!=0.
        tails,heads=low[nonzero],high[nonzero]
        if np.any(tails<0) or np.any(heads<0):
            raise ValueError('Native flows disagree with declared wet topology')
        stop=pos+len(tails)
        forward,reverse=slice(pos,stop),slice(nedge+pos,nedge+stop)
        rows[forward],columns[forward]=tails,heads
        rows[reverse],columns[reverse]=heads,tails
        values=np.abs(face[nonzero])/reference
        conductance[forward]=conductance[reverse]=values
        pos=stop
    adjacent=sparse.coo_matrix((conductance,(rows,columns)),shape=(nodes,nodes)).tocsr()
    del rows,columns,conductance,edges
    groups,component=connected_components(adjacent,directed=False)
    ground=np.full(groups,nodes,dtype=ids.dtype)
    np.minimum.at(ground,component,np.arange(nodes,dtype=ids.dtype))
    ground[component[reservoir]]=reservoir
    degree=np.asarray(adjacent.sum(axis=1)).ravel()
    rhs=np.empty(nodes)
    rhs[:-1]=raw[wet]
    rhs[-1]=port_error
    ground_rhs=rhs[ground].copy()
    rhs[ground]=0.

    # Eliminate grounded nodes for modest graphs. Large graphs use sparse CG
    # with a diagonal preconditioner and remain in seven-point CSR storage.
    if nodes<=120_000:
        free=np.ones(nodes,bool)
        free[ground]=False
        lap=sparse.diags(degree)-adjacent
        potential=np.zeros(nodes)
        potential[free]=spsolve(lap[free][:,free].tocsc(),rhs[free])
        return potential,ids,dict(balance_solver='sparse_direct',balance_iterations=1,
                                  balance_active_faces=int(nedge))

    def weighted_laplacian(value):
        working=value.copy()
        working[ground]=0.
        result=adjacent@working
        result*=-1.
        working*=degree
        result+=working
        return result

    def apply(value):
        result=weighted_laplacian(value)
        result[ground]=value[ground]
        return result

    degree[ground]=1.
    inverse=1./degree
    operator=LinearOperator((nodes,nodes),matvec=apply,dtype=float)
    preconditioner=LinearOperator((nodes,nodes),matvec=lambda v:inverse*v,dtype=float)
    iterations=0
    qualified=None
    bath_neighbors=adjacent.getrow(reservoir)
    bath_nodes=bath_neighbors.indices
    bath_weights=bath_neighbors.data
    bath_weight=float(bath_weights.sum())
    boundary_offset=0.

    class LocalBalanceReached(Exception):
        pass

    def count(value):
        nonlocal iterations,qualified,boundary_offset
        iterations+=1
        if iterations%25==0:
            # Include both the shared reservoir and every sealed-component
            # gauge in the original, unconstrained mass equation.
            residual=weighted_laplacian(value)
            residual-=rhs
            residual[ground]-=ground_rhs
            # The constant potential mode on the reservoir-connected component
            # leaves every internal face unchanged. Its exact scalar port
            # equation removes the net boundary defect with no new edges.
            shift=residual[reservoir]/bath_weight
            residual[bath_nodes]+=bath_weights*shift
            residual[reservoir]=0.
            if np.max(np.abs(residual))<=STEADY_RESIDUAL_LIMIT*.5:
                qualified=value.copy()
                connected=component[:-1]==component[reservoir]
                qualified[:-1][connected]+=shift
                boundary_offset=float(shift)
                raise LocalBalanceReached

    try:
        potential,info=cg(operator,rhs,M=preconditioner,rtol=1e-11,atol=2e-15,maxiter=2000,callback=count)
    except LocalBalanceReached:
        potential,info=qualified,0
    if info!=0:
        residual=float(np.linalg.norm(rhs-apply(potential)))
        raise ValueError(f'OpenLB steady projection CG failed ({info}): L2 residual {residual:.3g}')
    return potential,ids,dict(balance_solver='sparse_cg_jacobi',balance_iterations=iterations,
        balance_termination='physical_mass_gate' if qualified is not None else 'solver_tolerance',
        balance_reservoir_potential_offset=boundary_offset,balance_active_faces=int(nedge))


def reconcile(water_support, fields, relative_limit):
    """Find a small, signed steady adjustment. Walls remain closed and signs are preserved."""
    wet=np.asarray(water_support,bool)
    if (wet.ndim!=3 or not wet.any() or min(wet.shape)<2 or not np.isfinite(relative_limit)
            or not 0.<relative_limit<=.001):
        raise ValueError('Specify a finite water mask and its qualified balance tolerance')
    vectors=[np.asarray(f,float).copy() for f in fields]
    if len(vectors)!=3:
        raise ValueError('Expected three native exterior-padded face fields')
    for axis,face in enumerate(vectors):
        expected=tuple(n+(d==axis) for d,n in enumerate(wet.shape))
        if face.shape!=expected or not np.isfinite(face).all():
            raise ValueError('Incorrect face dimensions or nonfinite rates')
    base_rate=float(vectors[2][...,0].sum())
    if not np.isfinite(base_rate) or base_rate<=0:
        raise ValueError('Positive inlet throughflow is required')
    closed=0.
    for axis,face in enumerate(vectors):
        a,b=_slices(axis)
        inside=tuple(slice(1,-1) if i==axis else slice(None) for i in range(3))
        inner=face[inside]
        invalid=~(wet[a]&wet[b])
        closed+=np.abs(inner[invalid]).sum()
        inner[invalid]=0.
        for e in (0,-1):
            end=tuple(e if i==axis else slice(None) for i in range(3))
            plane=face[end]
            if axis==2:
                dry=~wet[end]
                closed+=abs(plane[dry]).sum()
                plane[dry]=0.
            else:
                closed+=abs(plane).sum()
                plane[:]=0.
    if closed/base_rate>relative_limit:
        raise ValueError('Native field has too much apparent flow to sealed or inactive sites')
    raw,port_error=_flow_divergence(vectors,base_rate)
    raw_l1=float(np.abs(raw).sum())
    if raw_l1>relative_limit:
        raise ValueError('The raw native face field is too far from steady local mass balance')

    correction=0.
    variation=0.
    whole_error=max(float(np.max(np.abs(raw))),abs(port_error))
    stats=dict(balance_solver='already_balanced',balance_iterations=0)
    if whole_error>STEADY_RESIDUAL_LIMIT:
        potential,ids,stats=_projection_potential(vectors,wet,raw,port_error,base_rate)
        l1_change,total_weight=0.,0.
        for low,high,face in _connected_faces(vectors,ids,len(potential)-1):
            active=face!=0.
            values=face[active]
            if not values.size:
                continue
            correction_ratio=potential[low[active]]-potential[high[active]]
            maximum=float(np.max(np.abs(correction_ratio)))
            if not np.isfinite(maximum) or maximum>relative_limit:
                raise ValueError(f'Steady relative face adjustment {maximum:.3g} exceeds {relative_limit:.3g}')
            correction=max(correction,maximum)
            repaired=values-np.abs(values)*correction_ratio
            if np.any(np.sign(repaired)!=np.sign(values)):
                raise ValueError('Steady projection altered a native flow direction')
            face[active]=repaired
            l1_change+=float(np.sum(np.abs(repaired-values)))
            total_weight+=float(np.sum(np.abs(values)))
        variation=l1_change/total_weight
        balanced,port_error=_flow_divergence(vectors,base_rate)
        whole_error=max(float(np.max(np.abs(balanced))),abs(port_error))
        if not np.isfinite(whole_error) or whole_error>STEADY_RESIDUAL_LIMIT:
            raise ValueError(f'Steady projection leaves a normalized mass residual of {whole_error:.3g}')
    return vectors,dict(raw_absolute_local_divergence_over_inlet=raw_l1,
        wall_flow_excluded_over_inlet=float(closed/base_rate),max_relative_face_adjustment=correction,
        relative_l1_flow_adjustment=variation,max_adjusted_local_residual_m3_s=whole_error*base_rate,
        balanced_inlet_m3_s=float(vectors[2][...,0].sum()),balanced_outlet_m3_s=float(vectors[2][...,-1].sum()),
        **stats)


def register_project_flow(store, project, case, config, *, material_ids):
    """Register a qualified native OpenLB flow for one project and full ROI.

    The supplied classification is the original project layer. Its mapping to
    captured lattice materials is explicit and must match at every native voxel.
    """
    from scipy.ndimage import generate_binary_structure, label

    from geochemistry.v200.simulation import registered_input
    from geochemistry.v200.structure import load_layer
    from project_results.store import _path_lock
    from project_results.workflow import WorkflowRegistry
    from . import regional_pipeline

    # A completed native job can be registered in place. Old diagnostic
    # archives already have projections and remain read-only in this path.
    projection=case/'spatial_link_evidence.json'
    if not projection.is_file():
        export_owned_faces(case)
    phi, material, raw_faces, evidence = read_capture(case)
    reg = WorkflowRegistry(store, project)
    if (tuple(reg.shape)!=phi.shape or not np.array_equal(reg.spacing,[evidence['dx_m']]*3)
            or not np.array_equal(reg.origin,evidence['sample_world_origin_m_xyz'])
            or not np.array_equal(np.asarray(reg.coordinates()['direction']).reshape(-1),np.eye(3).ravel())):
        raise ValueError('Project coordinates differ from the local native OpenLB coordinates')
    phase_ref, classes = load_layer(reg, 'phase')
    mask_ref, mask = load_layer(reg, 'roi')
    if not np.all(mask == 1):
        raise ValueError('The registered ROI must contain the whole captured native box')
    class_ids=set(map(int,np.unique(classes)))
    if set(material_ids)!=class_ids or any(type(value) is not int for value in material_ids.values()):
        raise ValueError('Declare an integer OpenLB material mapping for each captured project class')
    for class_id, native_id in material_ids.items():
        if not np.all(material[classes == class_id] == native_id):
            raise ValueError(f'Native OpenLB material differs from registered class {class_id}')
    properties=regional_pipeline.hydraulic_input(config,classes)
    if not np.array_equal(properties['porosity_initial'],phi):
        raise ValueError('Declared hydraulic porosity differs from the native OpenLB material model')
    summary_path=solver_directory(case,evidence['solver_layout'])/'summary.json'
    solver=json.loads(summary_path.read_bytes())
    if _digest(summary_path)!=evidence['source_summary_sha256']:
        raise ValueError('The native solver summary changed after qualification')
    for native_id, key in ((7,'porous_high_k_m2'),(8,'porous_low_k_m2')):
        occupied=material==native_id
        if not np.all(properties['permeability_m2'][occupied]==solver[key]):
            raise ValueError(f'Declared permeability differs from OpenLB material {native_id}')
    inputs={ref['path']:ref['sha256'] for ref in (phase_ref,mask_ref)}
    inputs['input/import_receipt.json']=_digest(reg.receipt_path)
    case_identity=dict(project_inputs=inputs, material_ids=material_ids,
        native_capture={key:evidence[key] for key in (
            'source_faces_sha256','source_summary_sha256','source_link_ledger_sha256')},
        balance_method='weighted_signed_steady_v1',
        class_hydraulics={cid:{key:row[key] for key in HYDRAULIC_CLASS_FIELDS}
                          for cid,row in config['classes'].items()})
    identity=sha256(json.dumps(case_identity,sort_keys=True,allow_nan=False).encode()).hexdigest()
    with _path_lock(reg.root/'input/openlb_flow_registration'):
        for run in store.list_runs(project,verify_dependencies=False):
            if (run['scenario_id']!=SCENARIO or run['status']!='COMPLETED'
                    or (run.get('scientific_validity') or {}).get('state')!=QUALIFIED
                    or (run.get('parameters') or {}).get('openlb_transport_identity')!=identity
                    or run['input_hashes']!=inputs):
                continue
            try:
                _,meta=registered_input(reg,run['run_id'],QUALIFICATION)
                if json.loads(meta.read_bytes()).get('openlb_transport_identity')!=identity:
                    continue
                registered_input(reg,run['run_id'],NATIVE_FACES)
            except (OSError,KeyError,ValueError):
                continue
            return run['run_id']
        faces, budget=reconcile(phi>0,raw_faces,evidence['gate'])
        _, components=label(phi>0,structure=generate_binary_structure(3,1))
        window=solver['whole_window']
        drive=float(solver['delta_p_applied_Pa'])
        viscosity=float(solver['mu_Pa_s'])
        pressure_span=float(window['delta_p_Pa'])
        if not all(np.isfinite(a) and a>0 for a in (drive,viscosity,pressure_span)):
            raise ValueError('Invalid applied or measured native hydraulic reference')
        equivalent=budget['balanced_inlet_m3_s']*viscosity*window['length_m']/(window['gross_area_m2']*pressure_span)
        stats=dict(Qin_m3_s=budget['balanced_inlet_m3_s'],Qout_m3_s=budget['balanced_outlet_m3_s'],
                   effective_K_m2=equivalent,component_count=components,
                   settings=dict(delta_p_Pa=drive,mu_Pa_s=viscosity))
        native=dict(phi=phi,**{f'Q{axis}_m3_s':q for axis,q in zip('zyx',faces,strict=True)})
        row=store.create_run(project,scenario_id=SCENARIO,run_type='flow',
            title='OpenLB steady signed native faces',status='RUNNING',
            input_hashes=inputs,
            parameters=dict(source_capture=str(case),class_to_openlb_material=material_ids,
                            openlb_transport_identity=identity))
        flow=row['run_id']
        try:
            store.save_field(project,flow,'openlb_native_faces.npz',native)
            store.save_diagnostic(project,flow,'openlb_qualification.json',evidence|budget|
                dict(openlb_transport_identity=identity,configuration={'classes':config['classes']},throughput_apparent_K_m2=equivalent,
                     pressure_span_basis=window['definition'],pressure_span_Pa=pressure_span,
                     native_settings={key:solver[key] for key in (
                         'tau','iterations','mpi_ranks','omp_threads','material_mode',
                         'convergence_criteria','reservoir_layers_each_end','solver_source_sha256',
                         'labels_sha256','mesh_sha256','conditions_sha256')},**stats))
            store.update_run(project,flow,status='COMPLETED',scientific_validity={'state':QUALIFIED})
        except Exception as error:
            store.update_run(project,flow,status='FAILED',error=str(error))
            raise
        return flow


def catalogue(reg):
    """List this project's completed transport-qualified OpenLB flow records."""
    return [{'run': row['run_id'], 'name': row['title']}
            for row in reg.store.list_runs(reg.project_id,verify_dependencies=False)
            if row['scenario_id']==SCENARIO and row['status']=='COMPLETED'
            and (row.get('scientific_validity') or {}).get('state')==QUALIFIED]


def project_source(reg, flow, config, phase_ref, mask_ref, bounds):
    """Bind a workbench snapshot to one unchanged, qualified native flow."""
    from geochemistry.v200.simulation import registered_input
    from . import history

    if not isinstance(flow,str) or not flow:
        raise ValueError('请选择本项目已通过资格检查的 OpenLB 流场。')
    if config['layer']!='phase' or bounds!=[[0,n] for n in reg.shape]:
        raise ValueError('已登记 OpenLB 流场使用完整原生结构标签和 ROI。')
    entry=reg.store.read_manifest(reg.project_id,flow)
    if (entry['project_id']!=reg.project_id or entry['run_id']!=flow
            or entry['scenario_id']!=SCENARIO or entry['status']!='COMPLETED'
            or (entry.get('scientific_validity') or {}).get('state')!=QUALIFIED):
        raise ValueError('所选 OpenLB 流场没有当前有效的输运资格。')
    inputs=entry['input_hashes']
    if (any(inputs.get(row['path'])!=row['sha256'] for row in (phase_ref,mask_ref))
            or inputs.get('input/import_receipt.json')!=_digest(reg.receipt_path)):
        raise ValueError('OpenLB 流场的分类、掩膜或坐标与当前项目不符。')
    info=history._read(reg,flow,QUALIFICATION)
    hydro=config['hydraulics']
    if (hydro['delta_p_Pa']!=info['settings']['delta_p_Pa']
            or hydro['viscosity_Pa_s']!=info['settings']['mu_Pa_s']
            or hydro['density_kg_m3']!=info['density_kg_m3']):
        raise ValueError('压差、黏度或密度已改变，请选用满足新条件的合格 OpenLB 流场。')
    original=info['configuration']['classes']
    if (set(original)!=set(config['classes']) or any(
            any(row[key]!=original[cid][key] for key in HYDRAULIC_CLASS_FIELDS)
            for cid,row in config['classes'].items())):
        raise ValueError('类别水力物性已改变，请选用满足新条件的合格 OpenLB 流场。')
    refs=[registered_input(reg,flow,key)[0] for key in (QUALIFICATION,NATIVE_FACES)]
    return {f"results/{flow}/{row['path']}":row['sha256'] for row in refs}


def build_grid(reg, flow, config, raw, coordinates):
    from geochemistry.v200.simulation import registered_input
    from . import history, regional_pipeline

    _,path=registered_input(reg,flow,NATIVE_FACES)
    info=history._read(reg,flow,QUALIFICATION)
    arrays,description=regional_pipeline.grid(config,raw,coordinates,path,info)
    description['hydraulic'].update(backend='OpenLB D3Q19 steady native population links',backend_id=BACKEND,flow_run=flow,
        effective_K_basis='Reference-density throughput, measured sample pressure span and full section area.')
    description['limitations']+=['Frozen reference-density OpenLB base flow with a sign-preserving steady balance adjustment.',
        'Connected local storage, when enabled, uses declared aperture conductance for pressure redistribution.']
    return arrays,description


def register_transport_input(store, project, case, config, *, material_ids):
    """Register an archived OpenLB field and build a standalone regional input."""
    from geochemistry.v200.simulation import registered_input
    from geochemistry.v200.structure import load_layer
    from project_results.workflow import WorkflowRegistry
    from . import history, regional_pipeline

    flow=register_project_flow(store,project,case,config,material_ids=material_ids)
    reg=WorkflowRegistry(store,project)
    _,classes=load_layer(reg,'phase')
    options=regional_pipeline.normalize(config['chemistry']['regional_transport'])
    config={**config,'chemistry':{**config['chemistry'],'regional_transport':options}}
    entry,_=registered_input(reg,flow,NATIVE_FACES)
    arrays,description=build_grid(reg,flow,config,classes,reg.coordinates())
    grid=store.create_run(project,scenario_id=history.INPUT,run_type='analysis',title='OpenLB regional chemical grid',
        parameters=dict(source_run_id=flow),status='RUNNING',
        input_hashes={f"results/{flow}/{entry['path']}":entry['sha256']})['run_id']
    try:
        store.save_field(project,grid,'initial_grid.npz',arrays)
        store.save_diagnostic(project,grid,'initial_grid.json',description)
        store.update_run(project,grid,status='COMPLETED',scientific_validity={'state':'REGISTERED_SCENARIO'})
    except Exception as error:
        store.update_run(project,grid,status='FAILED',error=str(error))
        raise
    return flow,grid

def main():
    """Register a qualified solver archive without invoking a native solver."""
    import argparse
    from pathlib import Path

    from project_results.store import ProjectResultStore

    cli=argparse.ArgumentParser(description=main.__doc__)
    cli.add_argument('project', help='Imported project ID')
    cli.add_argument('capture', type=Path)
    cli.add_argument('--configuration', required=True, type=Path, help='Project configuration JSON')
    cli.add_argument('--material-map', required=True, help='JSON object of project class ID to OpenLB material ID')
    args=cli.parse_args()
    raw=json.loads(args.material_map)
    if not isinstance(raw,dict) or any(not key.isdecimal() or type(v) is not int for key,v in raw.items()):
        cli.error('material mapping keys must be class IDs and values must be integer materials')
    config=json.loads(args.configuration.read_bytes())
    if config.get('layer')!='phase':
        cli.error('Choose the phase label layer of the imported project')
    if 'regional_bounds_zyx' in config:
        cli.error('Register a full-sample capture against its imported ROI')
    flow=register_project_flow(ProjectResultStore(),args.project,args.capture,config,
        material_ids={int(k):v for k,v in raw.items()})
    print(flow)


if __name__=='__main__':
    main()
