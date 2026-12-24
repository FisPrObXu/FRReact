"""Register an attested native wet-domain grid for the v2.5 event executor."""
import json
from pathlib import Path

import numpy as np

from geochemistry.v200.simulation import registered_input
from geochemistry.v200.structure import load_layer, roi_bounds
from project_results.store import sha256_file
from project_results.workflow import WorkflowRegistry

from .history import INPUT, VM
from .regional_history import SCHEMA, RegionalHistory
from .water_regions import WaterRegions


def _wall_geometry(reg, geometry, fields):
    source=geometry['source_history']
    manifest=reg.store.read_manifest(reg.project_id,source)
    grid=manifest['parameters']['source_grid_run_id']
    plan=manifest['parameters']['source_run_id']
    if (geometry['source_grid']!=grid or geometry['source_plan']!=plan
            or geometry['roi']!=reg.receipt['identifiers']['roi_id']):
        raise ValueError('Regional interface receipt differs from its source history')
    gref,prior=registered_input(reg,grid,'fields/initial_grid.npz')
    cref,config_path=registered_input(reg,grid,'diagnostics/initial_grid.json')
    archive=json.loads(config_path.read_bytes())
    if gref['sha256']!=geometry['source_grid_sha256'] or archive['factor']!=geometry['coarsening_factor']:
        raise ValueError('Archived layout or mineral identity changed')
    pref,phase=load_layer(reg,'phase')
    mref,mask=load_layer(reg,'pore_candidate')
    bounds=roi_bounds(reg.shape,geometry['crop_bounds_zyx'])
    selection=tuple(slice(*pair) for pair in bounds)
    classes=phase[selection]
    if (pref['sha256']!=geometry['source_phase_sha256'] or mref['sha256']!=geometry['source_pore_sha256']
            or not np.array_equal(classes,fields['native_classes'])):
        raise ValueError('Regional interface must reproduce registered class and pore source hashes')
    resolved=geometry['resolved_classes']
    if (not resolved or any(type(k) is not int for k in resolved) or len(set(resolved))!=len(resolved)
            or any(k not in set(np.unique(classes)) for k in resolved)):
        raise ValueError('Use explicit registered native classes for the resolved water graph')
    wet=np.isin(classes,resolved)
    if np.any((mask[selection]!=0)&~wet) or not np.array_equal(wet,fields['native_region']>=0):
        raise ValueError('Regional interface mask disagrees with registered resolved labels')
    factor=archive['factor']
    if any(v%factor for pair in bounds for v in pair):
        raise ValueError('Regional interface crop must align with its archived source blocks')
    crop=tuple(slice(x//factor,y//factor) for x,y in bounds)
    phases=list(VM)
    vm=np.array(list(VM.values()))*1e-6
    inactive=np.zeros(classes.shape)
    for material,phi in archive['phi_by_class'].items():
        if int(material) not in resolved:
            inactive[classes==int(material)]=float(phi)
    if (not np.array_equal(fields['native_unresolved_porosity'],inactive)
            or float(fields['wall_fraction'])!=geometry['wall_fraction']
            or str(fields['wall_geometry'])!=geometry.get('wall_geometry','voxel_at_face_contact')):
        raise ValueError('Regional interface allocation differs from the frozen declared rule')
    fractions={int(k):np.array([v[name] for name in phases])
               for k,v in geometry['material_solid_volume_fractions'].items() if int(k) in np.unique(classes)}
    pitch=np.asarray(reg.spacing[::-1])
    owner=WaterRegions.from_mask(wet,factor)
    expected=owner.inventory(wet,classes,fractions,vm,float(np.prod(pitch)),
        wall_fraction=geometry['wall_fraction'],spacing_zyx_m=pitch,dry_porosity=inactive,
        wall_geometry=geometry.get('wall_geometry','voxel_at_face_contact'))
    for key in ('water_m3','bulk_m3','stock_mol','inaccessible_stock_mol'):
        view=key if key=='inaccessible_stock_mol' else 'regional_'+key
        if not np.allclose(expected[key],fields[view],rtol=5e-12,atol=2e-23):
            raise ValueError('Regional interface stock does not reproduce its native face ownership')
    with np.load(prior,allow_pickle=False) as old:
        original=old['stock_mol'].reshape(old['water_m3'].shape+(-1,))[crop].sum(axis=(0,1,2))
        if not (list(old['phase_names'])==phases and
                np.allclose(original,fields['regional_stock_mol'].sum(axis=0)+fields['inaccessible_stock_mol'].sum(axis=0),
                            rtol=5e-12,atol=2e-23)):
            raise ValueError('Regional interface stock differs from the archived crop inventory')
    inputs={mref['path']:mref['sha256'],pref['path']:pref['sha256'],
            f'results/{grid}/{gref["path"]}':gref['sha256'],f'results/{grid}/{cref["path"]}':cref['sha256']}
    return bounds,inputs


def validated_grid(reg, geometry_path, fields_path):
    geometry = json.loads(Path(geometry_path).read_bytes())
    if geometry['project']!=reg.project_id or tuple(geometry['native_shape'])!=reg.shape:
        raise ValueError('Regional receipt does not match the imported project')
    with np.load(fields_path,allow_pickle=False) as packed:
        fields = {k:packed[k] for k in packed.files}
    native = fields['native_region']
    if list(fields['phase_names'])!=list(VM):
        raise ValueError('Regional mineral basis has changed')
    if 'source_history' in geometry:
        bounds,inputs=_wall_geometry(reg,geometry,fields)
        source=geometry['source_history']
        crop=dict(region_nodes=geometry['regions'],native_connected_components=geometry['components'])
        stats,budget=geometry['hydraulic'],geometry['regional_flux_budget']
    else:
        source=geometry['source_job']
        source_ref,_=registered_input(reg,source,'diagnostics/project_result.json')
        pore_ref,pore=load_layer(reg,'pore_candidate')
        crop=geometry['conditional_crop']
        bounds=roi_bounds(reg.shape,[list(p) for p in zip(crop['starts_zyx'],crop['stops_zyx'],strict=True)])
        if (geometry['mask_sha256']!=pore_ref['sha256']
                or not np.array_equal(native>=0,pore[tuple(slice(*p) for p in bounds)]!=0)
                or 'native_unresolved_porosity' in fields or float(fields.get('wall_fraction',0.))!=0.):
            raise ValueError('Regional pore support or mineral ownership has changed')
        inputs={pore_ref['path']:pore_ref['sha256'],f'results/{source}/{source_ref["path"]}':source_ref['sha256']}
        stats,budget=geometry['crop_hydraulics'],geometry['crop_regional_budget']
    start=[v[0] for v in bounds]
    region = RegionalHistory(fields,geometry['coarsening_factor'],np.array(list(VM.values()))*1e-6)
    coord = reg.coordinates()
    settings = stats['settings']
    if (not np.allclose(region.spacing,coord['spacing'][::-1],rtol=1e-12,atol=0)
            or list(native.shape)!=stats['shape_zyx'] or region.n!=crop['region_nodes']
            or region.component_count!=crop['native_connected_components']
            or stats['status']!='COMPLETED' or settings['axis']!='x'
            or not np.allclose([region.qin,region.qout,region.water.sum()],
                [budget['water_in_m3_s'],budget['water_out_m3_s'],budget['water_capacity_m3']],rtol=1e-12,atol=0)
            or not np.allclose([region.qin,region.qout],[stats['Qin_m3_s'],stats['Qout_m3_s']],rtol=1e-8,atol=0)):
        raise ValueError('Regional transport disagrees with its registered hydraulic ledger')
    direction = np.asarray(coord['direction'],float)
    if direction.shape==(9,):
        direction = direction.reshape(3,3)
    if direction.shape!=(3,3) or not np.isfinite(direction).all():
        raise ValueError('A registered native direction matrix is required')
    coord['origin'] = (np.asarray(coord['origin'])+direction@(np.asarray(start[::-1])*coord['spacing'])).tolist()
    coord['shape_zyx'] = list(native.shape)
    fields.update(water_m3=region.water,bulk_m3=region.bulk,stock_mol=region.stock)
    config = dict(project=reg.project_id,roi=reg.receipt['identifiers']['roi_id'],
        model_schema=SCHEMA,native_coordinates=coord,native_bounds_zyx=bounds,
        shape_zyx=region.shape,factor=region.factor,pore_capacity_m3=float(region.water.sum()),
        phi_hydraulic_initial=float(region.water.sum()/region.total_bulk_m3),
        regional=dict(reactors=region.n,components=region.component_count,wall_fraction=region.wall_fraction,
            wall_geometry=region.wall_geometry,unresolved_pore_capacity_m3=float(region.unresolved_pore_capacity.sum())),
        hydraulic=dict(backend=stats['backend'],driving_Pa=settings['delta_p_Pa'],
            mu_Pa_s=settings['mu_Pa_s'],axis='x',K_eff_m2=stats['effective_K_m2'],Q_in_m3_s=region.qin,
            Q_out_m3_s=region.qout,interior_abs_divergence_m3_s=region.relative_divergence*region.qin),
        sources=dict(source_run=source,geometry_sha256=sha256_file(Path(geometry_path)),
                     grid_sha256=sha256_file(Path(fields_path))),
        limitations=['Conditional native pore-candidate crop and declared material assignment.',
                     'Frozen native flux, fixed transport capacity and prescribed event temperatures.',
                     'Finite reactive inventory and separately retained dry minerals.'])
    return fields,config,inputs


def register_grid(store,project,geometry_path,fields_path):
    reg = WorkflowRegistry(store,project)
    fields,config,inputs = validated_grid(reg,geometry_path,fields_path)
    row = store.create_run(project,scenario_id=INPUT,title='Independent native water regions',
                           run_type='analysis',status='RUNNING',input_hashes=inputs)
    run = row['run_id']
    try:
        store.save_field(project,run,'initial_grid.npz',fields)
        store.save_diagnostic(project,run,'regional_geometry.json',Path(geometry_path))
        store.save_diagnostic(project,run,'initial_grid.json',dict(run=run,**config))
        store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'DIAGNOSTIC_ONLY'})
    except Exception as error:
        store.update_run(project,run,status='FAILED',error=str(error))
        raise
    return dict(run=run,**config)