"""Compile the independent saved layers to a finite-volume graph and physical stock."""
from dataclasses import dataclass
import numpy as np
from .grid import build_grid,allocate_wall_inventory,wetted_contacts
from .materials import inventory_mol,solid_support_m3,validate_mineral
from .scenario_store import _check,override_assemblages


@dataclass
class CompiledScenario:
    grid: object
    phase_names: tuple
    fine_material_id: np.ndarray
    fine_reaction_group_id: np.ndarray
    reaction_groups: tuple
    fine_recipe_id: np.ndarray
    cell_recipe_id: np.ndarray
    recipe_names: tuple
    initial_mineral_mol: np.ndarray
    initial_surface_m2: np.ndarray
    inventory_ledger: dict
    reaction_definitions: tuple
    fine_water_m3: np.ndarray
    chemistry_pore_volume_m3: np.ndarray


def compile_scenario(bundle,source,database_phases, *, protect_boundary_voxels=False, resolved_voxel_mask=None):
    _check(bundle)
    d=source['domain']; shape=d.shape; voxel=float(np.prod(source['spacing']))
    recorded={r['domain_id']:r for r in bundle['hydraulic_domains']}
    native={r['domain_id']:r for r in source['records']}
    if set(recorded)!=set(native):raise ValueError('hydraulic domains differ from frozen source')
    for i,row in native.items():
        for k in ('source_hash','source_label_ids','flow_role','porosity','flow_active','diffusion_active','saturation'):
            if recorded[i][k]!=row[k]:raise ValueError(f'cannot change frozen hydraulic domain {i} {k}')
    source_id=bundle['scenario']['transport_run_id']
    if source_id!=source['transport_run_id']:raise ValueError('scenario references a different frozen transport')
    materials={r['assemblage_id']:r for r in bundle['mineral_assemblages']}
    if '__unassigned__' in materials:raise ValueError('reserved assemblage name')
    material_keys=[(),*((name,) for name in materials)]
    material_ids={key:i for i,key in enumerate(material_keys)}
    mat=np.zeros(shape,np.int32); declared=bundle['reactive_materials']['domain_defaults']
    for i,r in recorded.items():
        key=declared.get(str(i),r.get('default_assemblage_id'))
        if key is not None:
            if key not in materials:raise ValueError('unknown assemblage')
            mat[d==i]=material_ids[(key,)]
    overridden=np.zeros(shape,bool)
    for r in bundle['reactive_materials']['spatial_overrides']:
        b=np.asarray(r['bbox_zyx'])
        if b.shape!=(3,2) or not np.issubdtype(b.dtype,np.integer) or np.any(b[:,0]<0) or np.any(b[:,1]>shape) or np.any(b[:,1]<=b[:,0]):
            raise ValueError('override bbox outside frozen local ZYX window')
        ix=tuple(slice(a,c) for a,c in b)
        if overridden[ix].any():raise ValueError('spatial overrides overlap')
        selected=set(override_assemblages(r))
        key=tuple(name for name in materials if name in selected)
        if key not in material_ids:
            material_ids[key]=len(material_keys)
            material_keys.append(key)
        mat[ix]=material_ids[key];overridden[ix]=True
    recipes=tuple(r['recipe_id'] for r in bundle['fluid_recipes'])
    initial=bundle['scenario']['initial_porewater']; rec=np.full(shape,-1,np.int32)
    flow=source['active']; diff=np.zeros(shape,bool)
    roles=np.full(shape,'inactive_solid',dtype='U22'); sat=np.zeros(shape); inside=np.zeros(shape,bool)
    for i,r in recorded.items():
        m=d==i
        if str(i) in initial:rec[m]=recipes.index(initial[str(i)])
        roles[m]=r['flow_role']; sat[m]=r['saturation']; inside[m]=r['source_label_ids']['inside_A_roi']
        diff[m]=r['diffusion_active']
    wet=flow|diff
    if np.any(wet&(rec<0)):raise ValueError('every wet domain needs explicit initial porewater')
    n=bundle['scenario']['chemistry_grid_target']; D=bundle['scenario'].get('effective_diffusion_m2_s',0.)
    pairs=[(name,r) for name,a in materials.items() for r in a['minerals']]
    for _,r in pairs:validate_mineral(r,database_phases)
    phases=tuple(sorted({r['database_phase_name'] for a,r in pairs}))
    stock=np.zeros(shape+(len(phases),)); surface=np.zeros_like(stock)
    support=solid_support_m3(roles,np.where(wet,source['porosity'],0.),voxel)
    for name,assembly in materials.items():
        names=[m['database_phase_name'] for m in assembly['minerals']]
        if len(names)!=len(set(names)):raise ValueError(f'duplicate mineral phase in {name}')
    assigned={name:np.isin(mat,[i for i,combo in enumerate(material_keys) if name in combo]) for name in materials}
    donors={}
    def define(container,r):
        name=r['database_phase_name']
        v={k:r[k] for k in ('reaction_mode','kinetic_law','kinetic_parameters') if k in r}
        if 'target_si' in r:v['target_si']=r['target_si']
        if name in container and container[name]!=v:raise ValueError(f'incompatible reaction definitions for {name} in one chemistry cell')
        container[name]=v
    local_definitions=[]
    for name,r in pairs:
        has=assigned[name]&inside&(support>0)
        p=phases.index(r['database_phase_name'])
        # m² per mole of initially stocked phase; explicit unit avoids
        # inadvertently replicating wall surface when cells coarsen.
        if r.get('surface_area_unit')!='m2/mol':raise ValueError('active scenario requires explicit surface_area_unit=m2/mol')
        own=inventory_mol(r['initial_inventory'],r['inventory_unit'],np.where(has,support,0.),
                          density_kg_m3=r.get('density_kg_m3'),molar_mass_kg_mol=r.get('molar_mass_kg_mol'))
        stock[...,p]+=own; surface[...,p]+=own*float(r['reactive_surface_area'])
        applies=assigned[name]&inside&((own>0)|bool(r.get('allow_precipitation',False)))
        local_definitions.append((applies&wet,r))
        for donor in np.argwhere(applies&~wet):donors.setdefault(tuple(donor),[]).append(r)
    # Fingerprint wall materials on fine water voxels before any merge.
    # Relative contact areas determine distribution, independent of grids.
    contacts={}
    recipient_materials={}
    for donor in donors:
        nearby=tuple(wetted_contacts(donor,wet,source['spacing']))
        contacts[donor]=nearby
        for recipient,_ in nearby:recipient_materials.setdefault(recipient,set()).add(int(mat[donor]))
    signatures={}
    group=np.full(shape,-1,np.int32)
    for row in np.argwhere(wet):
        key=tuple(row); signature=(int(mat[key]),tuple(sorted(recipient_materials.get(key,()))))
        group[key]=signatures.setdefault(signature,len(signatures))
    groups_meta=tuple({'reaction_group_id':i,
                       'local_assemblage':'__unassigned__' if not material_keys[k[0]] else material_keys[k[0]][0] if len(material_keys[k[0]])==1 else None,
                       'local_assemblages':material_keys[k[0]],
                       'wall_assemblages':list(dict.fromkeys(name for j in k[1] for name in material_keys[j]))}
                      for k,i in signatures.items())
    g=build_grid(d,rec,group,source['porosity'],sat,flow,diff,source['spacing'],source['faces'],(n,n,n),D,
                 protect_boundary_voxels=protect_boundary_voxels,resolved_voxel_mask=resolved_voxel_mask)
    defs=[{} for _ in g.water_m3]
    for applies,r in local_definitions:
        for i in np.unique(g.fine_to_chem[applies]):define(defs[int(i)],r)
    for donor,recipients in contacts.items():
        for cell in {int(g.fine_to_chem[recipient]) for recipient,_ in recipients}:
            for r in donors[donor]:define(defs[cell],r)
    dry=(~wet)&inside
    w_inventory,w_surface,wall=allocate_wall_inventory(g,dry,
        np.where(dry[...,None],stock,0.),np.where(dry[...,None],surface,0.),source['spacing'])
    aggregated=g.aggregate(stock)+w_inventory
    agg_surface=g.aggregate(surface)+w_surface
    axes=(0,1,2)
    np.testing.assert_allclose(aggregated.sum(axis=0)+wall['unassigned_mol'],stock.sum(axis=axes),rtol=1e-12,atol=0)
    np.testing.assert_allclose(agg_surface.sum(axis=0)+wall['unassigned_surface_m2'],surface.sum(axis=axes),rtol=1e-12,atol=0)
    ledger=dict(phases=phases,before_mol=stock.sum(axis=axes).tolist(),after_mol=aggregated.sum(axis=0).tolist(),
                before_surface_m2=surface.sum(axis=axes).tolist(),after_surface_m2=agg_surface.sum(axis=0).tolist(),wall=wall)
    groups=g.members[g.member_offsets[:-1]]
    pore_fine=np.where(wet,source['porosity']*voxel,0.)
    return CompiledScenario(g,phases,mat,group,groups_meta,rec,rec[tuple(groups.T)],recipes,aggregated,agg_surface,ledger,
                            tuple(defs),pore_fine*sat,g.aggregate(pore_fine))
