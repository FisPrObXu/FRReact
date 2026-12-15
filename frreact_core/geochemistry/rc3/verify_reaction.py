"""Frozen-flow RC3 reactive transport and the 55R validation fixture."""
import argparse
import csv
from contextlib import contextmanager
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from project_results import ProjectResultStore
from solver_build_identity import digest
from .checkpoint import project_resume_inputs, save as save_coupled_checkpoint, restore as restore_coupled_checkpoint
from .compile_scenario import compile_scenario
from .fluids import bind_recipes
from .reaction import ReactionModule,Scaling
from .phases import catalog
from .native_precision import EXTRA,validate_precision_scenario
from .runtime import engine_sha256
from .source import grid_ledger,read_verified_source
from .scenario_store import _check,load
from .transport import GraphTransport

DB='thermoddem_v1_10'

# Explicit, conventional carbonate formulae for this validation fixture.
FORMULAS={'Calcite':{'Ca':1,'C':1},'Dolomite':{'Ca':1,'Mg':1,'C':2}}
MOLAR_VOLUME={'Calcite':.100087/2710,'Dolomite':.184401/2850}


def fixture(s,n,duration,secondary):
    def mineral(phase,amount,role):
        return dict(database_phase_name=phase,mineral_role=role,reaction_mode='equilibrium',
                    initial_inventory=amount,inventory_unit='mol/L rock',reactive_surface_area=1e3,
                    surface_area_unit='m2/mol',kinetic_law=None,kinetic_parameters={},evidence_type='TEST_ONLY',
                    evidence_source='assumed carbonate fixture, not interpreted SEM/XRD',uncertainty=None,confidence='assumed')
    phases=[mineral('Calcite',.00004,'primary mineral')]
    if secondary:phases.append(mineral('Dolomite',.00002,'secondary mineral'))
    recipe=dict(database_id=DB,temperature_C=25.,absolute_pressure_Pa=101325.,pH=6.5,pe=4.,solution_units='mol/L',
                analytical_component_totals={'Na':.001,'Cl':.001,'Ca':1e-6},DIC_mol_L=1e-6,
                charge_balance_component='Cl',evidence_type='TEST_ONLY',source='explicit synthetic aqueous endmembers')
    recipes=[recipe|dict(recipe_id='pore_resolved',recipe_type='INITIAL_POREWATER'),
             recipe|dict(recipe_id='pore_porous',recipe_type='INITIAL_POREWATER',pH=6.7),
             recipe|dict(recipe_id='inlet',recipe_type='INLET_FLUID'),
             recipe|dict(recipe_id='pulse',recipe_type='PULSE_FLUID',pH=6.1,DIC_mol_L=8e-6)]
    def seg(a,b,id):return dict(start_s=a,end_s=b,recipe_id=id)
    schedule={k+'_'+side:[seg(0.,duration,'inlet')] for k in 'xyz' for side in ('low','high')}
    schedule['z_low']=[seg(0.,.15*duration,'inlet'),seg(.15*duration,.28*duration,'pulse'),seg(.28*duration,duration,'inlet')]
    return dict(hydraulic_domains=s['records'],reactive_materials=dict(domain_defaults={str(r['domain_id']):'carbonates' for r in s['records'] if r['flow_role']=='high_flow_porous'},
                 spatial_overrides=[]),mineral_assemblages=[dict(assemblage_id='carbonates',minerals=phases)],fluid_recipes=recipes,
                boundary_schedule=schedule,scenario=dict(database_id=DB,classification='TEST_ONLY',chemistry_grid_target=n,
                    transport_run_id=s['transport_run_id'],initial_porewater={str(r['domain_id']): 'pore_resolved' if r['flow_role']=='resolved_void' else 'pore_porous' for r in s['records'] if r['flow_active']}))


def vti(path,arrays,spacing,origin):
    shape=next(iter(arrays.values())).shape
    extent=' '.join(f'0 {v-1}' for v in shape[::-1])
    top=ET.Element('VTKFile',type='ImageData',version='1.0',byte_order='LittleEndian')
    img=ET.SubElement(top,'ImageData',WholeExtent=extent,Spacing=' '.join(map(str,spacing)),Origin=' '.join(map(str,origin)))
    piece=ET.SubElement(img,'Piece',Extent=extent); point=ET.SubElement(piece,'PointData');ET.SubElement(piece,'CellData')
    for n,a in arrays.items():
        if a.shape!=shape:raise ValueError('incompatible field')
        tag=ET.SubElement(point,'DataArray',type='Float64',Name=n,format='ascii')
        tag.text=' '.join(format(float(v),'.17g') for v in a.ravel())
    ET.ElementTree(top).write(path,encoding='utf-8',xml_declaration=True)


@contextmanager
def prepare_case(case, source, duration):
    """Open the same chemistry and transport configuration for preview and run."""
    scenario=case['scenario']
    db=scenario['database_id']
    phase_catalog=catalog(db)
    comp=compile_scenario(case,source,phase_catalog)
    policy=scenario.get('equilibrium_initialization','as_submitted')
    if policy not in ('as_submitted','project_t0'):raise ValueError('unknown initial equilibrium policy')
    explicit_water=policy=='project_t0'
    if explicit_water and any(x['reaction_mode']=='kinetic' for a in comp.reaction_definitions for x in a.values()):
        raise ValueError('t=0 projection is restricted to equilibrium and inert phases')
    binding=bind_recipes(db,case['fluid_recipes'],component_h2o=explicit_water)
    recipe_components=binding['transport_components']
    precision=validate_precision_scenario(scenario,comp.phase_names,recipe_components)
    g=comp.grid
    scale=Scaling.create(g.bulk_m3,g.water_m3,float(scenario.get('representative_volume_L',.1)),
                         saturation=np.minimum(g.water_m3/comp.chemistry_pore_volume_m3,1.))
    units=0 if np.any((scale.phi==1)&np.any(comp.initial_mineral_mol!=0,axis=1)) else 2
    eng=ReactionModule(db,case['fluid_recipes'],[comp.recipe_names[k] for k in comp.cell_recipe_id],
                       scale,comp.phase_names,comp.initial_mineral_mol,comp.initial_surface_m2,comp.reaction_definitions,
                       stock_units=units,component_h2o=explicit_water,
                       native_solution_scalars=precision,diagnostic_native_extra=tuple(EXTRA.values()) if precision else ())
    try:
        validate_precision_scenario(scenario,comp.phase_names,eng.components)
        if set(recipe_components)-set(eng.components):
            raise ValueError('reaction engine omitted a bound aqueous component')
        omitted={e for j,p in enumerate(comp.phase_names) if np.any(comp.initial_mineral_mol[:,j]>0)
                 for e in phase_catalog[p]['elements'] if e not in eng.components and e not in ('H','O')}
        if omitted:raise ValueError(f'stocked phase includes unavailable analytical totals: {sorted(omitted)}')
        recipes=binding['recipes']
        for values in recipes.values():
            c=values['concentration_mol_L']
            values['concentration_mol_L']={key:c.get(key,0.) for key in eng.components}
        vectors={key:list(values['concentration_mol_L'].values()) for key,values in recipes.items()}
        transport=GraphTransport(g,vectors,case['boundary_schedule'],duration)
        receipt=dict(database_id=db,database_sha256=eng.database_sha256,
                     transport_components=list(eng.components),aqueous_recipe_components=recipe_components,recipes=recipes)
        yield comp,eng,transport,receipt,phase_catalog
    finally:
        eng.close()



def outlet_figure(out, rows, elements, classification):
    if not rows or not elements:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tools.v190.rc2_reaction_figures import bundle
    faces=sorted({row['face'] for row in rows})
    face='z_high' if 'z_high' in faces else faces[0]
    selected=[row for row in rows if row['face']==face]
    times=[row['time_s'] for row in selected]
    fig,ax=plt.subplots()
    for element in elements:
        ax.plot(times,[row[element] for row in selected],label=element)
    ax.set(xlabel='Time (s)',ylabel='Flow-weighted outlet concentration (mol/L)',title=face)
    ax.legend()
    bundle(out,'outlet_concentrations',fig,
           dict(time_s=times,face=face,components=elements,concentrations_mol_L=[[row[e] for e in elements] for row in selected]),
           f'{classification}. The curve is reconstructed from the registered time series at outlet {face}.')

def verify(pid,source_run,run_id,steps=48,bundle=None,resume_from=None):
    if not 1<=steps<=1024:raise ValueError("steps must be 1–1024")
    store=ProjectResultStore(software_version='1.9.2-RC3'); project=store.project_dir(pid)
    s=read_verified_source(project,store.run_dir(pid,source_run))
    prior=None
    engine=engine_sha256()
    if resume_from is not None:
        prior,bundle,pm=project_resume_inputs(store,pid,resume_from)
        if pm.get('parameters',{}).get('engine_extension_sha256',engine)!=engine:
            raise ValueError('checkpoint run used a different PhreeqcRM build')
        parent_classification=pm.get('parameters',{}).get('classification','TEST_ONLY')
        if bundle['scenario']['transport_run_id']!=source_run or bundle['scenario']['classification']!=parent_classification:
            raise ValueError('checkpoint scenario/source/classification mismatch')
        steps=int(pm['parameters']['steps'])
        if not 2<=steps<=1024:raise ValueError('invalid checkpoint step count')
    classification='TEST_ONLY'
    scenario_text=None
    snapshot_provenance={}
    if bundle is not None:
        _check(bundle)
        classification=bundle['scenario']['classification']
        scenario_text=json.dumps(bundle,indent=2,allow_nan=False)+'\n'
        snapshot_provenance['scenario_snapshot_sha256']=hashlib.sha256(scenario_text.encode('utf-8')).hexdigest()
    if store.run_dir(pid,run_id,must_exist=False).exists():raise FileExistsError(run_id)
    store.create_run(pid,run_id=run_id,run_type='reactive_transport',
        scenario_id='rc3_carbonate_fixture' if bundle is None else 'rc3_frozen_flow_scenario',
        title=f'RC3 frozen-flow reactive transport | {classification}',
        status='RUNNING',input_hashes=s['source_hashes'],parameters={'test_only':classification=='TEST_ONLY',
            'classification':classification,'steps':steps,'resume_from':resume_from,'engine_extension_sha256':engine,**snapshot_provenance})
    out=store.run_dir(pid,run_id)
    if scenario_text is not None:
        (out/'scenario_input.json').write_text(scenario_text,encoding='utf-8')
    volume=np.prod(s['spacing'])*s['porosity'][s['active']].sum()
    face_in=0.
    for i,q in enumerate(s['faces']):
        ax=2-i;face_in+=np.maximum(np.take(q,0,axis=ax),0).sum()+np.maximum(-np.take(q,-1,axis=ax),0).sum()
    duration=1.5*volume/face_in if bundle is None else float(bundle["scenario"]["duration_s"])
    report={}
    def write(p,doc):p.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    try:
        cases=[(f'grid{n}_'+('two_phases' if secondary else 'one_phase'),fixture(s,n,float(duration),secondary))
               for n,secondary in ((8,False),(8,True),(16,True))] if bundle is None else [('scenario',bundle)]
        for label,case in cases:
            d=out/label;d.mkdir()
            phase_volumes={}
            for asm in case['mineral_assemblages']:
                for row in asm['minerals']:
                    p=row['database_phase_name']
                    if row.get('molar_volume_m3_mol') is not None:
                        val=float(row['molar_volume_m3_mol'])
                        if not np.isfinite(val) or val<=0 or p in phase_volumes and phase_volumes[p]!=val:raise ValueError('invalid or conflicting phase molar volume')
                        phase_volumes[p]=val
            if bundle is None:phase_volumes.update(MOLAR_VOLUME)
            with prepare_case(case,s,duration) as (comp,eng,adv,binding,phase_catalog):
                g=comp.grid; phases=comp.phase_names
                scale=eng.scaling; units=eng.stock_units
                precision=eng.native_solution_scalars
                if scenario_text is None:
                    write(d/'scenario_input.json',case)
                else:
                    (d/'scenario_input.json').write_text(scenario_text,encoding='utf-8')
                (d/'chemistry.pqi').write_text(eng.deck)
                write(d/'fluid_recipe_binding.json',binding)
                aqueous=eng.concentration()
                mineral=comp.initial_mineral_mol.copy(); initial_mineral=mineral.copy()
                elems=[e for e in eng.components if e not in ('H','O','H2O','Charge')]
                inds=[eng.components.index(e) for e in elems]
                st=np.array([[phase_catalog[p]['elements'].get(e,0.) for e in elems] for p in phases]).reshape(len(phases),len(elems))
                initial_cells=aqueous[:,inds]*scale.water_L[:,None]+mineral@st
                initial=initial_cells.sum(axis=0)
                h_idx,o_idx=(eng.components.index(e) for e in ('H','O'))
                water_idx=eng.components.index('H2O') if 'H2O' in eng.components else None
                balance_columns=np.zeros((len(eng.components),2))
                balance_columns[h_idx,0]=1.;balance_columns[o_idx,1]=1.
                if water_idx is not None:balance_columns[water_idx]=[2.,1.]
                solid_ho=np.array([[phase_catalog[p]['elements'].get(e,0.) for e in ('H','O')] for p in phases]).reshape(len(phases),2)
                initial_ho=(aqueous*scale.water_L[:,None]).sum(axis=0)@balance_columns+(mineral@solid_ho).sum(axis=0)
                ims=np.zeros(len(eng.components)); oms=ims.copy(); rows=[]; btc=[]; time=0.; local_peak=0.
                write(d/'representative_volume.json',dict(physical_bulk_L=scale.bulk_L.tolist(),physical_water_L=scale.water_L.tolist(),
                    representative_volume_L=scale.representative_L.tolist(),porosity=scale.phi.tolist(),saturation=scale.saturation.tolist(),units_stock_option=units,
                    physical_mineral_inventory=initial_mineral.tolist(),normalized_mineral_inventory=(initial_mineral*scale.factor[:,None]).tolist(),
                    physical_reactive_area_m2=comp.initial_surface_m2.tolist(),normalized_reactive_area_m2=eng.area_internal.tolist()))
                begin=0
                front_fraction=float(case['scenario'].get('reaction_front_fraction',.01))
                front_floor=float(case['scenario'].get('reaction_front_absolute_mol',1e-24))
                if not np.isfinite(front_fraction) or not 0<front_fraction<=1 or not np.isfinite(front_floor) or front_floor<=0:
                    raise ValueError('invalid reaction-front thresholds')
                threshold=np.maximum(front_fraction*initial_mineral,front_floor)
                front=np.full_like(initial_mineral,-1.)
                if prior is None and eng.component_h2o:
                    boot=eng.run(aqueous,0.,0.)
                    aqueous=boot['c']; mineral=boot['stock_mol']
                    front[abs(mineral-initial_mineral)>=threshold]=0.
                    pre=comp.initial_mineral_mol
                    for i,p in enumerate(phases):rows.append(dict(time_s=0.,phase=p,stock_mol=float(mineral[:,i].sum()),
                         dissolved_mol=float(np.maximum(pre[:,i]-mineral[:,i],0).sum()),precipitated_mol=float(np.maximum(mineral[:,i]-pre[:,i],0).sum())))
                    after_cells=aqueous[:,inds]*scale.water_L[:,None]+mineral@st
                    residual=after_cells-initial_cells
                    local_peak=float((abs(residual)/np.maximum(abs(after_cells)+abs(initial_cells),1e-27)).max(initial=0.))
                    write(d/'initial_equilibrium_projection.json',dict(initial_stock_mol=pre.sum(axis=0).tolist(),
                        post_projection_stock_mol=mineral.sum(axis=0).tolist(),elements=elems,
                        residual_mol=residual.sum(axis=0).tolist(),max_local_relative_residual=local_peak,
                        water_basis='explicit water, excess H and O'))
                if prior is not None:
                    saved=restore_coupled_checkpoint(prior,eng,adv)
                    hist=saved['history']; begin=saved['step']; time=saved['time_s']
                    if not 0<begin<steps or not np.isclose(time,np.linspace(0.,duration,steps+1)[begin],rtol=0,atol=1e-13):
                        raise ValueError('checkpoint does not match scenario chemistry clock')
                    aqueous,ims,oms=(saved[key] for key in ('concentration','incoming','outgoing'))
                    mineral=np.asarray(hist['stock_mol'],float)
                    if mineral.shape!=initial_mineral.shape or np.any(~np.isfinite(mineral)|(mineral<0)):raise ValueError('invalid checkpoint phase inventory')
                    rows,btc,local_peak=(hist[key] for key in ('rows','btc','local_peak'))
                    if 'front_time_s' not in hist:
                        front[:]=np.nan  # older checkpoint has no pre-resume onset history
                    else:
                        front=np.asarray(hist['front_time_s'],float).reshape(initial_mineral.shape)
                    write(d/'resume_receipt.json',dict(parent_run=resume_from,checkpoint_manifest_sha256=digest(prior/'manifest.json'),
                        native_before_first_continuation=True,step=begin,time_s=time,recovered_stock_mol=mineral.sum(axis=0).tolist()))
                for step,end in enumerate(np.linspace(0.,duration,steps+1)[begin+1:],begin+1):
                    c,ii,oo,_=adv.advance(aqueous,time,float(end))
                    ans=eng.run(c,float(end),float(end)-time);time=float(end)
                    new_stock=ans['stock_mol']; aqueous=ans['c']
                    local_before=c[:,inds]*scale.water_L[:,None]+mineral@st
                    local_after=aqueous[:,inds]*scale.water_L[:,None]+new_stock@st
                    local=np.abs(local_after-local_before)/np.maximum(abs(local_after)+abs(local_before),1e-27)
                    local_peak=max(local_peak,float(local.max(initial=0.)))
                    change=new_stock-mineral
                    ims+=ii;oms+=oo
                    for i,p in enumerate(phases):rows.append(dict(time_s=time,phase=p,stock_mol=float(new_stock[:,i].sum()),
                       dissolved_mol=float(np.maximum(-change[:,i],0).sum()),precipitated_mol=float(np.maximum(change[:,i],0).sum())))
                    mineral=new_stock
                    front[(front==-1.)&(abs(mineral-initial_mineral)>=threshold)]=time
                    for face,c_out in adv.weighted_outlet(aqueous).items():btc.append(dict(time_s=time,face=face,**dict(zip(eng.components,c_out,strict=True))))
                    checkpoint_step=max(1,steps//2) if prior is None else (begin+steps)//2
                    if step==checkpoint_step and step<steps:
                        save_coupled_checkpoint(d/'checkpoint',eng,adv,aqueous,ims,oms,step,
                            history=dict(stock_mol=mineral.tolist(),rows=rows,btc=btc,local_peak=local_peak,
                                         **({'front_time_s':front.tolist()} if np.isfinite(front).all() else {})),native_precision=precision)
                final=(aqueous[:,inds]*scale.water_L[:,None]+mineral@st).sum(axis=0)
                balance=final-initial-ims[inds]+oms[inds]
                relative=abs(balance)/np.maximum(abs(final)+abs(initial)+abs(ims[inds])+abs(oms[inds]),1e-26)
                final_ho=(aqueous*scale.water_L[:,None]).sum(axis=0)@balance_columns+(mineral@solid_ho).sum(axis=0)
                incoming_ho=ims@balance_columns;outgoing_ho=oms@balance_columns
                residual_ho=final_ho-initial_ho-incoming_ho+outgoing_ho
                rel_ho=abs(residual_ho)/np.maximum(abs(initial_ho)+abs(incoming_ho)+abs(outgoing_ho)+abs(final_ho),1e-26)
                write(d/'hydrogen_oxygen_ledger.json',dict(elements=['H','O'],initial_mol=initial_ho.tolist(),
                      final_mol=final_ho.tolist(),inlet_mol=incoming_ho.tolist(),outlet_mol=outgoing_ho.tolist(),
                      residual_mol=residual_ho.tolist(),normalized_residual=rel_ho.tolist(),
                      water_basis='total H = excess H + 2 H2O; total O = excess O + H2O' if water_idx is not None else 'native total H and O',
                      tracked_solid_basis='database formula stoichiometry; no gas, surface or exchange configured',
                      scope='Large solvent inventory makes this closure insensitive to small reactive changes. The non-water element and phase ledgers are separate.'))
                g_report=grid_ledger(s,g,fine_water_m3=comp.fine_water_m3,
                                     diffusivity_m2_s=case['scenario'].get('effective_diffusion_m2_s',0.))
                reports=dict(database_sha256=eng.database_sha256,elements=elems,initial_mol=initial.tolist(),
                    cumulative_inlet_mol=ims[inds].tolist(),cumulative_outlet_mol=oms[inds].tolist(),final_mol=final.tolist(),residual_mol=balance.tolist(),
                    relative_residual=relative.tolist(),max_local_reaction_relative_residual=local_peak,
                    scope='non-water elemental inventory; H/O/Charge transported but not included in solid-water balance')
                for name,data in [('mapping_validation.json',g_report),('water_volume_ledger.json',{k:v for k,v in g_report.items() if k.startswith('water_')}),
                                  ('mineral_inventory_ledger.json',comp.inventory_ledger),('component_inventory_ledger.json',reports)]:write(d/name,data)
                for name,rs in [('mineral_reaction_history.csv',rows),('breakthrough_curves.csv',btc)]:
                    with (d/name).open('w',newline='') as f:
                        wr=csv.DictWriter(f,list(rs[0]) if rs else ['time_s','phase','stock_mol','dissolved_mol','precipitated_mol']);wr.writeheader();wr.writerows(rs)
                np.savez_compressed(d/'chemistry_grid_map.npz',**asdict(g),fine_material_id=comp.fine_material_id,fine_reaction_group_id=comp.fine_reaction_group_id,fine_recipe_id=comp.fine_recipe_id,
                                    fine_hydraulic_domain_id=s['domain'],phases=phases,fine_water_m3=comp.fine_water_m3,chemical_pore_volume_m3=comp.chemistry_pore_volume_m3)
                write(d/'reaction_groups.json',comp.reaction_groups)
                np.savez_compressed(d/'reaction_terminal.npz',**ans)
                eng.dump_native(d/'native_terminal.raw')
                weight=np.divide(comp.fine_water_m3,g.backmap(g.water_m3),out=np.zeros_like(s['porosity']),where=g.fine_to_chem>=0)
                vti(d/'pH.vti',{'pH':g.backmap(ans['pH'])},s['spacing'],s['origin'])
                vti(d/'component_fields.vti',{e:g.backmap(aqueous[:,i]) for i,e in enumerate(eng.components)},s['spacing'],s['origin'])
                mineral_fields={p+'_mol':g.backmap(mineral[:,i],0)*weight for i,p in enumerate(phases)}
                for i,p in enumerate(phases):
                    mineral_fields[p+'_SI']=g.backmap(ans['SI'][:,i])
                    mineral_fields[p+'_SI_valid']=g.backmap(ans['SI_valid'][:,i],0.)
                write(d/'saturation_index_validity.json',dict(undefined_count={phase:int((~ans['SI_valid'][:,i]).sum()) for i,phase in enumerate(phases)},
                    native_undefined_sentinel=-99.99,physical_field_encoding='NaN where undefined'))
                if all(p in phase_volumes for p in phases):
                    mineral_fields['potential_solid_volume_change_m3']=g.backmap((mineral-initial_mineral)@np.array([phase_volumes[p] for p in phases]),0)*weight
                write(d/'solid_volume_basis.json',dict(molar_volume_m3_mol=phase_volumes,unknown_phases=[p for p in phases if p not in phase_volumes]))
                mineral_fields['net_phase_change_mol']=g.backmap(abs(mineral-initial_mineral).sum(axis=1),0)*weight
                vti(d/'mineral_inventory_fields.vti',mineral_fields,s['spacing'],s['origin'])
                if phases:
                    vti(d/'reaction_front.vti',{p+'_first_stock_change_s':g.backmap(np.where(front[:,i]>=0,front[:,i],np.nan))
                                                for i,p in enumerate(phases)},s['spacing'],s['origin'])
                write(d/'reaction_front_definition.json',dict(fraction_of_initial_cell_phase_stock=front_fraction,absolute_floor_mol_per_cell_phase=front_floor,
                    semantics='First sampled instant at which absolute net phase change reaches its threshold; NaN means not observed or pre-checkpoint history unavailable.',
                    complete_checkpoint_history=bool(np.isfinite(front).all()),counts={p:int((front[:,i]>=0).sum()) for i,p in enumerate(phases)}))
                passed=bool(g_report['passed'] and relative.max(initial=0.)<=1e-6 and local_peak<=1e-6 and rel_ho.max()<=1e-6)
                report[label]=dict(cells=len(g.water_m3),reactive_cells=int(np.count_nonzero(initial_mineral.sum(axis=1))),duration_s=duration,
                    pH_range=[float(ans['pH'].min()),float(ans['pH'].max())],total_initial_mineral_mol=initial_mineral.sum(axis=0).tolist(),
                    total_final_mineral_mol=mineral.sum(axis=0).tolist(),max_relative_residual=float(relative.max(initial=0.)),max_local_relative_residual=local_peak,passed=passed)
                (d/'result.md').write_text(f'# {label}\n\n{classification} using the frozen source {source_run}. The phase assignments come from the submitted scenario. Potential mineral volume and the net reaction extent are diagnostic only. Back-mapped extensive fields partition each cell value by member water volume.\n')
                print(label,report[label],flush=True)
                if bundle is not None:
                    outlet_figure(d,btc,elems,classification)
        passed=all(r['passed'] for r in report.values())
        write(out/'summary.json',dict(classification=classification,scientific_validation=False,passed=passed,results=report))
        (out/'result.md').write_text(f'# RC3 frozen-flow reactive transport\n\nClassification: **{classification}**. '
            'The recorded result covers the configured transport, chemistry and conservation checks. '
            'Scientific validation requires separate evidence.\n')
        artifacts=[dict(path=p.relative_to(out).as_posix(),sha256=digest(p),size_bytes=p.stat().st_size,kind='rc3_reaction') for p in out.rglob('*') if p.is_file() and not p.name.startswith('run_manifest')]
        store.update_run(pid,run_id,status='COMPLETED' if passed else 'FAILED',artifacts=artifacts,scientific_validation=False)
        return 0 if passed else 1
    except Exception as exc:
        store.update_run(pid,run_id,status='FAILED',error=str(exc));raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('pid','source_run','run_id'):p.add_argument(n)
    p.add_argument('--steps',type=int)
    source=p.add_mutually_exclusive_group()
    source.add_argument('--saved-scenario',type=Path)
    source.add_argument('--project-scenario',action='store_true')
    source.add_argument('--resume-from')
    a=p.parse_args()
    if a.project_scenario:
        frozen=load(ProjectResultStore().project_dir(a.pid))
    else:
        frozen=None if a.saved_scenario is None else json.loads(a.saved_scenario.read_text())
    steps=a.steps if a.steps is not None else (frozen['scenario'].get('steps',48) if frozen is not None else 48)
    raise SystemExit(verify(a.pid,a.source_run,a.run_id,steps,bundle=frozen,resume_from=a.resume_from))
