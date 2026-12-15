"""Finite-stock LLNL history candidate, using native RM and a fixed water graph."""
from contextlib import ExitStack
import gzip
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from geochemistry.rc3.fluids import ATM_PA, bind_recipes, database
from geochemistry.rc3.phases import catalog
from geochemistry.rc3.reaction import ReactionModule, Scaling
from geochemistry.rc3.runtime import engine_sha256
from geochemistry.v200.coupled_advance import ledger_matrix
from geochemistry.v200.frozen_exponential import ExponentialTransport
from geochemistry.v200.simulation import registered_input
from geochemistry.v200.structure import load_layer
from project_results.store import _path_lock, sha256_file
from project_results.workflow import WorkflowRegistry

from . import cadence as clock, class_charge, event_schedule, mineral_basis, native_flow_axes, phase_database, reaction_partitions
from .regional_history import SCHEMA as REGIONAL_GRID_SCHEMA, RegionalHistory, native_equilibrium

INPUT = 'v250_darcy_history_input'
PLAN = 'v250_history_plan'
RUN = 'v250_darcy_event_history'
PHYSICAL_CLOCK_WORKFLOW_SHA256 = 'ad56a8c786b413f1c07e3686d6ebaeddcb3892e71a442ebd7995c9406c3db2a3'
EVENT_CLOCK_WORKFLOW_SHA256 = 'd6f9fa98e634fb804586f9e4a1f2591241c651607c4de8a38dda32fbbc8d1e9f'
PRE_PERIODIC_WORKFLOW_SHA256 = '254b3518badbc6a26a2b4ffae594465c06bfb127f883582ea65806001a49a9f5'
PERIODIC_WORKFLOW_SHA256 = 'bfeb11ccaf0b452da22f343c5cc5e5a3390ac2c8f290336d0e3c0102f8db91fc'
PRE_FINITE_PHASE_WORKFLOW_SHA256 = '0063998d216d7c638ee54a5f60b6e2b5b9186c3805568b24e3a6facb537cef53'
# The following native-state revision remains equivalent across report-only fixes.
FINITE_PHASE_WORKFLOW_SHA256 = '04ae4305cff89d7f8f89a44de39da59e43a4824d1a8f91a712b58007ef0a7582'
PRE_OPENLB_ADVECTION_REPORT_SHA256 = 'd519e9b67329c130c3efe0e1e2594c5a006d83854a56e9aede1d857118095172'
PRE_CYCLE_SCHEDULE_SHA256 = '9c6fa13dbbf2b5c4b18015ecb2d7945b8063d80229becfc0e67b77a931252251'
PRE_CYCLE_BOUNDARY_SPLIT_SHA256 = '6d2b587a9661ca749f9e8f255d1eded64a5a82ef581fc1151adc22d03e5e75b7'
CYCLE_TIMELINE_VERSION = 'independent-inlet-schedule/1'
PRE_FIXED_FIELD_EXCHANGE_HISTORY_SHA256 = 'cf4bf88fa4f061b229921425612b5ecfb333ecee6e01db3c92386c5087c06bc9'
_PRE_FIXED_FIELD_EXCHANGE_COUPLING_SHA256 = '39a0275b7785ae70fba0636aa6ee0ec80ac0c8d7cd7ec5278f750ed6123a5ee2'
_FIXED_FIELD_EXCHANGE_COUPLING_SHA256 = '8585b8525cb91f82a869c19623f07e7fd1bf6ba280201e58d42be23d890362b9'
PRE_THERMODDEM_WORKFLOW_SHA256 = '4f1fe3372ed036e7b4557ce3463d2bda4849dee36edadc26b2c88d1ca07e622b'
FINITE_PHASE_LLNL_ASSEMBLY_SHA256 = '169e53f62aafcc9844e0915dfcaacc8da2bd5e2679b9c57677c1bf8d6339c479'
PERIODIC_COUPLING_OPTIONS_SHA256 = '241686c8672d371ec353e2bb57d08119d05a35a53e5316d7a6e6c9ffcfc0e196'
PRE_CVODE_WORKFLOW_SHA256 = '1e09585801ab853ebc9f558dbf0aa87a340a1c864f8b73ea2fd81eb503c9dfa1'
PRE_CVODE_FINITE_ASSEMBLY_SHA256 = 'a24ae42dfd1c69c8ab815664dc0274baa5f66eaa27c9b8bfb9a89490871ce2fc'
PRE_CVODE_NATIVE_READER_SHA256 = '973793dd5991ddbabc5e1f6da23f387f7695de7df3be5dd1651bd0ad298648f2'
PRE_REACTION_SOURCE_COUPLING_SHA256 = 'e54ce8b693e5fe93632100fedd20bea274d629040bbf9833648b26041482e7a8'
PRE_MPI_WORKBENCH_HISTORY_SHA256 = 'b4f278c0b4fb90697cb76d1ccb068e092b6bdc010a212ba8272330afc2fa159a'
PRE_MPI_WORKBENCH_FEEDBACK_SHA256 = '030e7fa8643fa743cea0793027830509c734bbcce9bf8c534ad75bc446b48723'
PRE_MPI_WORKBENCH_PENDING_SHA256 = '98f44f22a17beda1c0065eb1f880332ed74872f3704bb0446cd5a52de3243288'
PRE_NATIVE_PARTITIONS_HISTORY_SHA256 = '19d91e3cc906967b01ea58b4eb73911ce340e7a235c4d8a3a90805678313e788'
PRE_TARGETED_SOLUTION_HISTORY_SHA256 = '7863583567cc83140ba1cf442a665f6c31fbe620cd43b3c41e0a0647083d5704'
PRE_TARGETED_SOLUTION_MODULES = {
    'coupling_options.py':'07c218845b4af927a57e0855714d0cbd37806f04dfe800937748db56b606f011',
    'liquid_source_closure.py':'bd03fe2c11fc89d0776baec10be1ebebd04106ce4bc71af877a9c3312ea81c51',
    'pending_feed_state.py':'1227ad4a44f8d2f48fef75c8a6e1f7546c2fd0b73bcc9f864f5d64ffe2c78d8a',
}
PRE_REACTION_SOURCE_HISTORY_SHA256 = 'a02a6574e30f44348d73919c2946209a2135f7473379396e8d922381fcd3b3a8'
LEGACY_WORKFLOW_SHA256 = '6f1052ffd8a3f587ceb2e27f8346fea26e2925214079e8f4df42e9ae0abbd24b'

DB = 'llnl'
PHASE2 = Path(__file__).resolve().parents[3] / 'var/optional'
PRIMARY_VM, PRODUCT_VM, VM = mineral_basis.PRIMARY, mineral_basis.PRODUCTS, mineral_basis.LEGACY
PRESERVED_STOCK_REACTIVE = ('Quartz','Albite','Anorthite','Pyrite','Anhydrite','Diaspore','Pyrophyllite','Kaolinite')
ROLES = {1:'open pore candidate',2:'microporous matrix',3:'candidate removed fill',4:'dense class'}
PHI = {1:1., 2:.10, 3:1., 4:.005}
SOURCE_PHI = {**PHI, 4:0.}
FIXED_PRESSURE = 19e6
FIXED_DP = 1e4
FIXED_MU = 1e-3


def _phase_recipe(recipe_id, temp, ph, pe, totals, source):
    return dict(recipe_id=recipe_id, database_id=DB, temperature_C=temp, absolute_pressure_Pa=FIXED_PRESSURE,
                pH=ph, pe=pe, solution_units='mol/L', density_kg_L=1.,
                analytical_component_totals=totals, source=source, charge_balance_component='Cl')


# Analytical total redox elements enter the full RM component basis. The prior
# recipes were in mol/kgw; this branch explicitly uses the benchmark 1 kgw/L
# approximation to construct mol/L input. RM readback is the transported inlet.
FLUIDS = {
    'A':_phase_recipe('A',280.,7.5,4.,
        {'Na':.485,'K':.0102,'Ca':.0105,'Mg':.054,'Cl':.5654,'S':.0282,'C':.0024},
        'Local batch_SW_llnl.json seawater-like modeled endmember; applied total C and S'),
    'B':_phase_recipe('B',300.,3.5,.5,
        {'Na':.5,'Mg':.001,'Ca':.02,'K':.03,'Cl':.6,'S':.005,'Fe':.004,'Mn':.0004,'Si':.002,'Al':.0002},
        'Local batch_MH_llnl.json exploratory secondary input; applied total Fe and S'),
}


def _block_sum(values, sides, factor):
    shape = tuple(value for n in sides for value in (n, factor))
    return values.reshape(shape).sum(axis=(1, 3, 5), dtype=np.float64)


def _aggregate_face(q, shape, axis, factor):
    cuts = np.arange(factor-1, q.shape[axis], factor)
    selected = np.take(q, cuts, axis=axis)
    sizes = [(n-1,1) if d == axis else (n,factor) for d, n in enumerate(shape)]
    return selected.reshape(tuple(x for pair in sizes for x in pair)).sum(axis=(1,3,5),dtype=np.float64)


def _flux_graph(water, q_by_axis, *, axis="x"):
    drive=native_flow_axes.index(axis)
    cells = np.arange(water.size).reshape(water.shape)
    tails, heads, rates = [], [], []
    div = np.zeros_like(water)
    for dim, q in enumerate(q_by_axis):
        lower = tuple(slice(None,-1) if a == dim else slice(None) for a in range(3))
        upper = tuple(slice(1,None) if a == dim else slice(None) for a in range(3))
        div[lower] += q
        div[upper] -= q
        positive = q > 0
        keep = q != 0
        tails.append(np.where(positive,cells[lower],cells[upper])[keep])
        heads.append(np.where(positive,cells[upper],cells[lower])[keep])
        rates.append(np.abs(q[keep]))
    boundaries=tuple(tuple(end if dim==drive else slice(None) for dim in range(3)) for end in (0,-1))
    ports=-np.concatenate([div[side].ravel() for side in boundaries])
    face=np.repeat([axis+'-',axis+'+'],div[boundaries[0]].size)
    size=np.concatenate([cells[side].ravel() for side in boundaries])
    q_in = float(-ports[ports<0].sum())
    q_out = float(ports[ports>0].sum())
    interior=tuple(slice(1,-1) if dim==drive else slice(None) for dim in range(3))
    unresolved = float(np.abs(div[interior]).sum())
    if q_in <= 0 or max(abs(q_in-q_out),unresolved) > 1e-5*q_in:
        raise ValueError(f'Darcy field divergence or total boundary balance is too large ({unresolved:.3g} m³/s)')
    return SimpleNamespace(water_m3=water.ravel(),internal_from=np.concatenate(tails),
        internal_to=np.concatenate(heads),internal_q_m3_s=np.concatenate(rates),
        boundary_cell=size,boundary_face=face,boundary_outward_q_m3_s=ports,
        diffusion_endpoints=np.empty((0,2),int),diffusion_m3_s=np.empty(0)), q_in, q_out, unresolved


def shared_transport(source, grid):
    from . import directed_faces

    axis=grid['hydraulic'].get('axis','x')
    fields=directed_faces.read_grid(source,grid)
    if fields is not None:
        return directed_faces.as_graph(source['water_m3'],fields,axis=axis)
    return _flux_graph(source['water_m3'],[source[key] for key in directed_faces.FACE_FIELDS],axis=axis)


def merge_identical_stages(events):
    """Merge adjacent stages that describe the same physical conditions.

    A stage row is a declaration of a physical event boundary, not a numerical reaction
    update. Splitting one event into identical rows must therefore be a no-op; the reaction
    cadence is set separately by ``reaction_updates_per_event``.
    """
    merged=[]
    for event in events:
        if merged and event_schedule.same_conditions(event, merged[-1]):
            merged[-1]['duration_s']+=event['duration_s']
        else:
            merged.append(dict(event))
    return merged


def validate_events(events, configured=None, *, periodic=False):
    if not isinstance(events,list) or not 1 <= len(events) <= 32:
        raise ValueError('Choose between 1 and 32 stages')
    feeds=(None,*(configured['fluid_library'] if configured else ('A','B')))
    default_pressure=configured['absolute_pressure_Pa'] if configured else FIXED_PRESSURE
    drive=configured['driving_Pa'] if configured else FIXED_DP
    result=[]
    for event in events:
        name=event['name']
        t=event['temperature_C']; duration=event['duration_s']; feed=event['feed']
        if (not isinstance(name,str) or not name.strip() or len(name)>100
                or feed not in feeds or type(t) not in (float,int) or not 0<=t<=300
                or type(duration) not in (float,int) or not .001<=duration
                or not math.isfinite(duration) or (not periodic and duration>3600)):
            raise ValueError('Invalid stage label, feed, temperature or physical duration')
        pressure=event.get('absolute_pressure_Pa',default_pressure) if configured else default_pressure
        if type(pressure) not in (int,float) or not np.isfinite(pressure) or pressure <= 0:
            raise ValueError('Invalid absolute reaction pressure')
        result.append(dict(name=name.strip(), temperature_C=float(t), duration_s=float(duration),feed=feed,
                           absolute_pressure_Pa=pressure,driving_Pa=drive if feed else 0.))
    return result


def save_plan(store, project, input_id, name, events, hydraulic_mode='native_R0',
              reaction_updates_per_event=1, *, configured=None, cycle_repetitions=None):
    from .local_feedback import MODES
    from .feedback_cycle import MODE

    from .coarse_feedback import MODES as PROJECT_COARSE
    from . import directed_faces

    if hydraulic_mode not in ('native_R0',*MODES,'project_RQ',MODE,*PROJECT_COARSE.values(),'project_class_material'):
        raise ValueError('请选择可执行的水力反馈方案')
    coarse=(configured or {}).get('coarse_feedback')
    if ((hydraulic_mode in PROJECT_COARSE.values()) != bool(coarse)
            or coarse and PROJECT_COARSE.get(coarse['mode'])!=hydraulic_mode):
        raise ValueError('粗格项目反馈须使用冻结水力配置及对应的历史模式')
    reg=WorkflowRegistry(store,project)
    if reg.run(input_id)['scenario_id'] != INPUT or not isinstance(name,str) or not name.strip() or len(name)>100:
        raise ValueError('Select the registered model and enter a history name')
    grid=_read(reg,input_id,'diagnostics/initial_grid.json')
    basis=mineral_basis.from_metadata(grid)
    if (hydraulic_mode=='project_class_material')!=('class_model' in grid):
        raise ValueError('逐类别历史须使用相同材料模型构建的网格')
    drive=grid['hydraulic'].get('axis','x')
    face_method=grid.get(directed_faces.OPTION,directed_faces.NET)
    if (drive!='x' or face_method!=directed_faces.NET) and hydraulic_mode in MODES:
        raise ValueError('旧版局部反馈历史仅支持 X 向净流量参考算例')
    if configured and (set(configured['equilibrium_phases'])|set(configured.get('kinetic_phases',{})))-basis.keys():
        raise ValueError('选定反应相需先进入冻结化学网格的矿相基底')
    events=validate_events(events,configured,periodic=cycle_repetitions is not None)
    if cycle_repetitions is not None:
        event_schedule.CycleSchedule(merge_identical_stages(events),cycle_repetitions,merge_wrap=True)
    if grid.get('model_schema')==REGIONAL_GRID_SCHEMA:
        if (hydraulic_mode not in ('native_R0',MODE)
                or (hydraulic_mode==MODE and not (configured or {}).get('project_coupling'))
                or any(e['feed'] and e['driving_Pa']!=grid['hydraulic']['driving_Pa'] for e in events)):
            raise ValueError('独立水域需使用原登记压差及项目配置中的 R0 或 R1-fine。')
    if type(reaction_updates_per_event) is not int or not 1 <= reaction_updates_per_event <= 16:
        raise ValueError('Choose between 1 and 16 reaction updates per stage')
    plan_database=((configured or {}).get('database_id')
                   or (configured or {}).get('database') or DB)
    if grid.get('basis_database',plan_database)!=plan_database:
        raise ValueError('反应数据库须与初始库存登记的扩展矿相数据库一致')
    ref,_=registered_input(reg,input_id,'diagnostics/initial_grid.json')
    row=store.create_run(project,scenario_id=PLAN,title=name.strip(),run_type='analysis',status='RUNNING',
                         parameters={'source_run_id':input_id},
                         input_hashes={f'results/{input_id}/{ref["path"]}':ref['sha256']})
    run=row['run_id']
    plan=dict(run=run,source_run_id=input_id,name=name.strip(),events=events,thermal_mode='prescribed stage-uniform T(t)',
              hydraulic_feedback=hydraulic_mode,boundary=f'Fixed {drive} pressure drop when active; six closed faces during pause.',
              fluid_library=FLUIDS,phase_molar_volume_cm3_mol=basis,
              absolute_pressure_Pa=FIXED_PRESSURE,database_id=plan_database,
              database_sha256=database(plan_database)[1],
              reactive_scope='finite_quartz_feldspars_pyrite_sulfate_aluminosilicates',
              equilibrium_phases=list(PRESERVED_STOCK_REACTIVE),
              inactive_stock_policy='All remaining prescribed phases keep their full inert inventory in every cell.',
              scope_basis='Full multispecies equilibrium did not converge on 55R; restricted assemblage screened on representative 55R cells.',
              reaction_cadence=dict(updates_per_event=reaction_updates_per_event,
                                    merge_identical_stages=True))
    if face_method!=directed_faces.NET:
        plan[directed_faces.OPTION]=face_method
    if 'mineral_order' in grid:
        plan['mineral_order']=grid['mineral_order']
    plan.update(mineral_basis.copied_declarations(grid))
    if cycle_repetitions is not None:
        plan['cycle_repetitions']=cycle_repetitions
    if configured:
        if 'reaction_interval_s' in configured:
            plan['reaction_cadence']['interval_s']=clock.validate_period(configured['reaction_interval_s'])
        plan.update(configured=configured, fluid_library=configured['fluid_library'],
                    absolute_pressure_Pa=configured['absolute_pressure_Pa'],
                    equilibrium_phases=configured['equilibrium_phases'],
                    reactive_scope='User-declared equilibrium phases and conserved inert inventory',
                    scope_basis='Conditional class inventory and prescribed fluid from the registered project.')
        if 'database_id' in configured:
            database_id=configured['database_id']
            plan.update(database_id=database_id,database_sha256=database(database_id)[1],
                        phase_aliases=phase_database.aliases(database_id,basis))
        if 'kinetic_phases' in configured:
            from .finite_phase_model import kinetic_controls, kinetic_integrator

            plan['kinetic_phases']=configured['kinetic_phases']
            plan['kinetic_integrator']=kinetic_integrator(configured)
            if controls:=kinetic_controls(configured):
                plan['kinetic_controls']=controls
            plan['reactive_scope']='Declared equilibrium and finite-rate phases, with all remaining stock conserved'
        if 'equilibrium_scaling' in configured:
            plan['equilibrium_scaling']=configured['equilibrium_scaling']
        if 'gas_screen' in configured:
            plan['gas_screen']=configured['gas_screen']
    store.save_diagnostic(project,run,'history_plan.json',plan)
    store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'REGISTERED_SCENARIO'})
    return plan


def _read(reg, run, relative):
    _, path = registered_input(reg,run,relative)
    return json.loads(path.read_bytes())


def _write_snapshot(folder, source, engine, c, stock, row, accumulated):
    folder.mkdir(exist_ok=False)
    native=folder/'native'
    engine.checkpoint(native)
    native_files=reaction_partitions.members(native)
    if 'engine.raw' in native_files:
        raw=native/'engine.raw'
        with raw.open('rb') as source_raw:
            already_compressed=source_raw.read(2)==b'\x1f\x8b'
            if not already_compressed:
                source_raw.seek(0)
                temp=raw.with_suffix('.gz')
                with gzip.open(temp,'wb',compresslevel=3) as target:
                    shutil.copyfileobj(source_raw,target)
        if not already_compressed:
            temp.replace(raw)
    pore=(accumulated['class_pore_m3'].sum(axis=1) if 'class_pore_m3' in accumulated else
          source['bulk_m3'].ravel() - stock @ mineral_basis.volumes(mineral_basis.from_source(source)))
    np.savez_compressed(folder/'state.npz',concentration_mol_L=c,stock_mol=stock,pore_capacity_m3=pore,
                        **accumulated)
    from project_results.store import _write_json

    _write_json(folder/'ledger.json',row)
    return ('state.npz','ledger.json',*('native/'+str(name) for name in native_files))


def _save_snapshot(store, project, run, index, source, engine, c, stock, row, accumulated, charge=None):
    folder = store.run_dir(project,run) / 'fields' / f'stage-{index:02d}'
    if charge is None:
        names=_write_snapshot(folder,source,engine,c,stock,row,accumulated)
    else:
        with TemporaryDirectory(prefix='.class-stage-',dir=folder.parent) as work:
            staged=Path(work)/folder.name
            row['cumulative_charge']=charge.doc
            names=_write_snapshot(staged,source,engine,c,stock,row,accumulated) + ('charge_inputs.npz',)
            shutil.copyfile(charge.path,staged/'charge_inputs.npz')
            meta=json.loads((staged/'native/checkpoint.json').read_bytes())
            col=class_charge.checkpoint_header(row,meta,len(charge.inverse))
            class_charge.check_interval(charge.doc,charge.parent,float(accumulated['inlet'][col]),
                float(accumulated['outlet'][col]),(row['reaction_updates'] or {'count':1})['count'],row['time_s'])
            receipt=dict(run=run,stage_index=index,members={name:sha256_file(staged/name) for name in names},
                         admission='native_stage_checkpoint',
                         strict_event=charge.doc.get('physical_event') if charge.doc['mode']=='strict' else None)
            store.save_diagnostic(project,run,class_charge.PUBLICATION,receipt)
            staged.rename(folder)
        class_charge.register_snapshot(store,project,run,receipt,just_saved=True)
        if charge.recovery:
            charge.recovery.lock.close()
        return
    members=(folder/name for name in names)
    store._commit_artifacts(project,run,[store._describe_artifact(project,run,f,'stage_snapshot') for f in members])
    store.update_run(project,run,completed_stage_index=index)


def _initial_solution_precision(engine, concentration):
    """Invert the native mol/L conversion before the first reaction."""
    if tuple(engine.components[:3]) != ('H2O','H','O'):
        raise ValueError('Cannot recover the native initial explicit-water totals')
    scale=engine.scaling
    volume=scale.saturation*scale.phi*scale.representative_L
    water,h_excess,o_excess=concentration[:,:3].T
    gfw=float(np.asarray(engine.rm.GetGfw())[0])
    return np.column_stack(((2.*water+h_excess)*volume,(water+o_excess)*volume,
                            water*volume*gfw*1e-3))


def _reopen_snapshot(reg, run, index, engine, storage=None):
    folder = f'fields/stage-{index:02d}'
    _,index_path=registered_input(reg,run,folder+'/native/checkpoint.json')
    for name in reaction_partitions.members(index_path.parent):
        if name!='checkpoint.json':
            registered_input(reg,run,folder+'/native/'+name)
    _, arrays = registered_input(reg,run,folder+'/state.npz')
    row = _read(reg,run,folder+'/ledger.json')
    with np.load(arrays,allow_pickle=False) as z:
        state={k:z[k] for k in z.files}
    if storage is not None:
        storage.restore(state)
    precision=state.get('native_solution_scalars')
    if precision is None and index==0 and engine.component_h2o:
        precision=_initial_solution_precision(engine,state['concentration_mol_L'])
    engine.restore(reg.store.run_dir(reg.project_id,run) / folder / 'native',
                   solution_precision=precision)
    if not np.allclose(engine.concentration(),state['concentration_mol_L'],rtol=1e-11,atol=1e-12):
        # The host's frozen-transport concentrations are saved at full precision.
        # Reject discrepancies remaining after the validated rounding supplement.
        raise ValueError('Restored RM concentrations differ from the registered stage state')
    return state,row


def coupled_code_paths(config):
    from . import coupling_options, finite_phase_model

    paths = coupling_options.code_paths(config['feedback'])
    if 'class_model' in config:
        paths += tuple(Path(__file__).with_name(name) for name in ('class_material.py','class_hydraulics.py'))
        paths += (Path(finite_phase_model.__file__),Path(ReactionModule.__init__.__code__.co_filename))
        if config['class_model'].get('capacity_limited_precipitation'):
            paths += (Path(__file__).with_name('class_precipitation.py'),)
        if 'charge_policy' in config['class_model']:
            paths += tuple(Path(__file__).with_name(name) for name in ('class_charge.py','charge_policy.py','supply_recovery.py'))
    chem=config.get('chemistry',{})
    if chem.get('database')==phase_database.THERMODDEM or chem.get(mineral_basis.DATABASE_VOLUMES):
        rc3=Path(__file__).parent.parent/'rc3'
        paths += (Path(phase_database.__file__),rc3/'fluids.py',rc3/'phases.py')
    if finite_phase_model.configured(chem):
        rc3=Path(__file__).parent.parent/'rc3'
        paths += (Path(finite_phase_model.__file__),rc3/'kinetic_laws.py',rc3/'reaction.py')
    if 'thermal' in config:
        paths += (Path(__file__).with_name('spatial_heat.py'),)
        if 'regional_transport' in config.get('chemistry', {}):
            paths += (Path(__file__).with_name('regional_heat.py'),)
    if 'regional_transport' in config.get('chemistry', {}):
        if coupling_options.connected_storage(config['feedback']):
            paths += (Path(__file__).with_name('regional_storage.py'),)
        if config['feedback']['mode']==coupling_options.FINE:
            from .regional_pipeline import hydraulic_code

            paths += (Path(__file__).with_name('regional_feedback.py'),*hydraulic_code())
            if config['hydraulics']['backend']=='petsc':
                from .regional_petsc import solver_paths

                paths += solver_paths()
    if config.get('resources',{}).get('chemistry_backend')=='mpi':
        paths += tuple(Path(__file__).with_name(name) for name in
                       ('partitioned_reaction.py','reaction_partitions.py','mpi_reaction_transport.py'))
    return paths


PRE_EQUILIBRIUM_SCALING_HISTORY_SHA256='84cc99b58399e45627e45e2a764de63a2b5ade9ce9606c4e53f0bb0529eeeb22'


PRE_KINETIC_CONTROLS_HISTORY_SHA256='e34481b3c7a00ec5960034e8c79ed4ad9fb3ee8ea63ecdb7fe009500dfb1bdbe'
PRE_DIRECTED_GRID_HISTORY_SHA256='39bd2aa55f02d4286eb71c08a4cb8ebb53a7fc0ff01e3126bf7183bef786a81d'
PRE_REGIONAL_AXIS_HISTORY_SHA256='a2754edcf943d1c06608135fcc562faf34592e6e84e15d127765953cdd59993f'
PRE_NATIVE_AXIS_HISTORY_SHA256='586d6bf8cb6075ae6616a107eb88fa3e05ed14f263ca2a6f0517f671ab4cfbe9'
PRE_GYPSUM_HISTORY_SHA256='9b4020864f48d6f92877b7395e9eb69b55cd735a83d7059b499af308a04b7e39'
PRE_PROJECT_COARSE_HISTORY_SHA256='438d73b9e669fbce04cbeb41ae30af3b102438a8f3c096f43de22eed458118ba'
_COARSE_OPTIONS_SHA256='d886126e1b5e6167c75e5e0f853c411e4ece645dbd247d25a0c295abe9e5f5db'
_KINETIC_CONTROLS_BACKCOMPAT = {
    'finite_phase_model.py': ('4a66d09f487e3d2441b319b0dfef035ecf02d4b3945264bc6328968576f06f89',
                              '3b972e9775e65677ed83cfe63caa729d8a48c2a2b8a53aca7938373ac5075b39'),
    'reaction.py': ('242e33cb98cdec712f2cb67dc8ea5c6d9d172263eaa50fc3460a3321d6bf052b',
                    'ea60b9b351bdc0da3a2a30a093fd5629428de38242bf987b9dabc0acf0cbcea4'),
}


def _keep_default_kinetic_fingerprints(hashes):
    for name,(current,previous) in _KINETIC_CONTROLS_BACKCOMPAT.items():
        if hashes.get(name)==current:
            hashes[name]=previous
    return hashes


def finite_kernel_paths():
    rc3=Path(__file__).parents[1]/'rc3'
    return (Path(__file__).with_name('finite_phase_model.py'),rc3/'reaction.py',rc3/'kinetic_options.py')


def finite_kernel_fingerprints(custom_controls=False):
    paths=finite_kernel_paths()
    from geochemistry.rc3.native_failure import preceding_digest

    hashes={item.name:preceding_digest(item.name,sha256_file(item))
            for item in (paths if custom_controls else paths[:-1])}
    return hashes if custom_controls else _keep_default_kinetic_fingerprints(hashes)


def workflow_fingerprint(integrator):
    # The new option keeps the default native model and prior numerical behavior.
    return PRE_TARGETED_SOLUTION_HISTORY_SHA256 if integrator=='cvode' else PRE_CVODE_WORKFLOW_SHA256


def reaction_source_fingerprint(feedback):
    from . import coupling_options

    if coupling_options.solution_update(feedback)=='full_raw':
        return PRE_TARGETED_SOLUTION_HISTORY_SHA256
    return PRE_NATIVE_PARTITIONS_HISTORY_SHA256


# Exact pre-change signatures for archives with unchanged face operators.
_PRE_DIRECTED_GRID_CODE = {
    'directed_faces.py': ('dc9e1e6b2d7dc59b7999063a39a4c5553f29bbe15cb3070fedde5b9ad68425cf',
                           'b77a1425c088a0b5a31f7d1fa764f72235bd893770cfc1fd5d98c347c09eece6'),
    'coarse_feedback.py': ('f61250018d7b56b58381e4efb57bdcd02a8f433bd6bbd860b06a9347d4502e59',
                            '39fbc90fcb960a082b9da30864bd968127294ab3c103d47ebf09b92cc9f2d46d'),
    'fixed_exchange.py': ('901bce125110a8a4a9f563fedeff31205746a9d8cd65881d25a6fe3521c4fa94',
                           '9215bc64c34da2f4bc6379e836928a81278675cca5214022f64debd135f59324'),
}


def retain_archived_face_fingerprints(hashes):
    for name,(current,previous) in _PRE_DIRECTED_GRID_CODE.items():
        if hashes.get(name)==current:
            hashes[name]=previous
    return hashes


def previous_native_capture_revision():
    from geochemistry.rc3.native_failure import preceding_digest

    return preceding_digest('history.py',sha256_file(Path(__file__)))


def shared_face_fingerprints():
    from .regional_petsc import unaffected_history_revision

    faces=Path(__file__).with_name('directed_faces.py')
    return {'history.py':unaffected_history_revision(previous_native_capture_revision()),
            faces.name:sha256_file(faces)}


def coarse_fingerprints(paths, axis, basis, face_method='net'):
    hashes={p.name:sha256_file(p) for p in paths}
    if face_method=='net':
        retain_archived_face_fingerprints(hashes)
    if axis=='x':
        hashes={name:native_flow_axes.prior_x_code(name,value) for name,value in hashes.items()}
        if basis==mineral_basis.LEGACY:
            mineral_basis.legacy_file_signatures(hashes)
    return hashes


def coupling_fingerprints(config, *, periodic_legacy=False):
    from . import coupling_options

    from geochemistry.rc3.native_failure import preceding_digest

    hashes = {item.name: preceding_digest(item.name,sha256_file(item)) for item in coupled_code_paths(config)}
    if ('charge_policy' not in config.get('class_model',{}) and
            hashes.get('partitioned_reaction.py')=='c4b7a4e1f756d1d450dd8820d6bbce166e4c5531961030aee77660581d60074a'):
        # The two new worker commands are unreachable in these frozen plans.
        hashes['partitioned_reaction.py']='3b76ec90cd130d439fcce8b3ee8ca70f44338234584fb371d350875037ed086d'
    if config.get('chemistry',{}).get('shared_face_transport','net')=='net':
        retain_archived_face_fingerprints(hashes)
    hydraulics=config.get('hydraulics',{})
    if not (hydraulics.get('backend')=='petsc' and 'regional_transport' in config.get('chemistry',{})):
        retain_direct_regional_fingerprints(hashes)
    drive=hydraulics.get('axis','x')
    if drive=='x':
        hashes={name:native_flow_axes.prior_x_code(name,value) for name,value in hashes.items()}
        retain_regional_x_fingerprints(hashes)
    else:
        hashes['native_flow_axes.py']=sha256_file(Path(native_flow_axes.__file__))
    if mineral_basis.for_config(config)==mineral_basis.LEGACY:
        mineral_basis.legacy_file_signatures(hashes)
    else:
        hashes['mineral_basis.py']=sha256_file(Path(mineral_basis.__file__))
    fixed_exchange = coupling_options.fixed_exchange_enabled(config['feedback'])
    if (config['feedback']['mode'] not in coupling_options.COARSE_MODES
            and hashes['coupling_options.py']==_COARSE_OPTIONS_SHA256):
        hashes['coupling_options.py']=_FIXED_FIELD_EXCHANGE_COUPLING_SHA256
    coupling_digest = hashes['coupling_options.py']
    if not fixed_exchange and coupling_digest == _FIXED_FIELD_EXCHANGE_COUPLING_SHA256:
        hashes['coupling_options.py'] = _PRE_FIXED_FIELD_EXCHANGE_COUPLING_SHA256
    if config.get('resources',{}).get('chemistry_backend')!='mpi' and drive=='x':
        hashes['feedback_cycle.py']=PRE_MPI_WORKBENCH_FEEDBACK_SHA256
        if 'pending_feed_state.py' in hashes:
            hashes['pending_feed_state.py']=PRE_MPI_WORKBENCH_PENDING_SHA256
    chemistry=config.get('chemistry',{})
    if chemistry.get('kinetic_controls'):
        native=Path(__file__).parents[1]/'rc3/kinetic_options.py'
        hashes[native.name]=sha256_file(native)
    else:
        _keep_default_kinetic_fingerprints(hashes)
    if ('finite_phase_model.py' in hashes and chemistry.get('kinetic_integrator','rk')=='rk'
            and 'equilibrium_scaling' not in chemistry and not chemistry.get('kinetic_controls')):
        hashes['finite_phase_model.py']=(FINITE_PHASE_LLNL_ASSEMBLY_SHA256
            if chemistry.get('database',DB)==DB else PRE_CVODE_FINITE_ASSEMBLY_SHA256)
        hashes['reaction.py']=PRE_CVODE_NATIVE_READER_SHA256
    if not coupling_options.post_reaction_storage(config['feedback']):
        hashes['coupling_options.py'] = PRE_REACTION_SOURCE_COUPLING_SHA256
    elif coupling_options.solution_update(config['feedback'])=='full_raw':
        hashes.update(PRE_TARGETED_SOLUTION_MODULES)
    if periodic_legacy:
        if coupling_options.connected_storage(config['feedback']) or 'thermal' in config:
            raise ValueError('Connected storage requires its own frozen workflow')
        hashes['coupling_options.py'] = PERIODIC_COUPLING_OPTIONS_SHA256
    if fixed_exchange:
        hashes['coupling_options.py'] = coupling_digest
    return hashes


def retain_direct_regional_fingerprints(hashes):
    # The PETSc branch leaves the direct discretization and legacy archive identities intact.
    equivalent = {
        'regional_pipeline.py': ('643032e1872f3926c8f9f64ac61410636b0aa885e7395e361be84854f9f41967',
                                 '35358aa9e2ceefd4af41aca20905baabc37ecdfc941bc7a6cd22b8f54194bc8f'),
        'regional_feedback.py': ('7aa92f4382e3b889dbbee9e26f6ff3e8dfc57b33f25d4303a5e8e46504f8d2a6',
                                 '26cc4d469349c8bbdd044f56f5d13019ab45ce2c6f1676320bf5132afcbc8b10'),
    }
    for name, (current, predecessor) in equivalent.items():
        if hashes.get(name)==current:
            hashes[name]=predecessor


PRE_REGIONAL_PETSC_HISTORY_SHA256='9682807b85b8a555247f9247c5b3213d6711784603735ad0246c71bd6623e579'


# The X layout retains its registered numerical operators. Only exact revisions match.
_PRE_REGIONAL_X_SIGNATURES = {
    'regional_pipeline.py': ('35358aa9e2ceefd4af41aca20905baabc37ecdfc941bc7a6cd22b8f54194bc8f',
                              '474ef81c8be2248bf60f0843a8e86117a2162d6b159727a3f75f91fbaadeed43'),
    'water_regions.py': ('437efca9018ea637ed126280d02bfa064511950771699b65eebac9f2a8cd7b49',
                          '8890066f76a0da6046da35ea987446bf51fd35ce931aa45cee91790e4ce2358b'),
    'regional_history.py': ('8f8115eec5bee17bc4ed608197c7872a7f25b4e5432c0911c4f35d2a35d007d4',
                             'bb82f399ff29d73a550099fbbd7fdb8c9552f7c03a8abaac239ff14edb5c4749'),
    'regional_storage.py': ('9e5788b42a4be01fc2e2c114eaadf25a83b0254f97a3a22463ca5e120d2745ef',
                             'b678e692c2d9221a02622b4735c95267b7798c4aa8f6b441e8c7b78280514299'),
    'regional_feedback.py': ('26cc4d469349c8bbdd044f56f5d13019ab45ce2c6f1676320bf5132afcbc8b10',
                              'f77b29a502838c16a16c87ae84ffe63edaef3bf6615e1c3aa7825e4030ba4fae'),
}


def retain_regional_x_fingerprints(hashes):
    for name,(current,previous) in _PRE_REGIONAL_X_SIGNATURES.items():
        if hashes.get(name)==current:
            hashes[name]=previous
    return hashes


def regional_workflow_fingerprints(axis='x'):
    base=Path(__file__).parent
    hashes={name:sha256_file(base/name) for name in ('regional_history.py','water_regions.py')}
    return retain_regional_x_fingerprints(hashes) if axis=='x' else hashes


def frozen_long_fingerprints(implicit=False):
    base=Path(__file__).parent.parent/'v200'
    result={name:sha256_file(base/name) for name in ('frozen_exponential.py','frozen_long_interval.py')}
    if implicit:
        result['implicit_transport.py']=sha256_file(Path(__file__).with_name('implicit_transport.py'))
    return result


def checkpoint_reader_fingerprints():
    base=Path(__file__).parent.parent/'rc3'
    return _keep_default_kinetic_fingerprints(
        {name:sha256_file(base/name) for name in ('reaction.py','native_precision.py')})


def _precipitation_parent(reg, plan_id, fork):
    if not isinstance(fork,dict) or set(fork)!={'run','stage','targets'} or type(fork['stage']) is not int:
        raise ValueError('局部沉淀分支需要父运行、接受阶段编号和目标类别')
    parent, stage = fork['run'], fork['stage']
    saved = reg.store.read_manifest(reg.project_id,parent)
    if (saved.get('project_id')!=reg.project_id or saved.get('run_id')!=parent or
            saved['scenario_id']!=RUN or saved['status'] not in ('COMPLETED','INTERRUPTED') or
            saved['parameters']['source_run_id']!=plan_id or saved['parameters'].get('precipitation_fork') or
            not 1<=stage<=(saved.get('completed_stage_index') or 0) or
            saved['parameters']['engine_sha256']!=engine_sha256()):
        raise ValueError('局部沉淀分支需要同一方案、引擎和有效接受父态')
    names = [f'fields/stage-{j:02d}/ledger.json' for j in range(stage+1)]
    names.extend(f'fields/stage-{stage:02d}/{name}' for name in
                 ('state.npz','native/checkpoint.json','charge_inputs.npz'))
    return {f'results/{parent}/{name}':registered_input(reg,parent,name)[0]['sha256'] for name in names}


def queue_history(store,project,plan_id,thermal_run=None, *, stage_identity=None, project_job=None,
                  precipitation_fork=None):
    reg=WorkflowRegistry(store,project)
    if reg.run(plan_id)['scenario_id'] != PLAN:
        raise ValueError('Select a registered candidate history')
    plan=_read(reg,plan_id,'diagnostics/history_plan.json')
    input_id=plan['source_run_id']
    pinned={}
    for owner,path in ((plan_id,'diagnostics/history_plan.json'),(input_id,'diagnostics/initial_grid.json'),
                       (input_id,'fields/initial_grid.npz')):
        ref,_=registered_input(reg,owner,path)
        pinned[f'results/{owner}/{path}']=ref['sha256']
    title=plan['name']
    grid=_read(reg,input_id,'diagnostics/initial_grid.json')
    regional=grid.get('model_schema')==REGIONAL_GRID_SCHEMA
    if regional and thermal_run:
        raise ValueError('独立水域需要按分区定义热边界和温度，不能直接套用笛卡尔热场。')
    coupled=(plan.get('configured') or {}).get('project_coupling')
    coupled_code=None
    if coupled:
        cfg_owner=coupled['job']
        path='diagnostics/project_configuration.json'
        ref,_=registered_input(reg,cfg_owner,path)
        pinned[f'results/{cfg_owner}/{path}']=ref['sha256']
        project_config=_read(reg,cfg_owner,path)
        if precipitation_fork is not None:
            from .class_material import restrict_precipitation

            inherited=_precipitation_parent(reg,plan_id,precipitation_fork)
            if (thermal_run or grid.get('class_model',{}).get('charge_policy')!=class_charge.charge_policy.VERSION or
                    not 1<=precipitation_fork['stage']<=len(plan['events'])):
                raise ValueError('分支入口只接受已记录电荷账本的阶段父态，并需存在剩余供液事件')
            pinned.update(inherited)
            project_config=restrict_precipitation(project_config,mineral_basis.from_metadata(grid),
                                                   precipitation_fork['targets'])
        coupled_code=coupling_fingerprints(project_config)
    elif precipitation_fork is not None:
        raise ValueError('局部沉淀分支需要已登记的逐类耦合方案')
    if thermal_run:
        if 'cycle_repetitions' in plan:
            raise ValueError('周期计划使用集成空间热或逐阶段温度。已有热重放只覆盖原计划事件。')
        from .thermal_diagnostic import SCENARIO
        thermal=reg.run(thermal_run)
        heat=_read(reg,thermal_run,'diagnostics/thermal_sensitivity.json')
        if thermal['scenario_id']!=SCENARIO or thermal['status']!='COMPLETED' or heat['plan']!=plan_id:
            raise ValueError('The computed heat field must be registered to the same event plan')
        for index in range(1,len(plan['events'])+1):
            path=f'fields/temperature-{index:02d}.vti'
            ref,_=registered_input(reg,thermal_run,path)
            pinned[f'results/{thermal_run}/{path}']=ref['sha256']
        title+=' · spatial thermal forcing'
    parameters=dict(source_run_id=plan_id, source_grid_run_id=input_id, thermal_run=thermal_run,
                    python_sha256=sha256_file(Path(__file__)),engine_sha256=engine_sha256(),
                    checkpoint_reader_sha256=checkpoint_reader_fingerprints())
    if grid.get('shared_face_transport')=='directed':
        parameters['shared_face_code_sha256']=shared_face_fingerprints()
    if plan.get('kinetic_integrator')=='cvode' or 'equilibrium_scaling' in plan or plan.get('kinetic_controls'):
        parameters['finite_kernel_sha256']=finite_kernel_fingerprints(bool(plan.get('kinetic_controls')))
    if (plan.get('configured') or {}).get('coarse_feedback'):
        from .coarse_feedback import code_paths

        axis=plan['configured']['coarse_feedback']['hydraulics']['axis']
        parameters['coarse_feedback_sha256']=coarse_fingerprints(code_paths(),axis,mineral_basis.from_metadata(plan),
                                                                  grid.get('shared_face_transport','net'))
    if 'cycle_repetitions' in plan:
        parameters['cycle_schedule_sha256']=sha256_file(Path(event_schedule.__file__))
        parameters['cycle_transport_sha256']=frozen_long_fingerprints(bool((plan.get('configured') or {}).get('implicit_transport_substeps')))
    if stage_identity is not None:
        parameters['stage_identity']=stage_identity
    if project_job is not None:
        parameters['project_pipeline_job']=project_job
    if precipitation_fork is not None:
        parameters['precipitation_fork']=precipitation_fork
    if coupled_code is not None:
        parameters['coupled_code_sha256']=coupled_code
    if regional:
        parameters['regional_code_sha256']=regional_workflow_fingerprints(grid['hydraulic'].get('axis','x'))
    run=store.create_run(project,scenario_id=RUN,title=title,run_type='reactive',status='QUEUED',
                         parameters=parameters,input_hashes=pinned)['run_id']
    if precipitation_fork is not None:
        store.update_run(project,run,completed_stage_index=precipitation_fork['stage'])
    store.save_diagnostic(project,run,'workflow_source.py',Path(__file__))
    if 'cycle_repetitions' in plan:
        store.save_diagnostic(project,run,'cycle_schedule_source.py',Path(event_schedule.__file__))
    return run


def transport_windows(start, end, hydraulic_period, thermal_period):
    for left,right in clock.windows(start,end,period_s=hydraulic_period):
        yield from clock.windows(left,right,period_s=thermal_period)


def event_intervals(events, cycle, total_s, *, first=0, checkpoint_s=0.):
    """Traverse whole physical stages from the last committed stage time."""
    stage_count = cycle.count if cycle else len(events)
    start = checkpoint_s
    for position in range(first, stage_count):
        if cycle:
            event, expected_start, end = cycle.event_at(position)
            if start != expected_start:
                raise ValueError('Restart time does not match its registered periodic stage')
        else:
            event = events[position]
            end = total_s if position == stage_count-1 else start+event['duration_s']
        yield position, event, start, end
        start = end


def inlet_boundary_schedule(graph, feed, total_s):
    """Bind only the incoming ports in the transport operator for one feed."""
    if feed is None:
        return {}
    incoming = graph.boundary_face[graph.boundary_outward_q_m3_s < 0]
    return {face:[dict(start_s=0.,end_s=total_s,recipe_id=feed)] for face in set(incoming)}


def run_history(store,project,run,*,threads=1,capture_native_failures=False):
    lock=store.run_dir(project,run)/'execution'
    with _path_lock(lock):
        while True:
            try:
                return _run_history(store,project,run,threads,capture_native_failures)
            except class_charge.ReplayFromParent:
                continue


def _run_history(store,project,run,threads,capture_native_failures):
    from geochemistry.rc3.fluids import master_species

    opened=perf_counter()
    reg=WorkflowRegistry(store,project)
    with ExitStack() as resources:
        record=store.read_manifest(project,run)
        if record['scenario_id']!=RUN or record['status'] not in ('QUEUED','INTERRUPTED','FAILED','RUNNING'):
            raise ValueError('Select a queued or interrupted history')
        if (record['parameters']['python_sha256'] not in (sha256_file(Path(__file__)),LEGACY_WORKFLOW_SHA256,
                    EVENT_CLOCK_WORKFLOW_SHA256,PHYSICAL_CLOCK_WORKFLOW_SHA256,PRE_PERIODIC_WORKFLOW_SHA256,
                    PERIODIC_WORKFLOW_SHA256,PRE_FINITE_PHASE_WORKFLOW_SHA256,FINITE_PHASE_WORKFLOW_SHA256,
                    PRE_THERMODDEM_WORKFLOW_SHA256,PRE_OPENLB_ADVECTION_REPORT_SHA256,
                    PRE_CYCLE_SCHEDULE_SHA256,PRE_CVODE_WORKFLOW_SHA256,PRE_REACTION_SOURCE_HISTORY_SHA256,
                    PRE_TARGETED_SOLUTION_HISTORY_SHA256,PRE_NATIVE_PARTITIONS_HISTORY_SHA256,
                    PRE_MPI_WORKBENCH_HISTORY_SHA256,PRE_CYCLE_BOUNDARY_SPLIT_SHA256,
                    PRE_FIXED_FIELD_EXCHANGE_HISTORY_SHA256,PRE_KINETIC_CONTROLS_HISTORY_SHA256,
                    PRE_PROJECT_COARSE_HISTORY_SHA256,PRE_GYPSUM_HISTORY_SHA256,PRE_NATIVE_AXIS_HISTORY_SHA256,
                    PRE_REGIONAL_AXIS_HISTORY_SHA256,PRE_DIRECTED_GRID_HISTORY_SHA256,
                    PRE_REGIONAL_PETSC_HISTORY_SHA256,previous_native_capture_revision(),
                    '98281229562367cb3afa65a3c214cf7221ebbdad808eb19f81e34ac08cc9c9a1',
                    'ed73ee6d17065b3077bbee0faa46eefffa27b2e39e68447ddb5da7f46f400754',
                    'b5667473c840fdcfb6f7fce8b2c613dde631b560c75868682b50a01821f7b127', 'c9811a6e72d4d8ba9190a115f03adec0e46fe26bacca0c0481315392dfc6c000')
                or record['parameters']['engine_sha256']!=engine_sha256()):
            raise ValueError('This history requires its registered engine and workflow revision')
        reader=record['parameters'].get('checkpoint_reader_sha256')
        current_reader=checkpoint_reader_fingerprints()
        prior_reader=current_reader | {'reaction.py':PRE_CVODE_NATIVE_READER_SHA256}
        if reader is not None and reader not in (current_reader,prior_reader):
            raise ValueError('This history requires its registered native checkpoint reader')
        store.update_run(project,run,status='RUNNING',error=None)
        engine=None
        try:
            plan_id=record['parameters']['source_run_id']
            input_id=record['parameters']['source_grid_run_id']
            fork=record['parameters'].get('precipitation_fork')
            if fork and any(record['input_hashes'].get(key)!=value
                            for key,value in _precipitation_parent(reg,plan_id,fork).items()):
                raise ValueError('局部沉淀分支的接受父态身份已改变')

            def snapshot_owner(stage):
                return fork['run'] if fork and stage<=fork['stage'] else run

            for owner,path in ((plan_id,'diagnostics/history_plan.json'),(input_id,'diagnostics/initial_grid.json'),
                               (input_id,'fields/initial_grid.npz')):
                ref,_=registered_input(reg,owner,path)
                if ref['sha256']!=record['input_hashes'].get(f'results/{owner}/{path}'):
                    raise ValueError('A pinned history source changed')
            plan=_read(reg,plan_id,'diagnostics/history_plan.json')
            cfg=_read(reg,input_id,'diagnostics/initial_grid.json')
            from . import directed_faces, feedback_cycle
            from .openlb_transport import BACKEND as OPENLB_BACKEND

            openlb=cfg['hydraulic'].get('backend_id')==OPENLB_BACKEND
            _,p=registered_input(reg,input_id,'fields/initial_grid.npz')
            with np.load(p,allow_pickle=False) as packed:
                source={k:packed[k] for k in packed.files}
            basis=mineral_basis.from_source(source)
            if (list(basis.items())!=list(mineral_basis.from_metadata(cfg).items())
                    or list(basis.items())!=list(mineral_basis.from_metadata(plan).items())):
                raise ValueError('The plan, grid and solid volume basis do not match')
            phase_volume=mineral_basis.volumes(basis)
            configured=plan.get('configured')
            periodic='cycle_repetitions' in plan
            from .implicit_transport import ImplicitTransport, OPTION as implicit_option

            implicit_steps=(configured or {}).get(implicit_option)
            initial_liquid_relaxation=(configured or {}).get('initial_liquid_relaxation_s')
            if periodic and (record['parameters'].get('cycle_schedule_sha256')!=sha256_file(Path(event_schedule.__file__))
                             or record['parameters'].get('cycle_transport_sha256')!=frozen_long_fingerprints(bool(implicit_steps))):
                raise ValueError('This history requires its registered cycle scheduler and transport')
            events=validate_events(plan['events'],configured,periodic=periodic)
            heat_id=record['parameters'].get('thermal_run')
            region=None
            if cfg.get('model_schema')==REGIONAL_GRID_SCHEMA:
                if (heat_id
                        or plan.get('hydraulic_feedback') not in ('native_R0','R0','project_R1_fine')
                        or any(e['feed'] and e['driving_Pa']!=cfg['hydraulic']['driving_Pa'] for e in events)):
                    raise ValueError('独立水域使用原登记压差与本域配置的时间和热边界。')
                axis=cfg['hydraulic'].get('axis','x')
                if record['parameters'].get('regional_code_sha256')!=regional_workflow_fingerprints(axis):
                    raise ValueError('Regional topology and transport must match the registered code')
                region=RegionalHistory(source,cfg['factor'],phase_volume)
                if region.axis!=axis:
                    raise ValueError('Regional flow axis differs from the frozen grid')
                if (not np.array_equal(source['water_m3'],region.water)
                        or not np.array_equal(source['bulk_m3'],region.bulk)
                        or not np.array_equal(source['stock_mol'],region.stock)):
                    raise ValueError('Regional reactor geometry disagrees with its registered views')
            elif 'native_region' in source:
                raise ValueError('Regional chemistry input requires the registered regional model schema')
            cadence=plan.get('reaction_cadence') or {}
            updates=int(cadence.get('updates_per_event',1))
            interval=clock.validate_period(cadence['interval_s']) if 'interval_s' in cadence else None
            if not 1 <= updates <= 16:
                raise ValueError('Invalid reaction cadence in this plan')
            if not heat_id and cadence.get('merge_identical_stages',True):
                events=merge_identical_stages(events)
            cycle=event_schedule.CycleSchedule(events,plan['cycle_repetitions'],merge_wrap=True) if periodic else None
            stage_temperatures=[]
            if heat_id:
                from .native_structure import _pv
                for index,event in enumerate(events,1):
                    name=f'fields/temperature-{index:02d}.vti'
                    ref,path=registered_input(reg,heat_id,name)
                    if ref['sha256']!=record['input_hashes'].get(f'results/{heat_id}/{name}'):
                        raise ValueError('Pinned thermal field changed')
                    field=_pv().read(path)
                    if tuple(n-1 for n in field.dimensions[::-1])!=source['water_m3'].shape:
                        raise ValueError('Thermal grid and chemistry grid differ')
                    t=np.asarray(field.cell_data['Temperature [deg C]'],dtype=float).copy()
                    if not np.isfinite(t).all():
                        raise ValueError('Thermal field has invalid temperatures')
                    stage_temperatures.append(t)
            reaction_db=plan.get('database_id',DB)
            if plan['database_sha256'] != database(reaction_db)[1]:
                raise ValueError('Phase or thermodynamic database identity changed')
            if region is not None:
                graph,q_in,q_out=region.open,region.qin,region.qout
            else:
                graph,q_in,q_out,_=shared_transport(source,cfg)
            face_method=cfg.get(directed_faces.OPTION,directed_faces.NET)
            if face_method!=plan.get(directed_faces.OPTION,directed_faces.NET):
                raise ValueError('Frozen shared-face transport method differs between the grid and the plan')
            if (face_method==directed_faces.DIRECTED
                    and record['parameters'].get('shared_face_code_sha256')!=shared_face_fingerprints()):
                raise ValueError('This history requires its registered directed shared-face operator')
            water=graph.water_m3
            if np.any(water<=0):
                raise ValueError('The native reaction backend requires positive water in every coarse cell')
            feedback_mode=plan.get('hydraulic_feedback','native_R0')
            feedback=None
            fine=None
            options={}
            thermal_options=None
            post_reaction_storage=False
            native_update='full_raw'
            mpi_chemistry=False
            material=None
            assembly_mask=None
            material_flow=None
            frozen_chemistry=False
            project_coupling=(configured or {}).get('project_coupling')
            if project_coupling:
                from . import coupling_options, project_pipeline
                owner=project_coupling['job']
                cfg_path='diagnostics/project_configuration.json'
                ref,_=registered_input(reg,owner,cfg_path)
                if ref['sha256']!=record['input_hashes'].get(f'results/{owner}/{cfg_path}'):
                    raise ValueError('Frozen coupled project configuration changed')
                project_config=_read(reg,owner,cfg_path)
                if project_pipeline.identity(project_config)!=project_coupling['configuration_sha256']:
                    raise ValueError('Coupled history and frozen project configuration disagree')
                options=project_config['feedback']
                post_reaction_storage=coupling_options.post_reaction_storage(options)
                native_update=coupling_options.solution_update(options)
                mpi_chemistry=project_config['resources'].get('chemistry_backend')=='mpi'
                if feedback_mode=='project_class_material':
                    from .class_material import MaterialState, restrict_precipitation
                    from .class_hydraulics import ClassFlow
                    if cfg['class_model']!=project_config['class_model'] or cfg['material_rows']!=project_config['classes']:
                        raise ValueError('冻结的类别配置与库存网格不对应')
                    material=MaterialState.create(source,project_config,basis)
                    if fork:
                        assembly_mask=material.native_masks()
                        project_config=restrict_precipitation(project_config,basis,fork['targets'])
                        cfg=cfg | {'class_model':project_config['class_model']}
                        material=MaterialState.create(source,project_config,basis)
                    material_flow=ClassFlow(source,cfg,material,project_config['hydraulics'])
                    frozen_chemistry=cfg['class_model']['chemistry']=='frozen'
                if mpi_chemistry and material is None and (not post_reaction_storage or native_update!='targeted' or region is not None):
                    raise ValueError('MPI chemistry requires targeted post-reaction pressure on the shared grid')
                thermal_options=project_config.get('thermal')
                if post_reaction_storage and region is not None:
                    raise ValueError('Post-reaction pressure closure requires the shared chemical grid')
                periodic_legacy=record['parameters']['python_sha256']==PERIODIC_WORKFLOW_SHA256
                if record['parameters'].get('coupled_code_sha256')!=coupling_fingerprints(
                        project_config,periodic_legacy=periodic_legacy):
                    raise ValueError('This coupled history requires its frozen workflow modules')
            if region is not None and project_coupling and (
                    options['mode'] not in ('R0',coupling_options.FINE) or
                    ('water_storage' in options and not coupling_options.connected_storage(options))):
                raise ValueError('Regional coupled history requires R0 or R1-fine and fixed or connected storage')
            if feedback_mode==feedback_cycle.MODE:
                if not project_coupling or options['mode']!=coupling_options.FINE:
                    raise ValueError('R1-fine requires a frozen project configuration')
                if region is not None:
                    from .regional_feedback import MaskedNativeFeedback

                    fine=MaskedNativeFeedback(reg,run,input_id,project_config,source,region)
                else:
                    fine=feedback_cycle.NativeFeedback(reg,run,input_id,project_config,source)
            variable=material is not None or fine is not None or 'water_storage' in options or thermal_options is not None or region is not None
            if variable and heat_id:
                raise ValueError('The registered spatial heat replay uses the fixed reference Darcy field')
            initial_water_volume=float(water.sum())
            hydraulic_intervals=[]
            coarse=(configured or {}).get('coarse_feedback')
            if coarse:
                from . import coarse_feedback

                if variable or heat_id or coarse_feedback.MODES.get(coarse['mode'])!=feedback_mode:
                    raise ValueError('Coarse feedback requires the single common grid and fixed transport storage')
                fingerprint=coarse_fingerprints(coarse_feedback.code_paths(),cfg['hydraulic'].get('axis','x'),
                                                basis,face_method)
                if record['parameters'].get('coarse_feedback_sha256')!=fingerprint:
                    raise ValueError('This history requires the registered coarse feedback operator')
                feedback=coarse_feedback.CoarseStageFlow(source,cfg,coarse)
            elif feedback_mode=='project_RQ' and configured:
                scale=configured['rq_factor']
                graph.internal_q_m3_s*=scale
                graph.boundary_outward_q_m3_s*=scale
                q_in*=scale
                q_out*=scale
            elif feedback_mode not in ('native_R0','R0',feedback_cycle.MODE,'project_class_material'):
                from .local_feedback import StageFlow
                if heat_id:
                    raise ValueError('The spatial heat forcing is bound to the archived native Darcy flux')
                feedback=StageFlow(source,cfg,feedback_mode)
            fixed_exchange=None
            if project_coupling and coupling_options.fixed_exchange_enabled(options):
                from .fixed_exchange import FixedExchange

                fixed_exchange=FixedExchange(reg,cfg,source,options)
                if not variable:
                    fixed_exchange.apply(graph,source['water_m3'],active=True)
            active_flow=None
            phase_flow={}
            transport_qin,transport_qout=q_in,q_out
            phases=tuple(basis)
            stock=source['stock_mol']
            native_stock=stock if material is None else material.active_stock()
            bulk=source['bulk_m3'].ravel()
            recipes=list(plan['fluid_library'].values())
            preserve_native=reaction_db==phase_database.THERMODDEM and all(
                'prepared_solution_raw' in recipe for recipe in recipes)
            bound=bind_recipes(reaction_db,recipes,component_h2o=True,preserve_native=preserve_native)
            wet_assemblage=plan.get('equilibrium_phases')
            if not configured and wet_assemblage != list(PRESERVED_STOCK_REACTIVE):
                raise ValueError('Save a revised plan selecting the screened finite reaction assemblage')
            # Keep one litre of representative water in every reactor.
            initial_recipe=configured['initial_fluid'] if configured else 'A'
            equilibration_temperature=plan['fluid_library'][initial_recipe]['temperature_C']
            equilibration_pressure=plan['fluid_library'][initial_recipe]['absolute_pressure_Pa']
            from . import finite_phase_model

            kinetics=(configured or {}).get('kinetic_phases',{})
            gas_screen=(configured or {}).get('gas_screen')
            integrator=finite_phase_model.kinetic_integrator(configured or {})
            scaling=finite_phase_model.equilibrium_scaling(configured or {},reaction_db)
            controls=finite_phase_model.kinetic_controls(configured or {})
            if controls!=plan.get('kinetic_controls',{}):
                raise ValueError('Frozen kinetic options disagree with the execution plan')
            if ((integrator=='cvode' or scaling is not None or controls)
                    and record['parameters'].get('finite_kernel_sha256')!=finite_kernel_fingerprints(bool(controls))):
                raise ValueError('This history requires its registered finite reaction kernel')
            native_names=phase_database.aliases(reaction_db,phases)
            if 'phase_aliases' in plan and plan['phase_aliases']!=native_names:
                raise ValueError('Registered native phase aliases changed')
            if material is not None or mpi_chemistry or kinetics or gas_screen or reaction_db!=DB:
                model=dict(phases=tuple(native_names[p] for p in phases),recipes=recipes,initial=initial_recipe,
                    equilibrium=[native_names[p] for p in wet_assemblage],
                    kinetics={native_names[p]:row for p,row in kinetics.items()},gas_screen=gas_screen,
                    database_id=reaction_db,integrator=integrator,scaling=scaling,controls=controls)
                if material is not None:
                    model['precipitate']=material.native_masks() if assembly_mask is None else assembly_mask
                    for phase in phase_database.dissolution_only(project_config['chemistry']):
                        model['precipitate'][:,phases.index(phase)]=False
                    if frozen_chemistry:
                        model.update(equilibrium=[],kinetics={})
                if mpi_chemistry:
                    from .mpi_reaction_transport import MPI_RANKS, MpiPartitionedReaction

                    logs=store.run_dir(project,run)/'logs'
                    execution=_read(reg,project_coupling['job'],'diagnostics/'+project_pipeline.EXECUTION)
                    frozen=execution['numerical_defaults']['chemistry_execution']
                    partitions=frozen['reaction_partitions']
                    if (frozen['backend']!='mpi' or frozen['mpi_ranks']!=MPI_RANKS or frozen['threads_per_partition']!=1
                            or ('worker_ranks' in frozen and frozen['worker_ranks']!=list(range(MPI_RANKS-partitions,MPI_RANKS)))):
                        raise ValueError('冻结的 MPI 化学配置与原生进程分配不相符')
                    engine=MpiPartitionedReaction(model,native_stock,bulk,water,logs/'phreeqcrm-mpi.log',partitions=partitions)
                    if fine is not None:
                        fine.hydraulic_slot=engine.hydraulic_slot
                else:
                    engine=finite_phase_model.assemble(**model,stock=native_stock,bulk=bulk,water=water,threads=threads)
            elif region is not None:
                engine=native_equilibrium(region,phases,recipes,initial_recipe,wet_assemblage,
                                          database_id=DB,threads=threads)
            else:
                active_phase=set(wet_assemblage)
                definitions=[{p:{'reaction_mode':'equilibrium' if p in active_phase else 'inert'}
                              for j,p in enumerate(phases) if stock[i,j]>0 or p in active_phase}
                             for i in range(water.size)]
                engine=ReactionModule(DB,recipes,[initial_recipe]*water.size,Scaling.create(bulk,water,bulk/water),
                    phases,stock,np.zeros_like(stock),definitions,stock_units=0,component_h2o=True,
                    native_solution_scalars=True,diagnostic_native_extra=('-LA("e-")','TC'),
                    native_threads=threads,component_basis_phases=phases)
                engine.check(engine.rm.RunString(True,False,False,
                    'KNOBS\n -iterations 500\n -diagonal_scale true\n -convergence_tolerance 1e-10\nEND\n'),
                    'whole-domain equilibrium numerics')
            comps=tuple(engine.components)
            reference_catalog=catalog(reaction_db)
            phase_catalog={p:reference_catalog[native_names[p]] for p in phases}
            species,aq_map,solid_map=ledger_matrix(comps,phases,phase_catalog)
            missing=set(species)-set(comps)-{'H2O'}
            if missing:
                raise ValueError(f'Unmapped solid elements: {sorted(missing)}')
            weights=master_species(database(reaction_db)[0]) | {'H':1.00794,'O':15.9994}
            masses=np.array([sum(weights[e]*n for e,n in phase_catalog[p]['elements'].items()) for p in phases])
            vectors={str(k):np.array([v['concentration_mol_L'].get(c,0.) for c in comps])
                     for k,v in bound['recipes'].items()}
            phreeqc_components=dict(zip(comps,range(len(comps)),strict=True))
            charge=None
            guarded=material is not None and 'charge_policy' in cfg['class_model']
            if guarded:
                if (cfg['class_model']['charge_policy'] != class_charge.charge_policy.VERSION or
                        record['parameters']['python_sha256'] != sha256_file(Path(__file__))):
                    raise ValueError('Unknown or conflicting class history charge policy and workflow identity')
                charge_workspace=Path(resources.enter_context(TemporaryDirectory(prefix='frreact-charge-stage-')))
                inverse=source['water_m3'].ravel()*1000.
                np.testing.assert_allclose(1./engine.scaling.factor,inverse,rtol=8*np.finfo(float).eps,atol=0.)
                charge_col=phreeqc_components['Charge']

            def start_charge(index,event,start,end):
                if not guarded:
                    return None
                parent=recovery=None
                if index:
                    prefix=f'fields/stage-{index-1:02d}/'
                    parent_hashes={name:registered_input(reg,snapshot_owner(index-1),prefix+name)[0]['sha256']
                                   for name in ('native/checkpoint.json','state.npz','ledger.json')}
                    parent=rows[-1]['cumulative_charge']['updates'][-1]['cumulative']
                    hydro=project_config['hydraulics']
                    transport=dict(project_config['feedback'])
                    if 'water_storage' in transport:
                        transport['water_storage']={k:v for k,v in transport['water_storage'].items()
                            if k not in ('relative_mass_tolerance','newton_iteration_limit')}
                    chemistry=project_config['chemistry']
                    active_model={k:chemistry[k] for k in ('equilibrium_phases','dissolve_only_phases','gas_screen') if k in chemistry}
                    if 'kinetic_phases' in chemistry:
                        active_model['kinetic_phases']={p:{k:v for k,v in spec.items() if k!='absolute_tolerance_mol'}
                                                      for p,spec in chemistry['kinetic_phases'].items()}
                    physics=dict(parent=parent_hashes, start_s=start, end_s=end,
                        forcing={k:v for k,v in event.items() if k!='name'},
                        inlet=bound['recipes'][event['feed'] or initial_recipe],
                        grid=record['input_hashes'][f'results/{input_id}/fields/initial_grid.npz'],
                        materials=project_config['classes'], class_model=cfg['class_model'],
                        database=plan['database_sha256'],transport=transport,
                        reaction=active_model,
                        hydraulic_boundary={k:hydro.get(k) for k in
                            ('axis','boundary','delta_p_Pa','absolute_pressure_Pa','viscosity_Pa_s','density_kg_m3')},
                        policy=class_charge.charge_policy.VERSION)
                    attempt=dict(run=run,workflow=record['parameters']['python_sha256'],source=record['parameters'].get('stage_identity'),
                                 settings=class_charge.identity(project_config),threads=threads)
                    recovery=class_charge.Recovery(store.project_dir(project),physics,attempt)
                    recovery.enter(resources)
                stage=class_charge.Stage(charge_workspace,inverse,parent,start,recovery)
                if index:
                    stage.doc['parent']=parent_hashes
                stage.doc['native_knobs']=None
                if not frozen_chemistry:
                    mode='balance' if stage.doc['mode']=='strict' else 'regular'
                    class_charge.knobs(engine,mode)
                    stage.doc['native_knobs']=class_charge.native_controls(stage.doc['mode'])
                return stage

            charge_wall=[0.]

            def observe_charge(t):
                if charge is not None:
                    observation=perf_counter()
                    charge.observe(engine,t,float(total_in[charge_col]),float(total_out[charge_col]))
                    charge_wall[0]+=perf_counter()-observation

            storage=relaxation=None
            if 'water_storage' in options:
                storage_args=(options['water_storage'],engine,water,bulk,equilibration_pressure)
                if region is not None:
                    from .regional_storage import RegionalStorage

                    storage=relaxation=RegionalStorage(*storage_args,region=region,source=source,
                                                      configuration=project_config)
                elif coupling_options.connected_storage(options):
                    from .connected_storage import ConnectedStorage

                    permeability=np.array([project_config['classes'][str(i)]['K_m2']
                                           for i in source['class_ids']])
                    spacing=[v*cfg['factor'] for v in cfg['native_coordinates']['spacing'][::-1]]
                    storage_type=ConnectedStorage
                    if post_reaction_storage:
                        from .liquid_source_closure import ReactionSourceStorage

                        storage_type=ReactionSourceStorage
                    storage=relaxation=storage_type(*storage_args,class_volumes=source['by_class_m3'],
                        class_permeability=permeability,spacing_zyx_m=spacing,
                        viscosity_Pa_s=project_config['hydraulics']['viscosity_Pa_s'])
                else:
                    from .water_capacity import NativeStorage

                    storage=NativeStorage(*storage_args)
            thermal=None
            if thermal_options is not None:
                from .spatial_heat import HeatState

                h2o=phreeqc_components['H2O']
                solvent_mw=float(np.asarray(engine.rm.GetGfw())[h2o])*1e-3
                pitch=np.asarray(cfg['native_coordinates']['spacing'][::-1])*cfg['factor']
                if region is not None:
                    from .regional_heat import RegionalHeat

                    thermal=RegionalHeat(thermal_options,region,phase_volume,project_config['hydraulics']['density_kg_m3'],
                                        engine.concentration(),h2o,solvent_mw)
                else:
                    thermal=HeatState(thermal_options,source['water_m3'].shape,pitch,bulk,water,
                                      engine.concentration(),h2o,solvent_mw)
                equilibration_temperature=thermal_options['initial_temperature_C']
            bulk_domain=float(bulk.sum()) if region is None else region.total_bulk_m3
            water_mw=(.01801528 if region is None and reaction_db==DB else
                      float(np.asarray(engine.rm.GetGfw())[phreeqc_components['H2O']])*1e-3)
            def mineral_totals(minerals):
                result=minerals.sum(axis=0)
                return result if region is None else result+region.dry_phase_mol
            def state_inventory(c,minerals):
                aq=(c.T @ (water*1000)) @ aq_map
                return aq, mineral_totals(minerals) @ solid_map
            reaction_knobs=(finite_phase_model.NUMERICS if reaction_db==DB else
                            finite_phase_model.DIAGONAL_SCALING if scaling=='diagonal' else '')
            def model_pore(minerals):
                return bulk-minerals@phase_volume if material is None else material.pore().sum(axis=1)

            chemistry_wall_s=0.
            tracks_class_reaction=material is not None and bool(material.bounded)
            precipitated=np.zeros_like(material.stock) if tracks_class_reaction else None
            dissolved_stock=np.zeros_like(material.stock) if tracks_class_reaction else None
            material_timing=[]
            storage_timing=[]
            snapshot_timing=[]
            transport_wall_s=0.
            setup_wall_s=perf_counter()-opened
            def react(dissolved,time_s,dt_s,pending_path=None,event=None):
                answer=_native_reaction(dissolved,time_s,dt_s,pending_path,event)
                if charge is not None and charge.doc['mode']=='strict':
                    liters=1000.*water
                    kg=dissolved[:,phreeqc_components['H2O']]*liters*water_mw
                    charge.local=np.column_stack((dissolved[:,charge_col]*liters,answer['c'][:,charge_col]*liters,kg))
                    class_charge.local_check(charge.local)
                return answer

            def _native_reaction(dissolved,time_s,dt_s,pending_path=None,event=None):
                nonlocal chemistry_wall_s
                from . import class_precipitation, failure_evidence
                from time import perf_counter

                if frozen_chemistry:
                    from .pending_feed_state import bind_native_solution
                    with TemporaryDirectory(prefix='frreact-transport-only-') as folder:
                        precision=bind_native_solution(engine,dissolved,water,Path(folder)/'transport.raw',method='targeted')
                    if mpi_chemistry:
                        engine.set_transport_clock(time_s)
                    else:
                        engine.check(engine.rm.SetTime(time_s),'transport-only time')
                        engine.time=time_s
                    return dict(c=dissolved,stock_mol=stock,native_solution_scalars=precision)

                capture=None
                if capture_native_failures:
                    current=store.read_manifest(project,run)
                    active=None if event is None else event['feed']
                    context=dict(project=project,plan=plan_id,grid=input_id,event=event,
                        inlet=None if active is None else bound['recipes'][active],
                        last_completed_stage=current.get('completed_stage_index'),
                        cumulative_component_in_mol=total_in.tolist(),cumulative_component_out_mol=total_out.tolist())
                    active_knobs=reaction_knobs
                    if charge is not None and charge.doc['native_knobs']:
                        lines=[f' -{k} {str(v).lower()}' for k,v in charge.doc['native_knobs'].items()]
                        active_knobs='KNOBS\n'+'\n'.join(lines)+'\nEND\n'
                        context['charge_mode']=charge.doc['mode']
                    capture=failure_evidence.capture_request(store,project,run,reaction_db,active_knobs,engine.n,context)
                extra={'capture':capture} if capture is not None else {}
                limits=material.precipitation_limits(water) if material is not None else None

                def solve_native():
                    if pending_path is None:
                        return engine.run(dissolved,time_s,dt_s,**extra)
                    if mpi_chemistry:
                        return engine.advance_partitioned(dissolved,storage.volume,time_s,dt_s,
                                                          pending_path,native_update,**extra)
                    from .pending_feed_state import advance_materialized

                    return advance_materialized(engine,dissolved,storage.volume,time_s,dt_s,
                                                pending_path,method=native_update,**extra)

                started=perf_counter()
                try:
                    if mpi_chemistry and limits is not None:
                        extra['limits']=limits
                    if limits is None or mpi_chemistry:
                        answer=solve_native()
                    else:
                        answer=class_precipitation.equilibrate(engine,limits,solve_native)
                except Exception as error:
                    if capture:
                        try:
                            failure_evidence.register(store,project,run,capture,error)
                        except Exception as registration_error:
                            error.add_note(f'Could not register native failure artifacts: {registration_error}')
                    raise
                chemistry_wall_s+=perf_counter()-started
                if material is not None:
                    metrics=dict(end_s=time_s,interval_s=dt_s)
                    previous=material.stock
                    material.apply(answer['stock_mol'],timing=metrics)
                    if tracks_class_reaction:
                        change=material.stock-previous
                        precipitated[:] += np.maximum(change,0.)
                        dissolved_stock[:] += np.maximum(-change,0.)
                    material_timing.append(metrics)
                    answer['stock_mol']=material.stock.sum(axis=1)
                if gas_screen:
                    ratios=finite_phase_model.gas_ratios(answer,gas_screen)
                    answer['ideal_gas_pressure_ratio']=ratios
                    failed=np.flatnonzero(ratios>1.+gas_screen['pressure_rtol'])
                    if failed.size:
                        extra=answer['native_extra']
                        pressure=extra[failed,2]*101325.
                        store.save_diagnostic(project,run,'gas_screen_stop.json',dict(
                            time_s=time_s,step_s=dt_s,last_completed_stage=store.read_manifest(project,run).get('completed_stage_index'),
                            species=gas_screen['species'],reactor_indices=failed.tolist(),
                            temperature_C=extra[failed,1].tolist(),pressure_Pa=pressure.tolist(),
                            pressure_ratio=ratios[failed].tolist(),log10_fugacity_atm=extra[failed,3:].tolist()))
                        raise ValueError(f'Gas saturation exceeds the single-liquid model at {time_s:g} s '
                                         f'in {failed.size} reactor(s); see gas_screen_stop.json')
                if ((kinetics or gas_screen) and storage is not None
                        and not (post_reaction_storage and (dt_s>0. or initial_liquid_relaxation))):
                    pore=model_pore(answer['stock_mol'])
                    water_before=storage.solute_water(dissolved)
                    water_after=answer['native_solution_scalars'][:,2]/engine.scaling.factor
                    with np.errstate(divide='ignore',invalid='ignore'):
                        expected_pressure=storage.pressure+storage.settings['bulk_modulus_Pa']*np.log(
                            (water_after/pore)/(water_before/storage.volume))
                    failed=np.flatnonzero(~np.isfinite(expected_pressure)
                        | (expected_pressure<storage.settings['minimum_pressure_Pa']))
                    if failed.size:
                        phase_change=(answer['stock_mol'][failed]-stock[failed])*phase_volume
                        store.save_diagnostic(project,run,'liquid_storage_stop.json',dict(
                            time_s=time_s,step_s=dt_s,last_completed_stage=store.read_manifest(project,run).get('completed_stage_index'),
                            minimum_pressure_Pa=storage.settings['minimum_pressure_Pa'],
                            bulk_modulus_Pa=storage.settings['bulk_modulus_Pa'], phases=list(phases),
                            reactor_indices=failed.tolist(),
                            component=region.component[failed].tolist() if region is not None else None,
                            before_pressure_Pa=storage.pressure[failed].tolist(),
                            computed_pressure_Pa=[float(expected_pressure[i]) if np.isfinite(expected_pressure[i]) else None for i in failed],
                            before_pore_m3=storage.volume[failed].tolist(),after_pore_m3=pore[failed].tolist(),
                            before_water_kg=water_before[failed].tolist(),after_water_kg=water_after[failed].tolist(),
                            gas_pressure_ratio=answer['ideal_gas_pressure_ratio'][failed].tolist() if gas_screen else None,
                            solid_phase_change_m3=phase_change.tolist()))
                        raise ValueError(f'Reaction leaves the liquid pressure domain at {time_s:g} s '
                                         f'in {failed.size} reactor(s); see liquid_storage_stop.json')
                return answer

            def save_step(index,event,clock,answer, cadence_ledger=None):
                phase_total=mineral_totals(stock)
                aq,solid=state_inventory(c,stock)
                balance=aq+solid-initial-(total_in-total_out) @ aq_map
                pore=model_pore(stock)
                inactive_capacity=float(region.unresolved_pore_capacity.sum()) if region is not None else 0.
                volume_error=pore-water
                row=dict(stage_index=index,stage=event['name'],feed=event['feed'],time_s=clock,
                         temperature_C=event['temperature_C'],absolute_pressure_Pa=event.get('absolute_pressure_Pa',FIXED_PRESSURE),
                         duration_s=event['duration_s'],delta_pressure_Pa=event['driving_Pa'],
                         Q_in_m3_s=transport_qin if event['feed'] else 0., Q_out_m3_s=transport_qout if event['feed'] else 0.,
                         effective_K_m2=((active_flow['effective_K_m2'] if active_flow else None) if coarse else
                             transport_qin*FIXED_MU*(cfg['shape_zyx'][2]-1)*(cfg['factor']*cfg['native_coordinates']['spacing'][0])/
                             (FIXED_DP*(cfg['shape_zyx'][0]*cfg['factor']*cfg['native_coordinates']['spacing'][2])*
                              (cfg['shape_zyx'][1]*cfg['factor']*cfg['native_coordinates']['spacing'][1]))
                              if feedback and event['feed'] else
                              (active_flow['effective_K_m2'] if fine and active_flow else
                               cfg['hydraulic']['K_eff_m2']*(configured['rq_factor'] if feedback_mode=='project_RQ' else 1.))
                              if event['feed'] else None),
                         hydraulics=active_flow if event['feed'] else None,
                         cumulative_water_in_m3=total_vin,cumulative_water_out_m3=total_vout,
                         cumulative_PV=total_vin/initial_water_volume,water_capacity_model_m3=float(pore.sum())+inactive_capacity,
                         fixed_transport_water_m3=float(water.sum()) if storage is None else None,
                         model_mean_porosity=(float(pore.sum())+inactive_capacity)/bulk_domain,
                         pore_vs_water_capacity_error_m3=float(volume_error.sum()),
                         minimum_porosity=float(np.min(pore/bulk)),maximum_porosity=float(np.max(pore/bulk)),
                         native_temperature_range_C=[float(np.min(answer['native_extra'][:,1])),float(np.max(answer['native_extra'][:,1]))] if answer and 'native_extra' in answer else None,
                         pH_median=float(np.median(answer['pH'])) if answer and 'pH' in answer else None,
                         pe_median=float(np.median(answer['native_extra'][:,0])) if answer and 'native_extra' in answer else None,
                         aqueous_water_kg=float(np.dot(answer['native_solution_scalars'][:,2],1/engine.scaling.factor))
                            if answer else float((c[:,phreeqc_components['H2O']]*water*1000).sum()*.01801528),
                         boundary_water_in_kg=float(total_in[phreeqc_components['H2O']]*water_mw),
                         boundary_water_out_kg=float(total_out[phreeqc_components['H2O']]*water_mw),
                         dry_rock_g=float(phase_total @ masses),elements=[],phases=[])
                row['reaction_updates']=cadence_ledger
                for j,e in enumerate(species):
                    if e=='Charge':
                        continue
                    m=weights[e]
                    row['elements'].append(dict(element=e,aqueous_mol=float(aq[j]),solid_mol=float(solid[j]),
                        total_mol=float(aq[j]+solid[j]), cumulative_in_mol=float((total_in@aq_map)[j]),
                        cumulative_out_mol=float((total_out@aq_map)[j]), residual_mol=float(balance[j]),
                        solid_mg_per_kg_dry=float(solid[j]*m*1e6/row['dry_rock_g']) if row['dry_rock_g'] else None))
                solid_capacity=bulk_domain-float(pore.sum())-inactive_capacity
                for j,p in enumerate(phases):
                    row['phases'].append(dict(phase=p,mol=float(phase_total[j]),mass_g=float(phase_total[j]*masses[j]),
                        dry_mass_fraction=float(phase_total[j]*masses[j]/row['dry_rock_g']) if row['dry_rock_g'] else None,
                        solid_volume_fraction=float(phase_total[j]*phase_volume[j]/solid_capacity)
                            if solid_capacity>0. else None))
                if 'cycle_first' in event:
                    row.update(cycle_first=event['cycle_first'],cycle_last=event['cycle_last'])
                if variable:
                    row['hydraulic_intervals']=list(hydraulic_intervals)
                    row['feedback_checkpoint']=fine.snapshot() if fine else None
                accumulated=dict(inlet=total_in,outlet=total_out,initial_inventory=initial,
                    **({k:answer[k] for k in ('pH','native_extra','native_solution_scalars') if k in answer} if answer else {}),
                    **(phase_flow if event['feed'] else {}))
                if material is not None:
                    accumulated.update(material.snapshot())
                    if tracks_class_reaction:
                        accumulated.update(class_precipitated_mol=precipitated,
                                           class_dissolved_mol=dissolved_stock)
                    row['class_model']=cfg['class_model']['schema']
                    row['chemistry_mode']=cfg['class_model']['chemistry']
                    row['chemistry_wall_s_since_open']=chemistry_wall_s
                    row['fixed_geometry_difference_m3']=float(accumulated['class_fixed_geometry_difference_m3'].sum())
                    if event['feed'] and active_flow:
                        row['effective_K_m2']=active_flow['effective_K_m2']
                if answer and 'committed_native_solution_scalars' in answer:
                    accumulated['native_solution_scalars']=answer['committed_native_solution_scalars']
                if answer and 'ideal_gas_pressure_ratio' in answer:
                    ratio=answer['ideal_gas_pressure_ratio']
                    accumulated['ideal_gas_pressure_ratio']=ratio
                    row['maximum_ideal_gas_pressure_ratio']=float(ratio.max())
                if storage is not None:
                    water_state=storage.snapshot(c)
                    water_mass=float(water_state['water_kg'].sum())
                    water_in=float(total_in[storage.h2o])*storage.mw
                    water_out=float(total_out[storage.h2o])*storage.mw
                    reacted=float(storage.reaction_water.sum())
                    residual=water_mass-initial_water_mass-water_in+water_out-reacted
                    if abs(residual)>2e-10*initial_water_mass:
                        raise ValueError('Coupled water balance exceeded the registered tolerance')
                    elem_ok=[(charge is not None or abs(balance[j])<=1e-12) if e=='Charge' else
                        abs(balance[j])<=2e-8*max(abs(aq[j]+solid[j]),abs(initial[j]),1e-12)
                        for j,e in enumerate(species)]
                    if not all(elem_ok):
                        raise ValueError('Coupled elemental balance exceeded the registered tolerance')
                    row.update(transport_water_m3=float(water.sum()),aqueous_water_kg=water_mass,
                        boundary_water_in_kg=water_in,boundary_water_out_kg=water_out,water_ledger=dict(
                          initial_water_kg=initial_water_mass,cumulative_reaction_kg=reacted,
                          residual_kg=residual,reservoir_storage_exchange_kg=0.,
                          phase_pressure_min_Pa=float(storage.pressure.min()),
                          phase_pressure_max_Pa=float(storage.pressure.max())))
                    if relaxation is not None:
                        reservoir_in=float(relaxation.reservoir_in[storage.h2o])*storage.mw
                        reservoir_out=float(relaxation.reservoir_out[storage.h2o])*storage.mw
                        row['water_ledger'].update(reservoir_storage_exchange_kg=reservoir_in-reservoir_out,
                            reservoir_water_in_kg=reservoir_in,reservoir_water_out_kg=reservoir_out,
                            boundary_includes_reservoir=True,
                            storage_internal_transfer_kg=relaxation.internal_transfer,
                            storage_relaxation_steps=relaxation.relaxation_steps)
                    accumulated.update(water_state,initial_water_mass_kg=initial_water_mass)
                if event.get('initial_liquid_relaxation_s'):
                    row['initial_liquid_relaxation_s']=event['initial_liquid_relaxation_s']
                    row['initial_liquid_reservoir']=initial_recipe
                if thermal is not None:
                    row['thermal_ledger']=thermal.ledger(c,water)
                    accumulated.update(thermal.snapshot(c,water))
                    if answer is not None and 'native_extra' in answer:
                        if not np.allclose(answer['native_extra'][:,1],reaction_temperature_C,rtol=0.,atol=1e-10):
                            raise ValueError('Native reaction did not use the coupled spatial temperature')
                        accumulated['thermal_reaction_input_C']=reaction_temperature_C
                if region is not None:
                    if np.any(~np.isfinite(pore)|(pore<=0)|(pore>bulk*(1.+1e-12))):
                        raise ValueError('Reactive mineral inventory exhausted a regional liquid capacity')
                    owned=region.element_inventory(c,water,stock,aq_map,solid_map)
                    component_residual=owned-region_initial-(region_inlet-region_outlet)@aq_map
                    scale=np.maximum(np.abs(region_initial)+np.abs(region_inlet@aq_map),1e-12)
                    relative=float(np.max(np.abs(component_residual)/scale))
                    if relative>2e-7:
                        raise ValueError('Element budget for a native water component did not close')
                    kg=c[:,phreeqc_components['H2O']]*1000*water*water_mw
                    row['aqueous_water_kg']=float(kg.sum())
                    row['regional_ledger']=dict(reactors=region.n,components=region.component_count,
                        max_relative_element_residual=relative,dry_inventory_mol=float(region.dry_phase_mol.sum()),
                        regional_reactive_pore_capacity_m3=float(pore.sum()),unresolved_pore_capacity_m3=inactive_capacity)
                    accumulated.update(regional_cell=region.regional_cell,water_region_component=region.component,
                        component_initial_elements_mol=region_initial,component_inlet=region_inlet,component_outlet=region_outlet,
                        component_element_residual_mol=component_residual,regional_water_kg=kg)
                    if storage is not None:
                        component_water=relaxation.component_water(kg)
                        reacted_water=relaxation.component_water(storage.reaction_water)
                        net=(region_inlet[:,storage.h2o]-region_outlet[:,storage.h2o])*storage.mw
                        mass_error=component_water-region_initial_water-reacted_water-net
                        mass_scale=region_initial_water+region_inlet[:,storage.h2o]*storage.mw
                        water_relative=float(np.max(np.abs(mass_error)/mass_scale))
                        if water_relative>2e-9:
                            raise ValueError('Water budget for a native water component did not close')
                        row['regional_ledger']['max_relative_water_residual']=water_relative
                        accumulated.update(component_initial_water_kg=region_initial_water,
                            component_reaction_water_kg=reacted_water,component_water_kg=component_water,
                            component_water_residual_kg=mass_error)
                saving=perf_counter()
                _save_snapshot(store,project,run,index,source,engine,c,stock,row,accumulated,charge)
                if material is not None:
                    snapshot_timing.append(dict(stage_index=index,wall_s=perf_counter()-saving))
                return row
            index=class_charge.resume_publication(reg,run) if guarded else record.get('completed_stage_index')
            rows=[]
            if index is None:
                c=engine.concentration()
                initial=sum(state_inventory(c,stock))
                initial_water_mass=float(storage.solute_water(c).sum()) if storage else None
                total_in=np.zeros(len(comps))
                total_out=np.zeros(len(comps))
                if region is not None:
                    region_initial=region.element_inventory(c,water,stock,aq_map,solid_map)
                    region_inlet=np.zeros((region.component_count,len(comps)))
                    region_outlet=np.zeros_like(region_inlet)
                    if storage:
                        region_initial_water=relaxation.component_water(storage.solute_water(c))
                total_vin=total_vout=0.
                before=dict(name='Before equilibration',feed=None,temperature_C=equilibration_temperature,absolute_pressure_Pa=equilibration_pressure,duration_s=0.,driving_Pa=0.)
                charge=start_charge(0,before,0.,0.)
                observe_charge(0.)
                rows.append(save_step(0,before,0.,None))
                index=0
                store.save_diagnostic(project,run,'bound_fluid_endmembers.json',bound)
            else:
                owner=snapshot_owner(index)
                state,current=_reopen_snapshot(reg,owner,index,engine,storage)
                c,stock=state['concentration_mol_L'],state['stock_mol']
                if material is not None:
                    material.restore(state,stock)
                    if tracks_class_reaction and owner==run:
                        for key,values in (('class_precipitated_mol',precipitated),
                                           ('class_dissolved_mol',dissolved_stock)):
                            saved=state[key]
                            if saved.shape!=values.shape or np.any(~np.isfinite(saved)|(saved<0.)):
                                raise ValueError('检查点的逐类沉淀与溶解账本无效')
                            values[:]=saved
                if storage:
                    water=storage.volume
                    initial_water_mass=float(state['initial_water_mass_kg'])
                if thermal is not None:
                    thermal.restore(state,c,water)
                if fine:
                    fine.restore(current['feedback_checkpoint'])
                    if region is not None:
                        fine.apply_storage_conductivity(relaxation)
                total_in,total_out,initial=(state[k] for k in ('inlet','outlet','initial_inventory'))
                if region is not None:
                    if not np.array_equal(region.component,state['water_region_component']):
                        raise ValueError('Checkpoint changed native water component ordering')
                    region_initial,region_inlet,region_outlet=(state[k] for k in
                        ('component_initial_elements_mol','component_inlet','component_outlet'))
                    if storage:
                        region_initial_water=state['component_initial_water_kg']
                total_vin,total_vout=(current[k] for k in ('cumulative_water_in_m3','cumulative_water_out_m3'))
                rows=[_read(reg,snapshot_owner(i),f'fields/stage-{i:02d}/ledger.json') for i in range(index+1)]
                if guarded:
                    # The frozen ledger chain is small. Reread detailed sources at A0
                    # and the resume point; the full history audit checks every stage.
                    for j in sorted({0,index}):
                        owner=snapshot_owner(j)
                        prefix=f'fields/stage-{j:02d}/'
                        _,inputs=registered_input(reg,owner,prefix+'charge_inputs.npz')
                        registered_input(reg,owner,prefix+'state.npz')
                        for name in reaction_partitions.members(inputs.parent/'native'):
                            registered_input(reg,owner,prefix+'native/'+name)
                        parent=rows[j-1]['cumulative_charge']['updates'][-1]['cumulative'] if j else None
                        class_charge.verify_checkpoint(inputs.parent,inverse,parent)
            if index == 0:
                after=dict(name='After equilibration',feed=None,temperature_C=equilibration_temperature,absolute_pressure_Pa=equilibration_pressure,duration_s=0.,driving_Pa=0.)
                if initial_liquid_relaxation:
                    after['initial_liquid_relaxation_s']=initial_liquid_relaxation
                charge=start_charge(1,after,0.,0.)
                if thermal is not None:
                    reaction_temperature_C=thermal.temperatures_for_chemistry(c,water)
                    engine.check(engine.rm.SetTemperature(reaction_temperature_C),'initial spatial temperature')
                answer=react(c,0.,0.)
                stock=answer['stock_mol']
                if initial_liquid_relaxation:
                    with TemporaryDirectory(prefix='frlbm-initial-liquid-') as workspace:
                        c,inc,out,precision=storage.react_and_redistribute(
                            c,answer,model_pore(stock),initial_liquid_relaxation,vectors[initial_recipe],
                            pending_path=Path(workspace)/'initial.raw',native_update=native_update)
                    if material is not None:
                        storage_timing.append(dict(end_s=0.,**storage.last_reaction_storage_timing))
                    answer['committed_native_solution_scalars']=precision
                    total_in+=inc
                    total_out+=out
                else:
                    c=storage.react(c,answer,model_pore(stock)) if storage else answer['c']
                if storage:
                    water=storage.volume
                observe_charge(0.)
                rows.append(save_step(1,after,0.,answer))
                index=1
            transports={}
            stage_count=cycle.count if cycle else len(events)
            duration_total=cycle.end_s if cycle else float(sum(e['duration_s'] for e in events))
            for k,event,start,end in event_intervals(events,cycle,duration_total,
                                                     first=index-1,checkpoint_s=rows[-1]['time_s']):
                i=k+2
                duration=event['duration_s']
                active=event['feed']
                if (store.run_dir(project,run)/'stop.request').exists():
                    store.update_run(project,run,status='INTERRUPTED')
                    return
                charge=start_charge(i,event,start,end)
                hydraulic_intervals.clear()
                if active is not None and not variable:
                    if feedback:
                        graph,transport_qin,transport_qout,active_flow,phase_flow=feedback.update(stock)
                        transports.clear()
                    if active not in transports:
                        inlet_schedule=inlet_boundary_schedule(graph,active,duration_total)
                        transports[active]=ExponentialTransport(graph,vectors,inlet_schedule,duration_total,
                                                                 bounded_long_window=periodic)
                elif not variable and fixed_exchange and fixed_exchange.diffusion and None not in transports:
                    sealed_graph=directed_faces.no_advection(source['water_m3'])
                    fixed_exchange.apply(sealed_graph,source['water_m3'],active=False)
                    transports[None]=ExponentialTransport(sealed_graph,vectors,{},duration_total)
                if thermal is None:
                    temperature=stage_temperatures[k] if heat_id else np.full(water.size,event['temperature_C'])
                    engine.check(engine.rm.SetTemperature(temperature),'stage temperature')
                    transport_recipes=vectors
                else:
                    transport_recipes={name:thermal.transport_recipe(recipe,event['temperature_C'])
                                       for name,recipe in vectors.items()}
                if storage:
                    storage.set_stage_pressure(event['absolute_pressure_Pa'])
                else:
                    engine.check(engine.rm.SetPressure(np.full(water.size,event['absolute_pressure_Pa']/ATM_PA)),'stage pressure')
                n_updates=0
                volume_in=volume_out=0.
                first_update=None
                implicit_evidence=[]
                for sub_start,sub_end in clock.windows(start,end,period_s=interval,event_updates=updates):
                    transport_started=perf_counter()
                    n_updates+=1
                    if first_update is None:
                        first_update=sub_end
                    if region is not None:
                        period=thermal.settings['maximum_split_step_s'] if thermal else None
                        for left,right in transport_windows(sub_start,sub_end,fine.period if fine and active is not None else None,period):
                            if (store.run_dir(project,run)/'stop.request').exists():
                                store.update_run(project,run,status='INTERRUPTED')
                                return
                            transported_region=region
                            if active is not None:
                                if fine:
                                    previous_child=fine.child
                                    fine.update_due(left,engine.time,stock)
                                    if fine.child!=previous_child:
                                        fine.apply_storage_conductivity(relaxation)
                                    transported_region=fine.use()
                                    active_flow=fine.info
                                else:
                                    source_kind='regional_archived_openlb' if openlb else 'regional_archived_darcy'
                                    active_flow=dict(source_kind=source_kind,flow_run=cfg['hydraulic']['flow_run'])
                                item=active_flow | dict(start_s=left,end_s=right,inflow_m3_s=transported_region.qin,
                                                        outflow_m3_s=transported_region.qout)
                                if hydraulic_intervals and hydraulic_intervals[-1]['flow_run']==item['flow_run']:
                                    hydraulic_intervals[-1]['end_s']=right
                                else:
                                    hydraulic_intervals.append(item)
                            bath=event['temperature_C']
                            if relaxation is not None:
                                c,storage_in,storage_out=relaxation.redistribute_regions(
                                    c,right-left,vectors.get(active),thermal=thermal,temperature_C=bath)
                            if thermal is not None and active is not None:
                                thermal.advect(transported_region,c,water,vectors[active],bath,left,right,duration_total)
                            previous=c
                            c,inc,out = transported_region.advance(c,water,active,vectors,left,right,duration_total)
                            if relaxation is not None:
                                relaxation.after_transport(previous,c)
                                inc+=storage_in
                                out+=storage_out
                            if thermal is not None:
                                thermal.conduct(c,water,right-left,bath)
                            region_inlet+=inc
                            region_outlet+=out
                            total_in+=inc.sum(axis=0)
                            total_out+=out.sum(axis=0)
                            if active is not None:
                                volume_in+=transported_region.qin*(right-left)
                                volume_out+=transported_region.qout*(right-left)
                    elif variable:
                        sub_transports=transport_windows(sub_start,sub_end,
                            fine.period if fine and active is not None else None,
                            thermal.settings['maximum_split_step_s'] if thermal else None)
                        for left,right in sub_transports:
                            if (store.run_dir(project,run)/'stop.request').exists():
                                store.update_run(project,run,status='INTERRUPTED')
                                return
                            if relaxation is not None and not post_reaction_storage:
                                c,storage_in,storage_out=relaxation.redistribute(c,right-left,vectors.get(active),
                                    thermal=thermal,temperature_C=event['temperature_C'])
                                total_in+=storage_in
                                total_out+=storage_out
                            diffusion=options.get('diffusion_m2_s',0.)
                            dispersivity=options.get('dispersivity_m',0.)
                            water_grid=water.reshape(source['water_m3'].shape)
                            if active is not None:
                                if material is not None:
                                    transport,transport_qin,transport_qout,active_flow,phase_flow,material_faces=material_flow.update(
                                        water,cfg['class_model']['hydraulics']=='fixed_faces')
                                elif fine:
                                    fine.update_due(left,engine.time,stock)
                                    transport,transport_qin,transport_qout,_=fine.use(water)
                                    active_flow=fine.info
                                    phase_flow=dict(zip(directed_faces.FACE_FIELDS,fine.fields[0],strict=True))
                                else:
                                    graph.water_m3=water
                                    transport=graph
                                    transport_qin,transport_qout=q_in,q_out
                                    active_flow=dict(source_kind='baseline',flow_run=cfg['hydraulic']['flow_run'],
                                                     face_array_sha256=cfg['hydraulic'].get('sha256'))
                                item=dict(start_s=left,end_s=right,flow_run=active_flow['flow_run'],
                                          source_kind=active_flow['source_kind'],inflow_m3_s=transport_qin,
                                          outflow_m3_s=transport_qout,face_array_sha256=active_flow.get('face_array_sha256'))
                                if material is not None:
                                    item['hydraulic_wall_s']=active_flow['hydraulic_wall_s']
                                    hydraulic_intervals.append(item)
                                elif hydraulic_intervals and hydraulic_intervals[-1]['flow_run']==item['flow_run']:
                                    hydraulic_intervals[-1]['end_s']=right
                                else:
                                    hydraulic_intervals.append(item)
                                volume_in+=transport_qin*(right-left)
                                volume_out+=transport_qout*(right-left)
                            elif diffusion:
                                transport=directed_faces.no_advection(water_grid)
                            else:
                                if thermal is not None:
                                    thermal.conduct(c,water,right-left,event['temperature_C'])
                                continue
                            if fixed_exchange:
                                fixed_exchange.apply(transport,water_grid,active=active is not None)
                            elif diffusion or (active is not None and dispersivity):
                                spacing=[v*cfg['factor'] for v in cfg['native_coordinates']['spacing'][::-1]]
                                directed_faces.add_symmetric_exchange(transport,water_grid,source['bulk_m3'],
                                    spacing,diffusion,dispersivity,
                                    (material_faces if material is not None else fine.fields) if active is not None else None)
                            inlet_schedule=inlet_boundary_schedule(transport,active,duration_total)
                            solver=(ImplicitTransport(transport,transport_recipes,inlet_schedule,duration_total,
                                        substeps=implicit_steps) if implicit_steps else
                                    ExponentialTransport(transport,transport_recipes,inlet_schedule,duration_total,
                                        bounded_long_window=bool(periodic and fixed_exchange and active is not None)))
                            if thermal is not None:
                                dissolved,inc,out,_=thermal.transport(solver,c,water,left,right)
                            else:
                                dissolved,inc,out,_=solver.advance(c,left,right)
                            if implicit_steps:
                                implicit_evidence.append(solver.report())
                            if relaxation is not None:
                                relaxation.after_transport(c,dissolved)
                            c=dissolved
                            if thermal is not None:
                                thermal.conduct(c,water,right-left,event['temperature_C'])
                            total_in+=inc
                            total_out+=out
                    elif active in transports:
                        c,inc,out,_=transports[active].advance(c,sub_start,sub_end)
                        total_in+=inc
                        total_out+=out
                        if active is not None:
                            total_vin+=transport_qin*(sub_end-sub_start)
                            total_vout+=transport_qout*(sub_end-sub_start)
                    transport_wall_s+=perf_counter()-transport_started
                    if thermal is not None:
                        reaction_temperature_C=thermal.temperatures_for_chemistry(c,water)
                        engine.check(engine.rm.SetTemperature(reaction_temperature_C),'transported spatial temperature')
                    dt=sub_end-sub_start
                    if post_reaction_storage:
                        with TemporaryDirectory(prefix='frlbm-reaction-source-') as workspace:
                            pending=Path(workspace)
                            answer=react(c,sub_end,dt,pending/'transported.raw',event)
                            stock=answer['stock_mol']
                            try:
                                c,inc,out,precision=storage.react_and_redistribute(
                                    c,answer,model_pore(stock),dt,vectors.get(active),
                                    pending_path=pending/'committed.raw',thermal=thermal,
                                    temperature_C=event['temperature_C'],native_update=native_update)
                            except ValueError as error:
                                store.save_diagnostic(project,run,'reaction_source_stop.json',dict(
                                    time_s=sub_end,step_s=dt,event=event['name'],error=str(error),
                                    last_completed_stage=store.read_manifest(project,run).get('completed_stage_index')))
                                raise
                            answer['committed_native_solution_scalars']=precision
                            if material is not None:
                                storage_timing.append(dict(end_s=sub_end,**storage.last_reaction_storage_timing))
                            total_in+=inc
                            total_out+=out
                    else:
                        answer=react(c,sub_end,dt,event=event)
                        stock=answer['stock_mol']
                        c=storage.react(c,answer,model_pore(stock)) if storage else answer['c']
                    if storage:
                        water=storage.volume
                    observe_charge(sub_end)
                if variable:
                    total_vin+=volume_in
                    total_vout+=volume_out
                    transport_qin,transport_qout=volume_in/duration,volume_out/duration
                rows.append(save_step(i,event,end,answer,
                    dict(count=n_updates,first_s=first_update,last_s=sub_end,physical_interval_s=interval,
                         **({'implicit_transport':implicit_evidence} if implicit_steps else {}))))
            phase_rows=[]
            element_rows=[]
            state_rows=[]
            for row in rows:
                label={k:row[k] for k in ('stage_index','stage','time_s','temperature_C')}
                element_rows.extend(label|r for r in row['elements'])
                phase_rows.extend(label|r for r in row['phases'])
                reaction_updates=row.get('reaction_updates') or {}
                state_rows.append({k:v for k,v in row.items() if k not in ('elements','phases','reaction_updates')}
                                  |{f'reaction_updates_{k}':reaction_updates.get(k)
                                    for k in ('count','first_s','last_s','physical_interval_s')}
                                  |({'maximum_ideal_gas_pressure_ratio':row.get('maximum_ideal_gas_pressure_ratio')}
                                    if gas_screen else {}))
            store.save_table(project,run,'elements.csv',element_rows)
            store.save_table(project,run,'phases.csv',phase_rows)
            store.save_table(project,run,'stages.csv',state_rows)
            worst=max(abs(e['residual_mol'])/max(abs(e['total_mol']),e['cumulative_in_mol'],1e-12)
                      for r in rows for e in r['elements'])
            report=dict(run=run,plan=plan_id,source_grid=input_id,completed_time_s=rows[-1]['time_s'],
                        expected_time_s=duration_total, stages=rows, element_max_relative_residual=worst,
                        database_sha256=plan['database_sha256'],native_workers=len(engine.ranges) if mpi_chemistry else threads,
                        thermal_run=heat_id,hydraulic_mode=feedback_mode,
                        thermal_scope=('One-way temperature from stage-end finite-volume heat fields; fixed hydraulic density and viscosity.'
                           if heat_id else 'Prescribed spatially uniform temperatures passed to native PhreeqcRM; fixed hydraulic density and viscosity.'),
                        scientific_status='DIAGNOSTIC_ONLY', equilibrium_phases=wet_assemblage,
                        reaction_clock=(f'Global {interval:g} s update interval clipped at physical boundary changes, '
                                        'with one separate initial equilibration.' if interval is not None else
                                        f'{updates} finite-assemblage equilibrium update(s) per merged stage, '
                                        'with one separate initial equilibration; identical adjacent stages are merged '
                                        'so the stage row layout does not set the reaction cadence.'),
                        reaction_cadence=dict(updates_per_event=updates if interval is None else None,
                                              physical_interval_s=interval,
                                              stages_declared=len(plan['events']),
                                              stages_executed=stage_count,
                                              merged=not heat_id),
                        numerical_basis='One L representative water; 500 iterations, diagonal scaling, 1e-10 convergence tolerance. Active finite assemblage; other stock is carried inert.',
                        closed_interval=('Zero boundary advection; declared internal diffusion and local liquid storage.'
                            if options.get('diffusion_m2_s') else 'Zero boundary advection. Equilibrium responds to prescribed stage temperature.'),
                        reportable_history=False,
                        restrictions=cfg['limitations']+['No heat feedback from chemistry or temperature-dependent hydraulic properties; chemical event cadence sensitivity unevaluated.'])
            if mpi_chemistry:
                report['parallel_chemistry']=engine.runtime_report()
            else:
                report['parallel_chemistry']=dict(backend='PhreeqcRM OpenMP',requested=threads,
                    native_thread_count=engine.native_threads)
            if fork:
                report['precipitation_fork']=fork
            if material is not None:
                report.update(class_model=cfg['class_model'],mineral_order=list(phases),
                    geometry_relation='One common water reactor per connected CT block; finite stocks and capacity by class',
                    chemistry_wall_s_since_open=chemistry_wall_s,
                    class_performance=dict(setup_wall_s=setup_wall_s,chemistry_wall_s=chemistry_wall_s,
                        transport_with_hydraulics_wall_s=transport_wall_s,material_allocation=material_timing,
                        post_reaction_storage=storage_timing,charge_observation_wall_s=charge_wall[0],
                        snapshots=snapshot_timing,wall_to_report_s=perf_counter()-opened))
            report.update(mineral_basis.metadata(basis), **mineral_basis.copied_declarations(cfg))
            if face_method==directed_faces.DIRECTED:
                report[directed_faces.OPTION]=face_method
            if coarse:
                report['coarse_feedback']=coarse
                report['restrictions'].append('Common-grid feedback re-solves at each supplied event boundary; transport water volume is fixed.')
            if periodic:
                report['cycle_schedule']=cycle.info() | {'timeline_version':CYCLE_TIMELINE_VERSION}
                report['frozen_long_transport']={
                    name:transport.long_window_evidence for name,transport in transports.items()
                    if name is not None
                    if transport.long_window_evidence['windows']
                }
            if region is not None:
                report['regional_scope']=dict(reactors=region.n,components=region.component_count,
                    open_transfer=('Registered native wet-face advection, dispersion, diffusion and bath pressure exchange'
                                    if storage else 'Registered native wet-face advection plus diffusion and dispersion'),
                    sealed_transfer=('Pressure relaxation and diffusion on registered wet contacts'
                                      if storage else 'Diffusion only on registered wet contacts'),
                    wall_geometry=region.wall_geometry,wall_fraction=region.wall_fraction,
                    unresolved_pore_capacity_m3=float(region.unresolved_pore_capacity.sum()),
                    mineral_stock='Accessible wet and face-owned minerals react; residual dry rock stays in the whole-domain inventory.',
                    water=('Dynamic mobile liquid capacity' if storage else 'Fixed transport capacities')
                          + '; unresolved capacity is included in geometry with no modeled exchange.')
                report['closed_interval']='Zero boundary flux with independent diffusion over registered wet contacts.'
            if thermal is not None:
                report['thermal_scope']='Transient heat uses the actual oriented flow and storage exchange, with spatial temperature passed to PhreeqcRM at each update.'
                report['spatial_heat']=dict(parameters=thermal_options,
                    physics=('Regional liquid inventories share local thermal-equilibrium temperatures on the same coarse Cartesian domain.'
                              ' Thermal conduction can link hydraulically disconnected regions through the rock.'
                              if region else 'Local thermal equilibrium; declared conductivity plus internal fluid mixing'),
                    reaction='Capacity follows pore volume and solvent mass at conserved sensible energy; mineral reaction enthalpies and pressure work are excluded',
                    hydraulic='Intrinsic viscosity, density in the Darcy solve and pressure bulk modulus remain prescribed')
                if region is not None:
                    report['spatial_heat'].update(
                        heat_grid_shape_zyx=thermal.shape, heat_grid_spacing_zyx_m=thermal.pitch.tolist(),
                        immobile_liquid_reference_density_kg_m3=thermal.liquid_density,
                        sealed_heat='No boundary liquid or advective heat. The x thermal baths operate when explicitly selected.')
            if variable:
                report['project_coupling']=options
                report['restrictions']=[text for text in report['restrictions']
                    if storage is None or not text.startswith('The reaction model uses fixed transport volume')]
                if region is not None and storage:
                    report['restrictions']=[text for text in report['restrictions']
                        if not text.startswith(('Frozen hydraulic flux and transport capacities',
                                                'Prescribed stage temperature. Regional gas partition'))]
                    report['restrictions'].append(
                        'Resolved spatial temperature and no regional gas phase.' if thermal
                        else 'Prescribed stage temperature and no regional gas phase.')
                    if not fine:
                        report['restrictions'].append('Steady OpenLB base advection stays fixed.' if openlb
                                                      else 'Steady Darcy advection stays fixed.')
                if relaxation is not None:
                    report['closed_interval']='Sealed to the bath; internal pressure relaxation and configured diffusion only.'
                    report['storage_scope']=dict(open_boundary='Both x faces use the active recipe at the declared stage absolute pressure',
                        split=('Transport and heat, native reaction, then one connected pressure update per reaction interval'
                               if post_reaction_storage else
                               'Pressure relaxation, advection and conduction, then reaction at each update'
                               if thermal else 'Pressure relaxation, imposed advection and exchange, then reaction at each update'),
                        capacity=('Saturated single liquid; native wet apertures and class K with nominal regional half-cell resistance'
                                  if region else 'Saturated single liquid; coarse harmonic conductivity with class-weighted geometric reference K'),
                        dose='cumulative_PV measures imposed through-flow; boundary component and water budgets also count reservoir exchange',
                        thermal=('Spatial temperature applied; liquid bulk modulus and hydraulic viscosity held constant'
                                 if thermal else 'Stage temperature prescribed; liquid bulk modulus and hydraulic viscosity held constant'))
                    if post_reaction_storage:
                        report['storage_scope']['native_solution_update']=native_update
                    report['restrictions'].append(
                        'Internal storage transfers stay within registered six-connected water components; conductivity and compressibility are declared.'
                        if region else 'Each coarse cell is a single storage domain; conductivity and liquid compressibility are declared model properties.')
                elif storage:
                    report['restrictions'].append('Local single-phase compressibility; no reservoir storage exchange or intercell pressure redistribution from storage.')
                if fine:
                    report['restrictions'].append(
                        'Native masked Darcy re-solves the declared wet topology. Subvoxel wall changes update attached pore storage and conductivity without opening new voxel connections.'
                        if region else 'Native cyclic PETSc using cumulative class-relative phase allocation and a declared porosity-permeability power law.')
            if thermal is not None and region is not None:
                report['restrictions']=[line for line in report['restrictions']
                    if not line.startswith(('Prescribed stage temperature.','No heat feedback from chemistry'))]
                report['restrictions'].append(
                    ('OpenLB reference density and viscosity are prescribed; ' if openlb
                     else 'Darcy density and viscosity are prescribed; ')
                    +'chemical changes affect sensible-heat capacity. Reaction heat and pressure work are excluded.')
                report['closed_interval']=(
                    'No boundary water, solute, or advective heat; conductive heat follows the selected boundary setting.')
            if fixed_exchange:
                report['fixed_field_exchange']=fixed_exchange.report()
                if not storage:
                    report['closed_interval']=(
                        'No boundary water or solute; internal molecular diffusion continues.'
                        if fixed_exchange.diffusion else
                        'No boundary water or solute, and no imposed-flow dispersion during closure.')
            if reaction_db!=DB:
                report.update(database_id=reaction_db,phase_aliases=native_names,
                              prepared_native_fluid_binding=preserve_native)
                report['restrictions'].append('Thermoddem phase aliases preserve formula-unit elements. Molar volumes follow the project inventory.')
            if kinetics:
                report['kinetic_phases']=kinetics
                report['kinetic_integrator']=integrator
                if controls:
                    report['kinetic_controls']=controls
                report['restrictions'].append('Finite-rate parameters use the declared evidence and surface areas; no rate calibration is implied.')
            if scaling is not None:
                report['equilibrium_scaling']=scaling
            if gas_screen:
                report['gas_screen']=gas_screen
                report['restrictions'].append('The declared LLNL ideal-gas saturation screen rejects conditions beyond a single liquid; no gas inventory or flux is solved.')
            store.save_diagnostic(project,run,'history_result.json',report)
            store.update_run(project,run,status='COMPLETED',scientific_validity={'state':'DIAGNOSTIC_ONLY'})
            return report
        except class_charge.Rejected as error:
            if charge is None or charge.recovery is None:
                store.update_run(project,run,status='FAILED',error=str(error))
                raise
            try:
                charge.recovery.reject(error)
            except ValueError as stop:
                store.update_run(project,run,status='FAILED',error=str(stop))
                raise
        except Exception as error:
            store.update_run(project,run,status='FAILED',error=str(error))
            raise
        finally:
            if engine is not None:
                engine.close()
