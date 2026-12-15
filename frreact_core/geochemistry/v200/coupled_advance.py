"""Shared frozen-field advection and native reaction with elemental ledgers."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from geochemistry.rc3 import checkpoint
from geochemistry.rc3.runtime import engine_sha256
from geochemistry.rc3.transport import GraphTransport
from geochemistry.v200.frozen_exponential import EXPONENTIAL, METHODS, ExponentialTransport

REL_TOL=1e-6
MOL_FLOOR=1e-23
CHARGE_ROUNDOFF_FACTOR=512*np.finfo(float).eps


def ledger_matrix(components, phases, phase_catalog):
    # "H" and "O" are the excess-water quantities when H2O is enabled.
    columns=[name for name in components if name!='H2O']
    aqueous=tuple(columns)
    columns.extend(sorted({e for p in phases for e in phase_catalog[p]['elements']}-set(aqueous)))
    matrix=np.zeros((len(components),len(columns)))
    for i,name in enumerate(aqueous):
        matrix[components.index(name),i]=1
    matrix[components.index('H2O'),[columns.index('H'),columns.index('O')]]=(2.,1.)
    solid=np.array([[phase_catalog[p]['elements'].get(e,0.) for e in columns] for p in phases]).reshape(len(phases),len(columns))
    return columns,matrix,solid


def check_steps(steps, transport_method, checkpoint_path, checkpoint_step, restore_path, *,
                metered_explicit_clock=None):
    if type(steps) is not int or steps<1:
        raise ValueError('反应步数须为正整数')
    if steps>1024 and (not isinstance(metered_explicit_clock,(list,tuple,np.ndarray))
                       or len(metered_explicit_clock)!=steps+1):
        raise ValueError('超过 1024 步须使用带预算计量和显式时钟的确认任务')
    if checkpoint_step is not None and (type(checkpoint_step) is not int or not 0<checkpoint_step<steps or checkpoint_path is None):
        raise ValueError('检查点应在首步之后、终止步之前')
    if checkpoint_step is not None and restore_path is not None:
        raise ValueError('一次运行只能保存或恢复检查点')
    if transport_method not in METHODS:
        raise ValueError('请选择已登记的输运时间积分器')


def reaction_clock(duration, steps, events, explicit=None, *, lock_midpoint=False):
    """Return the requested outer step endpoints without moving any fluid switch."""
    if explicit is None:
        clock=np.linspace(0.,duration,steps+1)
        if lock_midpoint and steps%2==0:
            clock[steps//2]=duration/2.
        return clock
    clock=np.asarray(explicit,dtype=float)
    if (clock.shape!=(steps+1,) or clock[0]!=0. or clock[-1]!=duration or
            not np.isfinite(clock).all() or np.any(np.diff(clock)<=0.)):
        raise ValueError('反应时间表须严格递增，包含 0 和模拟终点，并与反应步数一致')
    if not set(events).issubset(clock):
        raise ValueError('反应时间表须包含所有入口流体切换时刻')
    return clock


def advance(eng, grid, phase_names, phase_catalog, initial_stock, binding, schedule, duration, *,
            steps, transport_method, labels=None, monitor=('Ca','C'), retain_history=False,
            independent_sulfur=False, checkpoint_path=None, checkpoint_step=None, restore_path=None,
            restored_native_path=None, allow_future_schedule_branch=False,
            record_reaction_totals=False, progress=None, cuda_uniformization=False,
            restore_guard=None, record_product_totals=False, reaction_times_s=None, profile=None, trace_cells=(),
            native_file_io=False, verification_attempt=None,
            pH_capture=None, comparison_times=None, uniform_source_sha256=None, uniform_source_identities=None,
            savepoint_steps=(), publish_savepoint=None, cpu_scipy_scan=False):
    from geochemistry.v200.native_process_round import NativeProcessRound

    sharded=isinstance(eng, NativeProcessRound)
    multirate=sharded and eng.multirate
    water=grid.water_m3*1000.
    labels=labels or {}
    recipes=binding['recipes']
    try:
        cadence_metadata = {}
        if sharded and eng.cadence_events:
            cadence_metadata = dict(native_cadence_events=eng.cadence_events,
                                    native_cadence_schedule_sha256=eng.cadence_schedule_sha256)
        if multirate and trace_cells:
            raise ValueError('fixed native cadence supports common-time samples, not single-reaction split traces')
        if len(trace_cells)>128 or len(set(trace_cells))!=len(trace_cells) or any(
                not isinstance(cell,(int,np.integer)) or isinstance(cell,bool) or not 0<=cell<len(water)
                for cell in trace_cells):
            raise ValueError('分裂诊断须使用至多 128 个不同的有效化学单元')
        traced=np.asarray(trace_cells,dtype=int)
        trace=[]
        mark=perf_counter()
        required={'H2O','H','O','Charge'}
        if independent_sulfur:
            required.update(('S','Su'))
        if required.union(binding['transport_components'])-set(eng.components):
            raise ValueError('PhreeqcRM 未发现所需输运组分或水相守恒基准')
        used_phase={p for j,p in enumerate(phase_names)
                    if independent_sulfur or np.any(np.isin(eng.modes[:,j],('equilibrium','kinetic')))}
        missing={e for name in used_phase for e in phase_catalog[name]['elements'] if e not in eng.components}
        if missing:
            raise ValueError('未发现反应矿物库存的完整元素分量 '+', '.join(sorted(missing)))
        vectors={name:[row['concentration_mol_L'].get(c,0.) for c in eng.components] for name,row in recipes.items()}
        if cuda_uniformization and transport_method!=EXPONENTIAL:
            raise ValueError('CUDA 冻结图仅用于图矩阵指数输运')
        if cpu_scipy_scan and (verification_attempt is not None or transport_method!=EXPONENTIAL):
            raise ValueError('实验 CPU 扫描仅用于非计量的冻结图试验')
        if transport_method==EXPONENTIAL:
            graph=ExponentialTransport(grid,vectors,schedule,duration,
                cuda_uniformization=cuda_uniformization,cpu_scipy_scan=cpu_scipy_scan)
        else:
            graph=GraphTransport(grid,vectors,schedule,duration)
        meter=None
        if verification_attempt is not None:
            from geochemistry.v200.confirmation_budget import bind_transport
            path,attempt=verification_attempt
            meter=bind_transport(path,attempt,frozen_inflow_m3_s=float(graph.qin.sum()),
                                 model_pores_m3=float(grid.water_m3.sum()))
        names,matrix,solid=ledger_matrix(eng.components,phase_names,phase_catalog)
        public=[labels.get(k,k) for k in names]
        public_transport=[labels.get(k,k) for k in eng.components]
        concentrations=eng.concentration()
        minerals=initial_stock.copy()
        def inventory(c,m,cells=slice(None)):return (c*water[cells,None])@matrix+m@solid
        initial=inventory(concentrations,minerals).sum(axis=0)
        inlet=np.zeros(len(eng.components));outlet=inlet.copy()
        prior=0.
        residuals=np.zeros(len(names)); local_rel=residuals.copy()
        charge_col=names.index('Charge')
        aqueous_solutes=[i for i,c in enumerate(eng.components) if c not in ('H','O','H2O','Charge')]
        def ionic_reference(c,cells=slice(None)):
            # One equivalent per mole as a numerical scale for subtractive
            # cancellation in the near-neutral algebraic charge component.
            return np.abs(c[:,aqueous_solutes]).sum(axis=1)*water[cells]
        charge_bound = 0.
        charge_local_ratio=0.
        btc=[]; stocks=[]; count=0
        history=[]
        track_totals=record_reaction_totals or record_product_totals
        dissolved=np.zeros_like(minerals) if track_totals else None
        precipitated=np.zeros_like(minerals) if track_totals else None
        initialized_stock=None
        monitored=[i for i,name in enumerate(public_transport) if name in monitor]
        clock=reaction_clock(duration,steps,graph.events,reaction_times_s,
                             lock_midpoint=record_reaction_totals)
        if sharded and not set(graph.events).issubset(clock):
            raise ValueError('并行反应时钟须包含所有入口流体切换时刻')
        clocks=dict(setup_s=perf_counter()-mark,restore_s=0.,transport_s=0.,
                    native_initial_equilibrium_s=0.,native_reaction_steps_s=0.,bookkeeping_s=0.,checkpoint_s=0.)
        start=-1
        restart=None
        saved_checkpoint=None
        savepoints=[]
        if progress is not None:
            progress('REACTION_ENGINE_READY',None,0.)
        if restore_path is not None:
            mark=perf_counter()
            with (restore_guard if restore_guard is not None else nullcontext()):
                if sharded:
                    if allow_future_schedule_branch or restored_native_path is not None:
                        raise ValueError('parallel checkpoint requires the same schedule and shard layout')
                    manifest=restore_path/'manifest.json'
                    metadata=json.loads(manifest.read_bytes())
                    arrays,history_state=eng.restore_frozen(restore_path,graph,clock,metadata['step'],
                        uniform_source_sha256=uniform_source_sha256,uniform_source_identities=uniform_source_identities)
                    restored=arrays|{'history':history_state,'step':metadata['step'],'time_s':eng.time}
                else:
                    restored=checkpoint.restore(restore_path,eng,graph,allow_future_schedule_branch=allow_future_schedule_branch,
                                                native_file_io=native_file_io)
                start=restored['step']
                prior=restored['time_s']
                if not 0<start<steps or clock[start]!=prior:
                    raise ValueError('检查点时间与反应步索引不一致')
                state=restored['history']
                if state.get('reaction_times_s')!=(clock.tolist() if reaction_times_s is not None else None):
                    raise ValueError('检查点与反应时间表不一致')
                if state['steps']!=steps or state['transport_method']!=transport_method:
                    raise ValueError('检查点的积分器或时间步配置不一致')
                native_c=eng.concentration()
                concentrations=restored['concentration']
                delta=np.abs(native_c-concentrations)
                if not np.all(delta<=1e-13+1e-9*np.abs(concentrations)):
                    raise ValueError('恢复后的原生溶液浓度与保存状态不一致')
                restart=dict(time_s=prior,reaction_step=start,transport_steps=state['transport_steps'],
                             native_concentration_max_absolute=float(delta.max()),
                             native_concentration_max_relative=float(np.max(delta/np.maximum(np.abs(concentrations),1e-13))),
                             prefix_replayed=False)
                if sharded:
                    restart.update(shard_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                                   native_shards=len(eng.cells))
                    if uniform_source_sha256 is not None:
                        restart['uniform_owner_refinement']=eng.uniform_restart_evidence
                else:
                    with TemporaryDirectory(prefix='ctpro-rm-restore-') as work:
                        raw_path=Path(work)/'restored.raw'
                        if native_file_io:
                            raw_hash=eng.dump_native_fingerprint(raw_path)
                            if restored_native_path is not None:
                                copyfile(raw_path,restored_native_path)
                        else:
                            raw=eng.dump_native(raw_path)
                            raw_hash=hashlib.sha256(raw).hexdigest()
                            if restored_native_path is not None:
                                restored_native_path.write_bytes(raw)
                    native=json.loads((restore_path/'native'/'checkpoint.json').read_text())
                    restart.update(raw_checkpoint_sha256=native['raw_sha256'],native_redump_sha256=raw_hash,
                                   native_redump_exact=raw_hash==native['raw_sha256'])
            inlet,outlet=restored['incoming'],restored['outgoing']
            initial,minerals,residuals,local_rel=(np.asarray(state[k],float) for k in
                                                 ('initial','minerals','residuals','local_rel'))
            charge_bound,charge_local_ratio=state['charge_bound'],state['charge_local_ratio']
            btc,stocks,count=state['btc'],state['stocks'],state['transport_steps']
            if track_totals:
                dissolved=np.asarray(state['cumulative_dissolved_mol'])
                precipitated=np.asarray(state['cumulative_precipitated_mol'])
            if record_product_totals:
                initialized_stock=np.asarray(state['initialized_stock_mol'])
            clocks['restore_s']+=perf_counter()-mark
            if progress is not None:
                progress('CHECKPOINT_RESTORED',start,prior)
        def balance():
            final=inventory(concentrations,minerals).sum(axis=0)
            incoming,outgoing=inlet@matrix,outlet@matrix
            closed=final-initial-incoming+outgoing
            gscale=np.abs(final)+np.abs(initial)+np.abs(incoming)+np.abs(outgoing)
            per=[]
            for j,label in enumerate(public):
                passed=bool(abs(closed[j])<=max(MOL_FLOOR,REL_TOL*gscale[j]) and local_rel[j]<=REL_TOL)
                if label=='Charge':
                    passed=bool(abs(closed[j])<=charge_bound and charge_local_ratio<=1.)
                per.append(dict(component=label,unit='equivalent' if label=='Charge' else 'mol',
                                initial=float(initial[j]),final=float(final[j]),inlet=float(incoming[j]),outlet=float(outgoing[j]),
                                residual=float(closed[j]),relative=float(abs(closed[j])/max(gscale[j],MOL_FLOOR)),
                                local_absolute=float(residuals[j]),local_relative=float(local_rel[j]),
                                passed=passed))
            return per
        if savepoint_steps and (not sharded or verification_attempt is None or not callable(publish_savepoint)
                or any(step<=start for step in savepoint_steps)):
            raise ValueError('durable savepoints require metered native groups and future checkpoint steps')
        if pH_capture is not None:
            pH_capture.configure(comparison_times,clock,start+1,
                                 checkpoint_step if checkpoint_step is not None else len(clock)-1,len(water))
        for index in range(start+1,len(clock)):
            end=float(clock[index])
            if progress is not None:
                progress('STEP_STARTED',index,end)
            if traced.size:
                transport_input=concentrations[traced]
                stock_input=minerals[traced]
            work_totals=multirate and index>0
            measured=dict(residual=np.zeros(len(names)),local=np.zeros(len(names)),charge_ratio=0.,
                          charge_step_bound=0.,wall_s=0.)
            def assess_tick(cells, x, old_stock, fields, time):
                began=perf_counter()
                before=inventory(x,old_stock,cells)
                after=inventory(fields['c'],fields['stock_mol'],cells)
                residual=np.abs(after-before)
                denominator=np.abs(after)+np.abs(before)
                denominator[:,charge_col]=ionic_reference(x,cells)+ionic_reference(fields['c'],cells)
                charge_step_bound=CHARGE_ROUNDOFF_FACTOR*denominator[:,charge_col]+MOL_FLOOR
                ratio=float(np.max(residual[:,charge_col]/charge_step_bound))
                local=np.max(residual/np.maximum(denominator,MOL_FLOOR),axis=0)
                if sharded and (not np.isfinite(after).all() or not np.isfinite(fields['pH']).all()
                               or np.any(fields['stock_mol']<0.)
                               or np.any(np.delete(local,charge_col)>REL_TOL) or ratio>1.):
                    raise ArithmeticError(f'sharded native local balance failed at {time} s')
                measured['residual']=np.maximum(measured['residual'],residual.max(axis=0))
                measured['local']=np.maximum(measured['local'],local)
                measured['charge_ratio']=max(measured['charge_ratio'],ratio)
                measured['charge_step_bound']+=float(charge_step_bound.sum())
                measured['wall_s']+=perf_counter()-began

            def assess_global(fields,incipient,leaving):
                began=perf_counter()
                final=inventory(fields['c'],fields['stock_mol']).sum(axis=0)
                entering,leaving=(inlet+incipient)@matrix,(outlet+leaving)@matrix
                limit=np.maximum(MOL_FLOOR,REL_TOL*(abs(final)+abs(initial)+abs(entering)+abs(leaving)))
                limit[charge_col]=charge_bound+measured['charge_step_bound']
                if not np.isfinite(final).all() or np.any(abs(final-initial-entering+leaving)>limit):
                    raise ArithmeticError(f'sharded native global balance failed at {end} s')
                measured['wall_s']+=perf_counter()-began

            if work_totals:
                trial_stock=minerals.copy()
                trial_dissolved=np.zeros_like(minerals) if track_totals else None
                trial_precipitated=np.zeros_like(minerals) if track_totals else None
                def grouped_tick(cells,x,fields,time):
                    previous_stock=trial_stock[cells]
                    assess_tick(cells,x,previous_stock,fields,time)
                    began=perf_counter()
                    after=fields['stock_mol']
                    if track_totals:
                        delta=after-previous_stock
                        trial_dissolved[cells]+=np.maximum(-delta,0.)
                        trial_precipitated[cells]+=np.maximum(delta,0.)
                    trial_stock[cells]=after
                    measured['wall_s']+=perf_counter()-began
                started=0.
                def metered_transport(event,left,right):
                    nonlocal started
                    if event=='before':
                        started=perf_counter()
                    if meter is not None:
                        meter(event,left,right)
                    if event=='after':
                        clocks['transport_s']+=perf_counter()-started
                old_transport=clocks['transport_s']
                mark=perf_counter()
                ans,inc,out,num=eng.advance_frozen_multirate(graph,concentrations,prior,end,
                    validate_tick=grouped_tick,validate_interval=assess_global,observe_transport=metered_transport)
                reaction_elapsed=perf_counter()-mark-measured['wall_s']-(clocks['transport_s']-old_transport)
            else:
                inc=out=np.zeros(len(eng.components))
                num=0
                if end>prior:
                    mark=perf_counter()
                    concentrations,inc,out,num=graph.advance(concentrations,prior,end,observe_transport=meter)
                    clocks['transport_s']+=perf_counter()-mark
                if traced.size:
                    reaction_input=concentrations[traced]
                def assess(fields):
                    assess_tick(slice(None),concentrations,minerals,fields,end)
                    if sharded:
                        assess_global(fields,inc,out)
                mark=perf_counter()
                if sharded:
                    ans=eng.run(concentrations,end,end-prior,validate=assess)
                else:
                    ans=eng.run(concentrations,end,end-prior)
                    assess(ans)
                reaction_elapsed=perf_counter()-mark-measured['wall_s']
            inlet+=inc;outlet+=out;count+=num
            key='native_initial_equilibrium_s' if index==0 else 'native_reaction_steps_s'
            clocks[key]+=reaction_elapsed
            clocks['bookkeeping_s']+=measured['wall_s']
            mark=perf_counter()
            if record_product_totals and index==0:
                initialized_stock=ans['stock_mol'].copy()
            if track_totals:
                if work_totals:
                    dissolved+=trial_dissolved
                    precipitated+=trial_precipitated
                else:
                    delta=ans['stock_mol']-minerals
                    dissolved+=np.maximum(-delta,0.)
                    precipitated+=np.maximum(delta,0.)
            concentrations,minerals=ans['c'],ans['stock_mol']
            if traced.size:
                trace.append((index,prior,end,transport_input,reaction_input,concentrations[traced],
                              stock_input,minerals[traced],ans['pH'][traced],ans['SI'][traced]))
            if retain_history:
                history.append((end,concentrations[:,monitored].copy(),ans['pH'].copy(),
                                ans['SI'].copy(),minerals.copy()))
            charge_local_ratio=max(charge_local_ratio,measured['charge_ratio'])
            charge_bound+=measured['charge_step_bound']
            residuals=np.maximum(residuals,measured['residual'])
            local_rel=np.maximum(local_rel,measured['local'])
            for face,values in graph.weighted_outlet(concentrations).items():
                btc.append(dict(time_s=end,face=face,**dict(zip(public_transport,values.tolist(),strict=True))))
            for j,p in enumerate(phase_names):
                entry=dict(time_s=end,phase=p,stock_mol=float(minerals[:,j].sum()))
                if track_totals:
                    entry.update(cumulative_dissolved_mol=float(dissolved[:,j].sum()),
                                 cumulative_precipitated_mol=float(precipitated[:,j].sum()))
                stocks.append(entry)
            prior=end
            clocks['bookkeeping_s']+=perf_counter()-mark
            if progress is not None:
                progress('STEP_FINISHED',index,end)
            if record_reaction_totals:
                checked=np.delete(local_rel,charge_col)
                if np.any(checked>REL_TOL) or charge_local_ratio>1.:
                    if progress is not None:
                        progress('LOCAL_BALANCE_FAILED',index,end)
                    break
            if pH_capture is not None:
                pH_capture.observe(end,ans['pH'])
            if index==checkpoint_step or index in savepoint_steps:
                mark=perf_counter()
                state=dict(steps=steps,transport_method=transport_method,transport_steps=count,
                    initial=initial.tolist(),minerals=minerals.tolist(),residuals=residuals.tolist(),
                    local_rel=local_rel.tolist(),charge_bound=charge_bound,charge_local_ratio=charge_local_ratio,
                    btc=btc,stocks=stocks)
                if track_totals:
                    state.update(cumulative_dissolved_mol=dissolved.tolist(),
                                 cumulative_precipitated_mol=precipitated.tolist())
                if record_product_totals:
                    state['initialized_stock_mol']=initialized_stock.tolist()
                if reaction_times_s is not None:
                    state['reaction_times_s']=clock.tolist()
                if progress is not None:
                    progress('CHECKPOINT_WRITING',index,end)
                rolling=index in savepoint_steps
                if rolling and not all(row['passed'] for row in balance()):
                    raise ArithmeticError(f'cannot publish an unbalanced savepoint at step {index}')
                destination=checkpoint_path.parent/f'savepoint-{index:08d}' if rolling else checkpoint_path
                if sharded:
                    saved=eng.checkpoint_frozen(destination,graph,clock,index,
                        dict(concentration=concentrations,incoming=inlet,outgoing=outlet),state)
                else:
                    saved=checkpoint.save(destination,eng,graph,concentrations,inlet,outlet,index,state,
                                                        native_file_io=native_file_io)
                if rolling:
                    sampler=None if pH_capture is None else pH_capture.snapshot_prefix(destination/'paired_pH.npy',end)
                    publish_savepoint(destination, saved, dict(simulated_time_s=end,
                        previous_savepoint_step=savepoints[-1] if savepoints else None,
                        chemistry_cells=len(water),balance_passed=True,restart=restart,
                        native_fixed_cadences=list(eng.cadences) if multirate else [1],pH_clock=sampler,
                        **cadence_metadata))
                    savepoints.append(index)
                else:
                    saved_checkpoint=saved
                clocks['checkpoint_s']+=perf_counter()-mark
                if progress is not None:
                    progress('CHECKPOINT_WRITTEN',index,end)
                if not rolling:
                    break
        per=balance()
        report=dict(status='TEST_ONLY',native_components=list(eng.components),transport_components=public_transport,
                    independent_sulfur_channels=independent_sulfur,component_balances=per,
                    tolerances={'relative':REL_TOL,'scale_floor_mol_or_eq':MOL_FLOOR},
                    charge_scope='transported charge bookkeeping variable with absolute floating-point cancellation bound',
                    charge_limit_equiv=charge_bound,charge_max_local_fraction_of_limit=charge_local_ratio,
                    charge_limit_definition='512 eps × pre/post absolute non-solvent analytical moles (equivalent reference) + 1e-23 eq per cell per step',
                    water_scope='H/O include solvent, H2O is a transported basis variable',
                    chemistry_cells=len(water),transport_steps=count,reaction_steps=steps,transport_method=transport_method,
                    pH_min=float(ans['pH'].min()),pH_max=float(ans['pH'].max()),
                    inventory_before_mol=initial_stock.sum(axis=0).tolist(),inventory_after_mol=minerals.sum(axis=0).tolist(),
                    balance_passed=all(row['passed'] for row in per),engine_sha256=engine_sha256(),
                    phases=list(phase_names),duration_s=duration,
                    completed_reaction_steps=index, simulated_time_s=prior, checkpoint=saved_checkpoint,
                    restart=restart,published_savepoint_steps=savepoints,transport_backend_identity=getattr(graph,'backend_identity',None),
                    transport_backend='cuda_uniformization_binary64' if cuda_uniformization else 'reference')
        if cpu_scipy_scan:
            scan=graph.cpu_scan
            report['transport_backend']=scan.identity['backend']
            report['cpu_scan_execution']=dict(calls=scan.calls,accelerated=scan.accelerated_calls,
                                               exact_norm_decisions=scan.exact_norm_decisions)
        if sharded:
            report.update(native_execution='persistent_processes',native_processes=len(eng.cells),
                          native_input_artifact='phreeqc_shards.json')
        if multirate:
            report.update(native_fixed_cadences=list(eng.cadences),
                          native_reaction_cell_updates=sum(n*len(cells) for left in clock[:index]
                              for n,cells in zip(eng.cadences_at(left),eng.cells,strict=True)),
                          native_reaction_cell_updates_scope='Accepted positive-time prefix on the outer clock; excludes zero-time initialization.')
            report.update(cadence_metadata)
        if independent_sulfur:
            sulfur=[per[public.index(k)] for k in ('S(VI)','S(-II)')]
            report['aggregate_sulfur_residual_mol']=sum(row['residual'] for row in sulfur)
        fields={**ans,'components':np.asarray(public_transport),'fine_to_chem':grid.fine_to_chem,
                'water_m3':grid.water_m3,'initial_stock_mol':initial_stock}
        if track_totals:
            fields.update(cumulative_dissolved_mol=dissolved,cumulative_precipitated_mol=precipitated)
        if record_product_totals:
            fields['initialized_stock_mol']=initialized_stock
            report['native_reaction_model']=eng.identity()
            report['observed_phases']=list(eng.observed_phases)
            report['native_deck_sha256']=hashlib.sha256(eng.deck.encode()).hexdigest()
        if history:
            t,c_hist,ph_hist,si_hist,stock_hist=zip(*history,strict=True)
            fields.update(history_time_s=np.asarray(t), history_c_mol_L=np.stack(c_hist),
                          history_components=np.asarray([public_transport[i] for i in monitored]),
                          history_pH=np.stack(ph_hist),history_SI=np.stack(si_hist),
                          history_stock_mol=np.stack(stock_hist))
        if trace:
            ids,t0,t1,c0,c1,c2,m0,m1,ph,si=zip(*trace,strict=True)
            fields.update(split_trace_cell_ids=traced,split_trace_reaction_step=np.asarray(ids),
                          split_trace_start_s=np.asarray(t0),split_trace_end_s=np.asarray(t1),
                          split_trace_components=np.asarray(public_transport),
                          split_trace_phases=np.asarray(phase_names),
                          split_trace_water_L=water[traced],
                          split_trace_before_transport_mol_L=np.stack(c0),
                          split_trace_before_reaction_mol_L=np.stack(c1),
                          split_trace_after_reaction_mol_L=np.stack(c2),
                          split_trace_before_stock_mol=np.stack(m0),split_trace_after_stock_mol=np.stack(m1),
                          split_trace_pH=np.stack(ph),split_trace_SI=np.stack(si))
            report['split_trace']={'scope':'selected cells only; no reconstruction of earlier steps on restore',
                                   'cell_ids':traced.tolist(),'first_reaction_step':int(ids[0]),
                                   'last_reaction_step':int(ids[-1])}
        if reaction_times_s is not None:
            report['reaction_times_s']=clock.tolist()
        if profile is not None:
            profile.update(clocks)
        if pH_capture is not None:
            sample_info=pH_capture.finish()
            report['comparison_pH_samples']=sample_info
            if not sample_info['complete']:
                report['balance_passed']=False
        return report,fields,btc,stocks,eng.deck
    finally:
        eng.close()


