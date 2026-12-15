#!/usr/bin/env python3
"""Continue an accepted 25-grid slow-exchange model with an adaptive time step.

The default research-exploration mode accepts a coupling step once the native reaction, transport,
hydraulic and pressure-storage solves close their conserved budgets and the accepted mineral, pore,
throat and flow feedback is committed to a native checkpoint. Its time step doubles after
consecutive accepted steps and only shrinks after a real solve, conservation or legality failure.
The precision-verification mode adds the historical physical-change and embedded half-step
temporal-error gates for a specific paper conclusion or numerical sensitivity study.
"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from transport_runtime.transition import publish_saved_transition
from transport_runtime.advance import advance, flow_at, layout_for, model_identity, prepare_transport, transport_field
from transport_runtime.reaction import ROOT, native_setup
from geochemistry.v250 import interface_checkpoint, interface_package, interface_timestep as timestep, reaction_partitions
from geochemistry.v250.mpi_reaction_transport import MpiPartitionedReaction
from geochemistry.v250.runtime_archive import CheckpointArchive
from geochemistry.v250.runtime_checkpoint import RollingStore, json_bytes
from project_results.store import _path_lock, _write_json, sha256_file


FLOW_FIELDS = ('qz', 'qy', 'qx')

# A coupling size that failed a real solve/conservation check is not retried immediately. It becomes
# eligible again after the accepted physical clock has advanced by this many step durations, so a
# transient failure can recover while a persistent one does not cost a failed trial every cycle.
BLOCKED_RETRY_FACTOR = 20.


def same_duration(first, second):
    """Compare coupling durations after the clock-difference rounding of large absolute clocks."""
    return abs(first-second) <= 1e-9*max(abs(first), abs(second))+1e-15


def blocked_for(blocked, duration, clock, factor=BLOCKED_RETRY_FACTOR):
    """True while a previously failed coupling size is inside its retry cooldown."""
    return any(same_duration(duration, size) and clock-when < factor*size
               for size, when in blocked.items())


def validated_capacity_step(workspace, sources):
    """Identify a capacity rejection reproduced and accepted by the installed implementation."""
    path = workspace/'diagnostics'/'capacity-step-repair.json'
    try:
        proof = json.loads(path.read_bytes())
        rejected, accepted, cold = (proof[key] for key in ('rejected','accepted','cold_readback'))
        implementation = sources.get('class_precipitation.py')
        if (proof['schema'] == 'frreact.capacity-step-repair/1'
                and implementation
                and accepted['implementation_source_sha256']['class_precipitation.py'] == implementation
                and accepted['event'] == 'accepted' and rejected['event'] == 'rejected'
                and accepted['parent'] == proof['parent']
                and accepted['interval_s'] == [rejected['clock_s'],rejected['attempted_end_s']]
                and accepted['dt_s'] == rejected['dt_s']
                and cold['checkpoint'] == accepted['checkpoint']
                and cold['clock_s'] == accepted['clock_s']
                and cold['communicator_size'] == 30 and cold['identical_rank_files'] == 60):
            return rejected['clock_s'], rejected['attempted_end_s'], rejected['reason']
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return None


def replaced_capacity_failure(row, validated=None):
    capacity = (
        '同时生成的矿物超出本格许可容量' in row['reason']
        or '反应矿相没有本格可用沉淀空间' in row['reason'])
    interval = (row.get('clock_s'),row.get('attempted_end_s'),row['reason'])
    return capacity and (not row.get('shared_body_capacity') or interval == validated)


def restored_cooldowns(runtime, ledger, shared_capacity, validated=None):
    blocked = {float(size):float(when) for size,when in runtime.get('blocked_sizes',[])}
    if not ledger.exists() or (blocked and not shared_capacity):
        return blocked, []
    rejections = {}
    for line in ledger.read_bytes().splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row.get('event') == 'rejected':
            when = row['clock_s']
            rejections[row['attempted_end_s']-when,when] = row
    if not blocked:
        # Restore the most recent cooldown for each attempted interval.
        for (size,when),row in rejections.items():
            if shared_capacity and replaced_capacity_failure(row,validated):
                continue
            blocked[size] = max(blocked.get(size,when),when)
    removed = []
    if shared_capacity:
        for size,when in list(blocked.items()):
            rejection = rejections.get((size,when))
            if rejection is not None and replaced_capacity_failure(rejection,validated):
                removed.append([size,when])
                del blocked[size]
    return blocked, sorted(removed)


def initial_checkpoint(package, index, preceding=None):
    if preceding is None:
        return interface_package.open_state(package, index, index['stages'][-1]['clock_s'])
    plan = json.loads((preceding/'adaptive-plan.json').read_bytes())
    progress = json.loads((preceding/'progress.json').read_bytes())
    if (progress['state'] != 'completed' or Path(plan['package']) != package
            or plan['package_sha256'] != sha256_file(package/'package.json')):
        raise ValueError('A new plan requires a completed predecessor with the same static model package')
    origin, damaged = RollingStore(preceding/'checkpoints').recover()
    if (damaged or origin.manifest['id'] != progress['checkpoint']
            or origin.manifest['clock_s'] != plan['schedule'][-1]['end_s']):
        raise ValueError('The predecessor native head does not match its completed clock')
    return origin


def configure(package, stage_spec, duration, limits, *, preceding=None, match_transport_nodes=False,
              acceptance_mode=timestep.RESEARCH, coupling_strategy='strict_iterative',
              target_inlet_m3_s=None, step_overrides=None, retain_stage_endpoints=False):
    policy = timestep.acceptance(acceptance_mode)
    index, data = interface_package.load(package)
    origin = initial_checkpoint(package, index, preceding)
    clock = origin.manifest['clock_s']
    if (tuple(origin.manifest['shape_zyx']) != (25, 25, 25)
            or any(key in data for key in ('fast_exchange', 'mobile_routing', 'prescribed_coarse_transport'))
            or 'ct_throat' not in data):
        raise ValueError('Use a native 25-grid slow-exchange checkpoint with CT throat feedback')
    if not 0 < limits['minimum_s'] <= limits['initial_s'] <= limits['maximum_s']:
        raise ValueError('The initial duration must lie within the positive coupling-step bounds')
    if any(not math.isfinite(value) or value <= 0 for value in limits.values()):
        raise ValueError('Time controls must be finite and positive')
    entries = (stage_spec if stage_spec is not None else
               [dict(fluid=origin.manifest['metadata']['fluid'], duration_s=duration)])
    if not entries:
        raise ValueError('Register at least one fluid stage')
    schedule = []
    for entry in entries:
        feed = entry['fluid']
        dt = float(entry['duration_s'])
        end = clock + dt
        if not math.isfinite(end) or end <= clock or feed not in data['vectors']:
            raise ValueError('Each stage needs a finite duration and a packaged feed')
        temperature = float(data['config']['chemistry']['fluids'][feed]['temperature_C'])
        schedule.append(dict(fluid=feed, temperature_C=temperature, start_s=clock, end_s=end))
        clock = end
    if target_inlet_m3_s is not None:
        target = float(target_inlet_m3_s)
        if not math.isfinite(target) or target <= 0.:
            raise ValueError('The prescribed inlet discharge must be finite and positive')
        data['target_inlet_m3_s'] = target
        if 'matched_grid' in data:
            data['matched_grid'] = dict(data['matched_grid'], target_inlet_m3_s=target)
    data['continuation_origin'] = dict(checkpoint=origin.manifest['id'], clock_s=origin.manifest['clock_s'],
                                      checkpoint_sha256=sha256(json_bytes(origin.manifest)).hexdigest())
    data['stage_windows'] = [{k: row[k] for k in ('start_s', 'end_s')} for row in schedule]
    data['start_layout'] = layout_for(data, data['materials'], data['parent']['water_volume_m3'])
    if coupling_strategy not in ('strict_iterative', 'sequential_snia'):
        raise ValueError('Unknown coupling strategy')
    transport_policy = dict(policy['transport'])
    step_control = dict(policy['control'])
    for key, value in (step_overrides or {}).items():
        target = transport_policy if key in ('advance_fraction', 'minimum_substeps', 'maximum_substeps') else step_control
        if key not in target:
            raise ValueError(f'Unknown time-step override {key!r}')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or                 (isinstance(value, float) and not math.isfinite(value)) or value <= 0:
            raise ValueError(f'Time-step override {key!r} needs a finite positive value')
        target[key] = int(value) if key.endswith('steps') or key.endswith('rejections') \
            or key == 'growth_after_accepted' else float(value)
    if target_inlet_m3_s is not None:
        plan_independent_flow = dict(target_inlet_m3_s=float(target_inlet_m3_s),
            basis='prescribed Darcy total inlet at both pressure baths',
            source_package=str(package))
    else:
        plan_independent_flow = None
    plan = dict(schema='frreact.adaptive-interface-continuation/1', package=str(package),
                package_sha256=sha256_file(package/'package.json'), parent=data['continuation_origin'],
                schedule=schedule, clock=limits, acceptance_mode=policy['mode'],
                coupling_strategy=coupling_strategy,
                transport_policy=transport_policy,
                step_control=step_control,
                step_change_limits=timestep.CHANGE_LIMITS,
                temporal_error_limits=timestep.ERROR_LIMITS)
    if plan_independent_flow is not None:
        plan['independent_flow_case'] = plan_independent_flow
    if preceding is not None:
        plan['preceding_workspace'] = str(preceding)
    if retain_stage_endpoints:
        if any(row['end_s']-row['start_s'] < limits['minimum_s'] for row in schedule):
            raise ValueError('A complete fluid stage must span at least the minimum coupling step')
        plan['stage_endpoints'] = dict(schema='frreact.adaptive-stage-endpoints/1',
                                      align_minimum_step=True,
                                      reporting_origin_s=origin.manifest['clock_s'])
    if match_transport_nodes:
        plan['embedded_transport_rule'] = 'matching physical substep nodes'
    return data, origin, plan


def aligned_stage_end(clock, stage_end, wanted, limits):
    """Leave a legal final step and hit the exact registered transition time."""
    minimum = limits['minimum_s']
    remaining = stage_end-clock
    tolerance = 4*math.ulp(stage_end)
    if remaining < minimum-tolerance:
        raise ValueError('Remaining stage interval is shorter than the minimum coupling step')
    if remaining <= wanted+tolerance:
        return stage_end
    if remaining-wanted < minimum-tolerance:
        if remaining < 2*minimum-tolerance:
            if remaining > limits['maximum_s']+tolerance:
                raise ValueError('Stage endpoint cannot be reached within both coupling step bounds')
            return stage_end
        return stage_end-minimum
    return clock+wanted


def retain_stage_checkpoint(workspace, plan, checkpoint):
    interval = plan.get('stage_endpoints')
    if interval is None or checkpoint is None:
        return
    clock = checkpoint.manifest['clock_s']
    for index, stage in enumerate(plan['schedule'], start=1):
        if clock != stage['end_s']:
            continue
        saved = CheckpointArchive(workspace/'milestones'/'states').preserve(checkpoint)
        _write_json(workspace/'milestones'/f'stage-{index}.json', dict(
            stage=index, fluid=stage['fluid'], native_clock_s=clock,
            elapsed_s=clock-interval['reporting_origin_s'], checkpoint=saved.manifest['id'],
            checkpoint_sha256=sha256(json_bytes(saved.manifest)).hexdigest()))
        return


def field_state(data, state):
    material = replace(data['materials'], stock=state.class_stock_mol)
    flow, replacement = flow_at(data, material, data['ct_throat'], state.throat_stock_mol)
    conductance, boundaries = flow.conductance(flow.material.permeability())
    if replacement is not None:
        conductance = replacement
    return flow, replacement, tuple(conductance) + tuple(boundaries)


def resolved_faces(data, state, fields):
    flow, replacement, _ = fields
    volume = state.layout.aggregate(state.layout.volume_m3)
    _, _, _, _, faces = transport_field(data, flow, volume, replacement)
    return tuple(faces[k] for k in FLOW_FIELDS)


def metric_inputs(data):
    material = data['materials']
    return (material.volume.sum(axis=1), material.vm, data['ct_throat'].volume)


def temporal_error(data, initial, reference, candidate):
    previous, fine, full = [field_state(data, state) for state in (initial, reference, candidate)]
    return timestep.error(reference, candidate, initial, *metric_inputs(data),
                          (fine[2], full[2]), resolved_faces(data, initial, previous),
                          resolved_faces(data, reference, fine), resolved_faces(data, candidate, full),
                          data['target'], data['materials'].phases.index('Anhydrite'))


def append_record(path, row):
    with path.open('ab') as stream:
        stream.write(json_bytes(row) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())


CONSERVATION_KEYS = (
    'element_max_local_limit_fraction', 'element_max_local_mol',
    'element_max_global_relative_residual', 'element_worst_local_name',
    'charge_threshold_fraction', 'charge_after_storage_mol_eq', 'native_charge_mode', 'native_charge_controls',
    'closure_water_residual_kg', 'closure_eos_residual_kg',
    'water_native_max_difference_kg', 'required_pressure_drop_Pa',
    'inlet_volume_m3', 'outlet_volume_m3',
    'anhydrite_target_growth_mol', 'anhydrite_target_loss_mol',
    'anhydrite_all_class_loss_mol', 'anhydrite_growth_cells', 'pore_change_m3',
    'maximum_rank_native_advance_s', 'hydraulic_wall_s', 'shared_body_capacity')


def journal_checkpoint(path, checkpoint, checkpoint_wall_s=None):
    checks = checkpoint.manifest['metadata']['checks']
    timing = {} if checkpoint_wall_s is None else dict(
        checkpoint_wall_s=checkpoint_wall_s, total_wall_s=checks['adaptive']['wall_s']+checkpoint_wall_s)
    conservation = {key: checks[key] for key in CONSERVATION_KEYS if key in checks}
    append_record(path, dict(event='accepted', checkpoint=checkpoint.manifest['id'],
                             parent=checkpoint.manifest['parent'], clock_s=checkpoint.manifest['clock_s'],
                             conservation=conservation, **checks['adaptive'], **timing))


def reversed_records(path):
    """Read the active recovery event without loading the scientific history."""
    if not path.exists():
        return
    with path.open('r+b') as stream:
        offset = stream.seek(0, os.SEEK_END)
        carry = b''
        torn = False
        if offset:
            stream.seek(offset - 1)
            torn = stream.read(1) != b'\n'
        while offset > 0:
            size = min(offset, 16384)
            offset -= size
            stream.seek(offset)
            block = stream.read(size) + carry
            lines = block.split(b'\n')
            carry = lines[0] if offset else b''
            if torn and len(lines) == 1:
                continue
            if torn:
                stream.truncate(offset + len(block) - len(lines[-1]))
                torn = False
                lines.pop()
            yield from (json.loads(line) for line in reversed(lines[1:] if offset else lines) if line)
        if torn:
            stream.truncate(0)


def resume_journal(path, checkpoint, clock):
    recent = []
    latest = None
    for row in reversed_records(path):
        if row['event'] in ('accepted', 'recovery'):
            latest = row
            break
        if row['event'] == 'rejected' and row['clock_s'] == clock:
            recent.append(row)
    if checkpoint is None:
        if latest:
            raise ValueError('An adaptive acceptance ledger requires its native recovery head')
        return recent
    identifier = checkpoint.manifest['id']
    if latest and latest['checkpoint'] == identifier:
        return recent
    if latest and latest['checkpoint'] != checkpoint.manifest['parent']:
        append_record(path, dict(event='recovery', checkpoint=identifier, clock_s=checkpoint.manifest['clock_s']))
    journal_checkpoint(path, checkpoint)
    return []


def native_cost(engine, initial_work):
    final_work = engine.runtime_report()['workers']
    pairs = list(zip(initial_work, final_work, strict=True))
    return dict(native_rank_calls=sum(b['successful_updates'] - a['successful_updates'] for a, b in pairs),
                failed_native_rank_calls=sum(b['failed_updates'] - a['failed_updates'] for a, b in pairs),
                native_worker_peak_rss_sum_bytes=sum({b['pid']:b['process_peak_rss_bytes'] for _, b in pairs}.values()))


def prune(store, model):
    """Discard unretained accepted objects only in this new adaptive workspace."""
    with store._writer():
        retained = store.retained()
        if len(retained) < 2:
            return
        names = {item.directory.name for item in retained}
        oldest = retained[-1].manifest['clock_s']
        for directory in store.root.iterdir():
            if (directory.name in names or not re.fullmatch(r'[a-f0-9]{32}', directory.name)
                    or not directory.is_dir() or directory.is_symlink()):
                continue
            manifest = json.loads((directory/'manifest.json').read_bytes())
            if (manifest['id'] == directory.name and manifest['clock_s'] < oldest
                    and manifest['metadata']['model'] == model):
                shutil.rmtree(directory)


def trial(data, model, engine, before, start, end, scratch, substeps, *, prepared=None):
    window = dict(start_s=start, end_s=end)
    return advance(data | dict(transport_substeps=substeps), engine, before, window, scratch, model,
                   compare_body_only=False, prepared_transport=prepared)


def session_alive(engine):
    """A native failure is retryable only while the persistent MPI session is alive."""
    if getattr(engine, 'world', None) is not None:
        return engine.session.child is not None
    child = getattr(engine.session, 'child', None)
    return child is not None and child.poll() is None


def native_recoverable(reason):
    return any(message in reason for message in
               ('materialized feed native reaction', 'Interface element budget failed',
                'charge_eq cumulative defect', 'Native shared pore capacity'))


def trial_with_native_recovery(data, model, engine, state, start, end, work, substeps, rewind, journal, *, minimum_s):
    prepared = prepare_transport(data | {'transport_substeps':substeps}, state,
                                 dict(start_s=start,end_s=end), model, compare_body_only=False)
    requested = (data.get('exchange_controls') or {}).get('native_mode', 'regular')
    modes = ('regular', 'difficult', 'balance')
    choices = modes[modes.index(requested):]
    preference = data.get('native_mode_preference')
    preferred = bool(preference and preference['interval_s']==[start,end] and requested=='regular')
    if preferred:
        choices = (preference['mode'],) + choices
        append_record(journal, dict(event='native_mode_preference', clock_s=start, attempted_end_s=end,
            config_sha256=preference['config_sha256'], parent=preference['parent'], modes=list(choices),
            activity_seed=preference.get('activity_seed')))
    for index, mode in enumerate(choices):
        case = data | {'exchange_controls': (data.get('exchange_controls') or {}) | {'native_mode':mode}}
        trial_started = perf_counter()
        try:
            directory = work / ('preferred-'+mode if preferred and index==0 else mode)
            if preferred and index==0 and preference.get('activity_seed')=='committed_parent':
                rewind()
                with engine.retry_solution_activities(work):
                    return trial(case, model, engine, state, start, end, directory, substeps, prepared=prepared)
            return trial(case, model, engine, state, start, end, directory, substeps, prepared=prepared)
        except ValueError as error:
            failed_trial_wall_s = perf_counter()-trial_started
            if not native_recoverable(str(error)) or not session_alive(engine):
                raise
            if index+1 == len(choices):
                if not str(error).startswith('Interface element budget failed'):
                    raise
                at_minimum = same_duration(end-start,minimum_s)
                if at_minimum:
                    append_record(journal, dict(event='native_activity_retry', clock_s=start, attempted_end_s=end,
                        native_mode=mode, reason=str(error), reused_transport=True, failed_trial_wall_s=failed_trial_wall_s))
                else:
                    rewind()
                    append_record(journal, dict(event='native_parent_activity_retry', clock_s=start,
                        attempted_end_s=end,native_mode=mode,reason=str(error),reused_transport=True,
                        seed_from='committed_parent',failed_trial_wall_s=failed_trial_wall_s))
                with engine.retry_solution_activities(work):
                    if at_minimum:
                        rewind()
                    return trial(case,model,engine,state,start,end,work/'seeded-activities',substeps,prepared=prepared)
            append_record(journal, dict(event='native_mode_retry', clock_s=start, attempted_end_s=end,
                native_mode=mode, next_native_mode=choices[index+1], reason=str(error), reused_transport=True,
                failed_trial_wall_s=failed_trial_wall_s))
            rewind()


def run(data, origin, plan, workspace, *, stop_after=None, stage_committed=None, until_stage=None, stop_requested=None):
    if plan.get('requested_backend') is not None:
        from geochemistry.v250.petsc_coupling import current_world
        world = current_world()
        if world is None or plan['requested_backend'] != world.fluid_backend:
            raise ValueError('Requested fluid backend is unavailable in the current MPI session')
    plan_path = workspace/'adaptive-plan.json'
    if plan_path.exists():
        if json.loads(plan_path.read_bytes()) != plan:
            raise ValueError('Resume the same registered adaptive plan')
    else:
        _write_json(plan_path, plan)
    schedule, limits = plan['schedule'], plan['clock']
    mode = plan['acceptance_mode']
    coupling_strategy = plan.get('coupling_strategy', 'strict_iterative')
    data = dict(data)
    data['coupling_strategy'] = coupling_strategy
    policy = timestep.acceptance(mode)
    precision = policy['precision']
    control = plan.get('step_control', policy['control'])
    substep_minimum = plan['transport_policy']['minimum_substeps']
    match_transport = precision and 'embedded_transport_rule' in plan
    store = RollingStore(workspace/'checkpoints', maximum_bytes=512*1024**2)
    ledger = workspace/'steps.jsonl'
    head, damaged = store.recover() if store.head.exists() else (None, [])
    checkpoint = origin if head is None else head
    clock = checkpoint.manifest['clock_s']
    recent_rejections = resume_journal(ledger, head, clock)
    state_data = checkpoint.manifest['metadata']
    data['temperature'] = state_data['temperature_C']
    data['feed'] = state_data['fluid']
    config, stock, bulk, water, _, _, _ = native_setup(data, data['start_layout'])
    with TemporaryDirectory(prefix='.adaptive-trial-', dir=workspace) as scratch:
        scratch = Path(scratch)
        engine = MpiPartitionedReaction(config, stock, bulk, water, workspace/'mpi.log')
        try:
            model = model_identity(data, engine)
            model.update(schedule=schedule, adaptive_plan_sha256=sha256(json_bytes(plan)).hexdigest(),
                         coupling_strategy=coupling_strategy)
            expected = origin.manifest['metadata']['model']
            changing = {'schedule', 'continuation_origin', 'adaptive_plan_sha256', 'coupling_strategy'}
            if 'independent_flow_case' in plan:
                changing.add('matched_grid')
            if ({k:v for k,v in model.items() if k not in changing}
                    != {k:v for k,v in expected.items() if k not in changing}):
                raise ValueError('Adaptive continuation differs from the accepted physical model')
            if head is not None and model != state_data['model']:
                raise ValueError('Adaptive checkpoint differs from the registered plan and solver')
            state = interface_checkpoint.restore(checkpoint, engine, state_data['model'],
                                                 workflow_directory=workspace)
            if head is not None and data.get('shared_body_capacity'):
                diagnostic = interface_checkpoint.reaction_diagnostics(head)
                if diagnostic is not None and 'shared_capacity_cells' in diagnostic:
                    cells = diagnostic['shared_capacity_cells']
                    if cells.size:
                        prices = np.zeros((len(state.layout.volume_m3), 2))
                        prices[cells] = diagnostic['shared_capacity_price']
                        prices.setflags(write=False)
                        data['shared_capacity_price_hint'] = prices
            runtime = {} if head is None else state_data['checks']['adaptive']['next']
            if head is not None and data.get('implementation_source_sha256'):
                old_source = state_data['checks']['adaptive'].get('implementation_source_sha256', {})
                new_source = data['implementation_source_sha256']
                if old_source != new_source:
                    append_record(ledger, dict(event='implementation_transition', clock_s=clock,
                        checkpoint=head.manifest['id'], previous_source_sha256=old_source,
                        implementation_source_sha256=new_source))
            wanted = runtime.get('wanted_s', limits['initial_s'])
            qualified = runtime.get('qualified_s', 0.)
            previous_stage = runtime.get('stage')
            growth_delay = runtime.get('growth_delay', 0)
            growth_streak = runtime.get('growth_streak', 0)
            shared_capacity = data.get('shared_body_capacity')
            repair = validated_capacity_step(workspace,data.get('implementation_source_sha256', {})) if shared_capacity else None
            blocked, obsolete = restored_cooldowns(runtime,ledger,shared_capacity,repair)
            if obsolete:
                append_record(ledger, dict(event='capacity_cooldown_requalified', clock_s=clock,
                    checkpoint=checkpoint.manifest['id'], retired_blocked_sizes=obsolete))
            while (wanted > limits['minimum_s']*(1.+1e-12)
                   and blocked_for(blocked, wanted, clock, control.get('blocked_retry_factor', BLOCKED_RETRY_FACTOR))):
                wanted = max(limits['minimum_s'], wanted*control['rejection_factor'])
                growth_streak = 0
            initial_pore = float(plan.get('independent_flow_case', {}).get(
                'initial_pore_m3', np.sum(data['parent']['water_volume_m3'])))
            reject_count = len(recent_rejections)
            rejected_sizes = set()
            if recent_rejections:
                last = recent_rejections[0]
                for row in recent_rejections:
                    if row['clock_s'] == clock:
                        rejected_sizes.add(row['attempted_end_s'] - row['clock_s'])
                last_duration = last['attempted_end_s'] - clock
                source_recovery = (data.get('native_mode_recovery') and not last.get('native_mode_recovery')
                                   and native_recoverable(last['reason']))
                capacity_recovery = shared_capacity and replaced_capacity_failure(last,repair)
                exhausted = (reject_count >= control['maximum_rejections']
                             or last.get('budget_exhausted', last_duration <= limits['minimum_s']*(1.+1e-12)))
                if exhausted and not (source_recovery or capacity_recovery):
                    _write_json(workspace/'progress.json',
                                dict(state='stopped', accepted_clock_s=clock, reason=last['reason'],
                                     acceptance_mode=mode))
                    raise ValueError('Native parent remains intact after exhausting the recovery budget')
                if source_recovery or capacity_recovery:
                    append_record(ledger, dict(event='native_solver_recovery', clock_s=clock,
                        reason=last['reason'], implementation_source_sha256=data['implementation_source_sha256']))
                wanted = max(limits['minimum_s'], last_duration*control['rejection_factor'])
                while (wanted > limits['minimum_s']*(1.+1e-12)
                       and any(same_duration(wanted, size) for size in rejected_sizes)):
                    wanted = max(limits['minimum_s'], wanted*control['rejection_factor'])
                previous_stage = last['stage']
                growth_delay = 4
                growth_streak = 0
            accepted_here = 0
            if damaged:
                append_record(ledger, dict(event='restored_previous', clock_s=clock, failures=damaged))
            retain_stage_checkpoint(workspace, plan, head)
            if not damaged:
                prune(store, model)
            current = field_state(data, state)
            while clock < schedule[-1]['end_s']:
                stage_index, stage = next((i, row) for i, row in enumerate(schedule) if clock < row['end_s'])
                if stage_index != previous_stage and previous_stage is not None:
                    wanted = min(wanted, limits['initial_s'])
                    qualified = 0.
                    growth_delay = 0
                    growth_streak = 0
                previous_stage = stage_index
                if (data['feed'], data['temperature']) != (stage['fluid'], stage['temperature_C']):
                    data.pop('shared_capacity_price_hint', None)
                data.update(feed=stage['fluid'], temperature=stage['temperature_C'])
                proposed_end = clock + wanted
                stage_end = stage['end_s']
                end = stage_end if proposed_end >= stage_end - 4 * math.ulp(stage_end) else proposed_end
                if 'stage_endpoints' in plan:
                    end = aligned_stage_end(clock, stage_end, wanted, limits)
                duration = end - clock
                if duration <= 0.:
                    raise ValueError('The clock cannot represent the requested accepted interval')
                if 'stage_endpoints' in plan and (duration < limits['minimum_s'] - 4*math.ulp(end)
                        or duration > limits['maximum_s'] + 4*math.ulp(end)):
                    raise ValueError('The aligned stage step lies outside the registered duration bounds')
                started = perf_counter()
                initial_work = engine.runtime_report()['workers']
                transport_policy = plan['transport_policy']
                if transport_policy.get('mode') == 'flow_regime':
                    timescales = timestep.flow_timescales(
                        initial_pore, data['target_inlet_m3_s'],
                        length_m=float(np.max(data['grid']['native_coordinates']['spacing']))
                        * float(data['grid']['factor'])*max(origin.manifest['shape_zyx']),
                        diffusion_m2_s=float(data['config']['feedback']['diffusion_m2_s']))
                    full_substeps = timestep.substeps_for_duration(duration, timescales, transport_policy)
                    half_substeps = max(2, math.ceil(full_substeps/2))
                    regime = timestep.describe_step(duration, timescales, full_substeps)
                else:
                    full_substeps, half_substeps = timestep.transport_counts(
                        duration, limits['transport_limit_s'], match_half_nodes=match_transport,
                        minimum_substeps=substep_minimum)
                    regime = None
                _write_json(workspace/'progress.json',
                            dict(state='attempting', accepted_clock_s=clock, attempted_end_s=end,
                                 stage=stage_index, acceptance_mode=mode, dt_s=duration,
                                 coupling_strategy=coupling_strategy,
                                 transport_substeps=full_substeps, flow_regime=regime))
                with TemporaryDirectory(prefix='step-', dir=scratch) as step:
                    step = Path(step)
                    certificate = None
                    driver = None
                    metrics = None
                    change = None
                    try:
                        with engine.coupling_trial() as (save_full, rewind, apply_full):
                            if data.get('native_mode_recovery'):
                                result, faces, checks, raw = trial_with_native_recovery(
                                    data, model, engine, state, clock, end, step, full_substeps, rewind, ledger,
                                    minimum_s=limits['minimum_s'])
                            else:
                                result, faces, checks, raw = trial(
                                    data, model, engine, state, clock, end, step/'full', full_substeps)
                            # Require the physical inlet dose independently of solver convergence.
                            np.testing.assert_allclose(checks['inlet_volume_m3'], data['target_inlet_m3_s']*duration,
                                                       rtol=2e-13, atol=0.)
                            after = field_state(data, result)
                            metrics = timestep.changes(state, result, *metric_inputs(data), (current[2], after[2]))
                            driver = timestep.aqueous_driver(state, result, data['components'],
                                                             origin.manifest['shape_zyx'])
                            change = timestep.utilization(metrics, timestep.CHANGE_LIMITS)
                            if precision:
                                if change > 1.:
                                    raise ValueError(f'Physical change bounds exceeded: {metrics}')
                                if duration > qualified * (1. + 1e-12):
                                    save_full()
                                    rewind()
                                    mid = clock + duration / 2
                                    first, _, first_checks, _ = trial(data, model, engine, state, clock, mid,
                                                                      step/'half-1', half_substeps)
                                    fine, _, fine_checks, _ = trial(data, model, engine, first, mid, end,
                                                                    step/'half-2', half_substeps)
                                    fine_dose = first_checks['inlet_volume_m3'] + fine_checks['inlet_volume_m3']
                                    np.testing.assert_allclose(fine_dose, checks['inlet_volume_m3'],
                                                               rtol=2e-13, atol=0.)
                                    certificate = temporal_error(data, state, fine, result)
                                    if timestep.utilization(certificate,timestep.ERROR_LIMITS) > 1.:
                                        driver = timestep.aqueous_driver(fine, result, data['components'],
                                                                         origin.manifest['shape_zyx'])
                                        raise ValueError(f'Time-discretization bounds exceeded: {certificate}')
                                    apply_full()
                                    qualified = max(qualified, duration)
                    except (ValueError, ArithmeticError, AssertionError) as exc:
                        reject_count += 1
                        alive = session_alive(engine)
                        exhausted = (duration <= limits['minimum_s']*(1.+1e-12)
                                     or (end == stage['end_s'] and duration < limits['minimum_s'])
                                     or reject_count >= control['maximum_rejections']
                                     or not alive)
                        try:
                            cost = native_cost(engine, initial_work)
                        except (OSError, RuntimeError, ValueError) as report_error:
                            cost = dict(native_work_unavailable=str(report_error))
                        append_record(ledger, dict(event='rejected', clock_s=clock, attempted_end_s=end,
                            reason=str(exc), wall_s=perf_counter()-started, stage=stage_index,
                            attempt=reject_count, budget_exhausted=exhausted, acceptance_mode=mode,
                            native_mode_recovery=bool(data.get('native_mode_recovery')),
                            shared_body_capacity=bool(data.get('shared_body_capacity')),
                            native_session_alive=alive, dt_s=duration,
                            change=metrics, embedded_error=certificate, aqueous_driver=driver,
                            **cost))
                        if exhausted:
                            _write_json(workspace/'progress.json',
                                        dict(state='stopped', accepted_clock_s=clock, reason=str(exc),
                                             acceptance_mode=mode, dt_s=duration, native_session_alive=alive))
                            raise
                        blocked[duration] = clock
                        rejected_sizes.add(duration)
                        wanted = max(limits['minimum_s'], duration*control['rejection_factor'])
                        while (wanted > limits['minimum_s']*(1.+1e-12)
                               and any(same_duration(wanted, size) for size in rejected_sizes)):
                            wanted = max(limits['minimum_s'], wanted*control['rejection_factor'])
                        growth_delay = 4
                        growth_streak = 0
                        continue
                    if precision:
                        if change > 0.8:
                            qualified = 0.
                            wanted = max(limits['minimum_s'], duration / 2)
                            growth_delay = 4
                        elif certificate is not None and timestep.utilization(certificate, timestep.ERROR_LIMITS) >= .8:
                            wanted = duration
                            growth_delay = 3
                        elif growth_delay:
                            growth_delay -= 1
                            wanted = duration
                        elif change < 0.65:
                            wanted = min(limits['maximum_s'], max(limits['minimum_s'], duration*2))
                        else:
                            wanted = duration
                    else:
                        # Research mode: the step was accepted by the native/transport/storage and
                        # legality checks. Grow geometrically after consecutive accepted steps.
                        accepted_at_wanted = timestep.close(end, proposed_end)
                        maximum = limits['maximum_s']
                        if accepted_at_wanted and duration < maximum*(1.-1e-12):
                            growth_streak += 1
                            if growth_streak >= control['growth_after_accepted']:
                                candidate = min(maximum, duration*control['growth_factor'])
                                if blocked_for(blocked, candidate, clock, control.get('blocked_retry_factor', BLOCKED_RETRY_FACTOR)):
                                    wanted, growth_streak = duration, 0
                                else:
                                    wanted, growth_streak = candidate, 0
                            else:
                                wanted = duration
                        else:
                            wanted = duration
                            growth_streak = 0
                        growth_delay = 0
                        rejected_sizes.clear()
                    checks['adaptive'] = dict(interval_s=[clock,end], stage=stage_index, dt_s=duration,
                        transport_substeps=checks['transport']['substeps'], wall_s=perf_counter()-started,
                        embedded_transport_substeps=([half_substeps, half_substeps] if certificate is not None else None),
                        previously_rejected_attempts=reject_count, inlet_volume_m3=checks['inlet_volume_m3'],
                        initial_liquid_pore_m3=initial_pore,
                        trial_state='native-memory-snapshots/1', acceptance_mode=mode,
                        coupling_strategy=coupling_strategy,
                        interface_exchange_correction=('same-step nonlinear correction'
                                                       if coupling_strategy == 'strict_iterative'
                                                       else 'omitted; exchange integrated in implicit transport'),
                        flow_regime=regime,
                        change=metrics, aqueous_driver=driver, embedded_error=certificate,
                        next=dict(wanted_s=wanted,qualified_s=qualified,stage=stage_index,
                                  growth_delay=growth_delay,growth_streak=growth_streak,
                                  blocked_sizes=sorted([size, when] for size, when in blocked.items())),
                        **native_cost(engine, initial_work))
                    if 'requested_backend' in plan:
                        checks['adaptive'].update(reference_backend=plan['reference_backend'],
                            requested_backend=plan['requested_backend'], effective_backend=engine.world.fluid_backend,
                            campaign_role=plan['campaign_role'], physical_mpi_ranks=engine.world.size)
                    if data.get('transport_deployment_sha256'):
                        checks['adaptive']['transport_deployment_sha256']=data['transport_deployment_sha256']
                    if data.get('implementation_source_sha256'):
                        checks['adaptive']['implementation_source_sha256'] = data['implementation_source_sha256']
                    if 'stage_endpoints' in plan:
                        origin_s = plan['stage_endpoints']['reporting_origin_s']
                        checks['adaptive'].update(
                            elapsed_interval_s=[clock-origin_s, end-origin_s],
                            transport_timing_s=checks['transport']['linear_timing_s'],
                            transport_factorization=checks['transport']['factorization'],
                            boundary_component_mol={key: checks[key] for key in (
                                'advection_in_mol','advection_out_mol','storage_in_mol','storage_out_mol')})
                    save_started = perf_counter()
                    head = interface_checkpoint.save(store, engine, result, shape=origin.manifest['shape_zyx'],
                        model=model, fluid=data['feed'], temperature_C=data['temperature'], faces=faces, checks=checks,
                        parent=None if head is None else head.manifest['id'], pre_storage_reaction=raw)
                    journal_checkpoint(ledger, head, perf_counter()-save_started)
                if data.get('shared_body_capacity'):
                    prices = raw.get('shared_capacity_price')
                    if prices is not None and np.any(prices > 0.):
                        prices.setflags(write=False)
                        data['shared_capacity_price_hint'] = prices
                    else:
                        data.pop('shared_capacity_price_hint', None)
                checkpoint, state, clock = head, result, end
                current = after
                reject_count = 0
                retain_stage_checkpoint(workspace, plan, head)
                if stage_committed is not None and clock == stage_end:
                    stage_committed(stage_index + 1)
                prune(store, model)
                _write_json(workspace/'progress.json', dict(state='accepted', accepted_clock_s=clock,
                                                            checkpoint=head.manifest['id'], stage=stage_index,
                                                            acceptance_mode=mode, dt_s=duration, wanted_s=wanted))
                accepted_here += 1
                stage_pause = until_stage == stage_index + 1 and clock == stage_end
                pause_requested = stop_requested is not None and stop_requested()
                if (accepted_here == stop_after or stage_pause or pause_requested) and clock < schedule[-1]['end_s']:
                    _write_json(workspace/'progress.json', dict(state='paused_at_checkpoint', accepted_clock_s=clock,
                                                                checkpoint=head.manifest['id'], stage=stage_index,
                                                                acceptance_mode=mode))
                    return
            _write_json(workspace/'progress.json', dict(state='completed', accepted_clock_s=clock,
                                                        checkpoint=checkpoint.manifest['id'],
                                                        acceptance_mode=mode))
        finally:
            engine.close()

def export(workspace, destination):
    if destination.exists() or destination.is_relative_to(workspace/'checkpoints'):
        raise ValueError('Use a new output directory outside the native checkpoint store')
    plan = json.loads((workspace/'adaptive-plan.json').read_bytes())
    index, data = interface_package.load(Path(plan['package']))
    store = RollingStore(workspace/'checkpoints')
    if not store.head.exists():
        raise ValueError('No complete adaptive result is available for export')
    with store._writer():
        end, rejected = store.recover()
        if rejected or sha256_file(Path(plan['package'])/'package.json') != plan['package_sha256']:
            raise ValueError('The adaptive result and static inputs must be intact')
        start = next((item for item in store.retained() if item.manifest['id']==end.manifest['parent']), None)
        if start is None:
            if end.manifest['parent'] is not None:
                raise ValueError('The preceding native state is absent')
            preceding = Path(plan['preceding_workspace']) if 'preceding_workspace' in plan else None
            start = initial_checkpoint(Path(plan['package']), index, preceding)
            if start.manifest['id'] != plan['parent']['checkpoint']:
                raise ValueError('The registered adaptive parent has changed')
        metadata = end.manifest['metadata']
        time_a, time_b = metadata['checks']['adaptive']['interval_s']
        data.update(feed=metadata['fluid'], temperature=metadata['temperature_C'],
                    stage_windows=[dict(start_s=time_a, end_s=time_b)])
        return publish_saved_transition(data, start, end, destination, rebuild_steady=True)


def verify_recovery(workspace, receipt):
    """Reopen a completed adaptive head on a fresh MPI pool without a physical step."""
    plan = json.loads((workspace/'adaptive-plan.json').read_bytes())
    package = Path(plan['package'])
    index, data = interface_package.load(package)
    checkpoint = initial_checkpoint(package, index, workspace)
    verify_checkpoint(data, checkpoint, workspace, receipt)


def verify_checkpoint(data, checkpoint, workspace, receipt):
    """Read a declared native state on cold ranks and verify in-memory rollback."""
    data = dict(data)
    metadata = checkpoint.manifest['metadata']
    data.update(feed=metadata['fluid'], temperature=metadata['temperature_C'])
    layout = layout_for(data, data['materials'], data['parent']['water_volume_m3'])
    config, stock, bulk, water, *_ = native_setup(data, layout)
    with TemporaryDirectory(prefix='.adaptive-readback-', dir=workspace) as folder:
        scratch = Path(folder)
        engine = MpiPartitionedReaction(config, stock, bulk, water, scratch/'mpi.log')
        try:
            started = perf_counter()
            state = interface_checkpoint.restore(checkpoint, engine, metadata['model'], workflow_directory=scratch)
            cold_restore_s = perf_counter() - started
            original = engine.concentration()
            np.testing.assert_allclose(original, state.concentration_mol_L, rtol=1e-11, atol=1e-12)
            before, after = (scratch/name for name in ('before', 'after'))
            engine.checkpoint(before)
            started = perf_counter()
            clock = checkpoint.manifest['clock_s']
            alternate = float(np.nextafter(clock, np.inf))
            with engine.coupling_trial() as (save, rewind, apply):
                engine.SetTemperature(np.full(engine.n, metadata['temperature_C'] - 1.))
                engine.set_transport_clock(alternate)
                save()
                rewind()
                np.testing.assert_array_equal(engine.concentration(), original)
                apply()
                if engine.time != alternate:
                    raise ValueError('The saved trial clock did not return')
                rewind()
            memory_wall_s = perf_counter() - started
            if engine.time != clock:
                raise ValueError('The reopened native clock changed')
            engine.checkpoint(after)
            members = reaction_partitions.members(before)
            native_files = [name for name in members if name != reaction_partitions.INDEX]
            if (members != reaction_partitions.members(after)
                    or any(sha256_file(before/name) != sha256_file(after/name) for name in native_files)):
                raise ValueError('At least one reopened native rank file changed on rollback')
            _write_json(receipt, dict(checkpoint=checkpoint.manifest['id'], clock_s=clock,
                communicator_size=engine.world.size if engine.world is not None else engine.communicator_size,
                logical_shards=len(engine.ranges), identical_rank_files=len(native_files),
                cold_native_restore_wall_s=cold_restore_s, snapshot_sequence_wall_s=memory_wall_s,
                cells=state.layout.n_mobile, interface_cells=len(state.layout.cells),
                maximum_concentration_readback_abs_mol_L=float(np.max(np.abs(
                    original-state.concentration_mol_L)))))
        finally:
            engine.close()


def compare(reference, candidate):
    plans = [json.loads((folder/'continuation.json').read_bytes()) for folder in (reference, candidate)]
    same = ('package_sha256', 'parent', 'target_inlet_m3_s', 'fluid', 'temperature_C',
            'storage_boundary', 'fast_exchange')
    if any(plans[0][key] != plans[1][key] for key in same):
        raise ValueError('Time-step comparison requires the same native parent, fluid and boundary')
    package = Path(plans[0]['package'])
    index, data = interface_package.load(package)
    if sha256_file(package/'package.json') != plans[0]['package_sha256']:
        raise ValueError('The registered parent package changed')
    parent = interface_package.open_state(package, index, plans[0]['parent']['clock_s'])
    accepted = [RollingStore(folder/'checkpoints').recover() for folder in (reference, candidate)]
    expected = [plan['windows'][-1]['end_s'] for plan in plans]
    if expected[0] != expected[1] or any(failures or end.manifest['clock_s'] != t
                                          for (end, failures), t in zip(accepted, expected, strict=True)):
        raise ValueError('Both calculations must have accepted the same complete physical interval')
    receipts = [json.loads((path/'verification.json').read_bytes()) for path in (reference, candidate)]
    doses = []
    bath = []
    for (head, _), receipt, plan in zip(accepted, receipts, plans, strict=True):
        if receipt['checkpoint'] != head.manifest['id'] or len(receipt['steps']) != len(plan['windows']):
            raise ValueError('A paired calculation is missing its accepted accounting record')
        doses.append(math.fsum(row['inlet_volume_m3'] for row in receipt['steps']))
        row = data['components'].index('H2O')
        bath.append(dict(in_mol=math.fsum(step['storage_in_mol'][row] for step in receipt['steps']),
                         out_mol=math.fsum(step['storage_out_mol'][row] for step in receipt['steps'])))
    np.testing.assert_allclose(doses[0], doses[1], rtol=2e-13, atol=0.)
    states = [interface_checkpoint.read(item, item.manifest['metadata']['model'])
              for item in (parent, accepted[0][0], accepted[1][0])]
    metrics = temporal_error(data, *states)
    return dict(schema='frreact.dual-water-step-comparison/1', accepted_interval_s=[plans[0]['parent']['clock_s'],expected[0]],
                accepted_checkpoint=[row['checkpoint'] for row in receipts], step_s=[p['step_s'] for p in plans],
                transport_substeps=[[step['transport']['substeps'] for step in r['steps']] for r in receipts],
                inlet_volume_m3=doses, pressure_bath_solvent_H2O=bath, limits=timestep.ERROR_LIMITS,
                error=metrics, passes=timestep.utilization(metrics,timestep.ERROR_LIMITS)<=1.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    solving = subcommands.add_parser('run')
    solving.add_argument('package', type=Path)
    solving.add_argument('workspace', type=Path)
    stages = solving.add_mutually_exclusive_group(required=True)
    stages.add_argument('--duration-s', type=float)
    stages.add_argument('--stages', type=Path)
    solving.add_argument('--acceptance-mode', choices=timestep.ACCEPTANCE_MODES, default=timestep.RESEARCH,
                         help='Research exploration (default, no time-discretisation gate) or precision verification')
    solving.add_argument('--coupling-strategy', choices=('strict_iterative', 'sequential_snia'),
                         default='strict_iterative',
                         help='Strict iterative coupling (default) or sequential non-iterative (SNIA) operator split')
    solving.add_argument('--transport-advance-fraction', type=float,
                         help='Maximum initial-pore-water displacement per implicit transport substep (default 0.05)')
    solving.add_argument('--transport-minimum-substeps', type=int,
                         help='Minimum implicit transport substeps per coupling step (default 2)')
    solving.add_argument('--transport-maximum-substeps', type=int,
                         help='Maximum implicit transport substeps per coupling step (default 64)')
    solving.add_argument('--growth-factor', type=float, help='Coupling-step growth factor (default 2)')
    solving.add_argument('--growth-after-accepted', type=int,
                         help='Accepted steps required before a growth (default 2)')
    solving.add_argument('--rejection-factor', type=float, help='Coupling-step shrink factor after a failure (default 0.5)')
    solving.add_argument('--blocked-retry-factor', type=float,
                         help='Failed-size retry cooldown in accepted step durations (default 20)')
    solving.add_argument('--maximum-rejections', type=int,
                         help='Attempts allowed at one accepted clock before the plan stops (default 4)')
    solving.add_argument('--initial-step-s', type=float, default=.8)
    solving.add_argument('--min-step-s', type=float, default=.1)
    solving.add_argument('--max-step-s', type=float, required=True)
    solving.add_argument('--transport-limit-s', type=float,
                         help='Maximum physical duration of one implicit transport substep '
                              '(default: the mode transport policy)')
    solving.add_argument('--stop-after-accepted', type=int)
    solving.add_argument('--from-accepted', type=Path, help='Start at the native endpoint of a completed adaptive plan')
    solving.add_argument('--target-inlet-m3-s', type=float,
                         help='Override the prescribed Darcy inlet discharge of the static package')
    solving.add_argument('--match-transport-nodes', action='store_true',
                         help='Use the same transport substep nodes for a full step and its embedded comparison')
    solving.add_argument('--retain-stage-endpoints', action='store_true',
                         help='Archive a milestone state when an accepted step lands on a stage boundary')
    publishing = subcommands.add_parser('export')
    publishing.add_argument('workspace', type=Path)
    publishing.add_argument('destination', type=Path)
    reopening = subcommands.add_parser('verify-native', help='Read back a completed adaptive head on fresh ranks')
    reopening.add_argument('workspace', type=Path)
    reopening.add_argument('receipt', type=Path)
    comparing = subcommands.add_parser('compare')
    comparing.add_argument('reference', type=Path)
    comparing.add_argument('candidate', type=Path)
    comparing.add_argument('receipt', type=Path)
    arguments = parser.parse_args()
    if arguments.command == 'export':
        export(arguments.workspace.resolve(), arguments.destination.resolve())
    elif arguments.command == 'verify-native':
        with _path_lock(ROOT/'research/projects/v250_native_compute', wait_for_slot=True):
            cores = sorted(os.sched_getaffinity(0))[:30]
            if len(cores) != 30:
                parser.error('Native readback requires thirty assigned CPU cores')
            os.sched_setaffinity(0, cores)
            verify_recovery(arguments.workspace.resolve(), arguments.receipt.resolve())
    elif arguments.command == 'compare':
        result = compare(arguments.reference.resolve(), arguments.candidate.resolve())
        _write_json(arguments.receipt.resolve(),result)
        print(json.dumps(result,indent=2))
    else:
        package, workspace = arguments.package.resolve(), arguments.workspace.resolve()
        allowed_roots=(ROOT/'ctpro_projects/runtime',ROOT/'research'/'_runtime')
        if not any(workspace.is_relative_to(root) for root in allowed_roots):
            parser.error('Adaptive active states belong under a registered runtime root on ext4')
        if arguments.stop_after_accepted is not None and arguments.stop_after_accepted < 1:
            parser.error('A pause needs at least one accepted step')
        acceptance = timestep.acceptance(arguments.acceptance_mode)
        transport_limit = (arguments.transport_limit_s if arguments.transport_limit_s is not None
                           else acceptance['transport'].get('maximum_substep_s', 0.2))
        limits = dict(initial_s=arguments.initial_step_s, minimum_s=arguments.min_step_s,
                      maximum_s=arguments.max_step_s, transport_limit_s=transport_limit)
        stages = None if arguments.stages is None else json.loads(arguments.stages.read_bytes())
        overrides = {}
        for key, value in (('advance_fraction', arguments.transport_advance_fraction),
                           ('minimum_substeps', arguments.transport_minimum_substeps),
                           ('maximum_substeps', arguments.transport_maximum_substeps),
                           ('growth_factor', arguments.growth_factor),
                           ('growth_after_accepted', arguments.growth_after_accepted),
                           ('rejection_factor', arguments.rejection_factor),
                           ('blocked_retry_factor', arguments.blocked_retry_factor),
                           ('maximum_rejections', arguments.maximum_rejections)):
            if value is not None:
                overrides[key] = value
        preceding = arguments.from_accepted.resolve() if arguments.from_accepted else None
        if preceding == workspace:
            parser.error('A successor requires its own adaptive plan directory')
        data, origin, plan = configure(package, stages, arguments.duration_s, limits, preceding=preceding,
                                      match_transport_nodes=arguments.match_transport_nodes,
                                      acceptance_mode=arguments.acceptance_mode,
                                      coupling_strategy=arguments.coupling_strategy,
                                      target_inlet_m3_s=arguments.target_inlet_m3_s,
                                      step_overrides=overrides,
                                      retain_stage_endpoints=arguments.retain_stage_endpoints)
        workspace.mkdir(parents=True, exist_ok=True)
        with _path_lock(ROOT/'research/projects/v250_native_compute', wait_for_slot=True):
            cores = sorted(os.sched_getaffinity(0))[:30]
            if len(cores) != 30:
                raise ValueError('The adaptive native engine requires thirty assigned CPU cores')
            os.sched_setaffinity(0, cores)
            run(data, origin, plan, workspace, stop_after=arguments.stop_after_accepted)
