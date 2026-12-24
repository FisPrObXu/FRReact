"""Configured native G1 experiments with stage checkpoints and independent audits."""
from functools import lru_cache
from datetime import datetime, timezone
import gzip
import json
import math
import os
import re
import stat
from pathlib import Path
from geochemistry.v250 import charge_policy, g1_checkpoint
from project_results.locations import recorded_path
import subprocess
from time import perf_counter

import numpy as np

from project_results.store import _path_lock, _write_json, sha256_file
from project_results.workflow import local_file

from . import coarse_feedback, g1_archive, g1_fields, g1_gas_properties, g1_regional_archive, g1_source_receipt, implicit_transport, project_pipeline, rock_sr, supply_time

SCENARIO = 'v250_g1_event_experiment'
SDIRK2_ARCHIVE = 'v250_g1_d0_sdirk2_archive'
CHECKPOINT_SCENARIOS = (SCENARIO, SDIRK2_ARCHIVE)
TEMPLATE = 'v250_g1_event_template'
ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT.parent/'research/reports/flow_v2_5/20261129_55R_geochemical_preconditioning'
REFERENCE_GRIDS = (CASE/'a0b_B_supply_audited_01', CASE/'a0b_50cubed_B_rq_01')
A0_E = CASE/'corrected_55R_RQ_B_hold_MIX1_03'
R4_CASE = CASE.with_name('20261201_55R_brothers_phase_system')
R4_MODE = 'A0-B · R4-E19'
R4_WINDOW = R4_CASE/'r4_b_003pv_one_verified'
R4_SEALED_CAMPAIGN = R4_CASE/'r4_d0_to_495y'
A0_P = {25:CASE/'a0_p_screen_01',50:CASE/'a0_p_screen_50_01'}
EVENTS = ('B_supply','sealed_hold','MIX1_supply','A_supply','MIX2_supply','extended')
RAW_SCALAR_READERS = ('geochemistry/v200/aqueous_preparation.py','geochemistry/v250/g1_native_equilibrium.py')
RAW_BATCH_READER = 'geochemistry/v250/g1_native_batch.py'
CONFIG_KEYS = {'grid','event','dose_pv','duration_s','splits','transport_steps','checkpoint_mode',
               'rock_sr_ug_g','restart_run','a0_mode','continue_b','continue_from_checkpoint','adaptive','advective_thermal_onset','hydraulic_feedback','inlet_labels','target_q_m3_s','target_dp_Pa','open_charge_budget','numerical_policy','step_durations_s'}


def archive_case(row):
    return R4_CASE if row['parameters']['event_settings'].get('a0_mode')==R4_MODE else CASE


def registered_grids(project):
    grids={}
    for folder in REFERENCE_GRIDS:
        receipt=folder/'configuration.json'
        if receipt.is_file():
            cfg=read_json(receipt)
            if cfg['geometry']==project:
                grids[cfg['transport_shape'][0]]=folder
    return grids


def registered_boundary(config):
    owners=[(recorded_path(path),digest) for path,digest in config['data_sha256'].items()
            if Path(path).name in ('candidate_configuration.json','r4_candidate_configuration.json')]
    if len(owners)!=1 or sha256_file(owners[0][0])!=owners[0][1]:
        raise ValueError('水力材料与边界配置未通过来源核验')
    hydro=read_json(owners[0][0])['hydraulics']
    return dict(inlet=hydro['axis']+'-',outlet=hydro['axis']+'+',sides=hydro['boundary'])


def catalogue(project):
    presets=registered_grids(project)
    grids=sorted(presets)
    reference=read_json(R4_WINDOW/'configuration.json') if (R4_WINDOW/'configuration.json').is_file() else {}
    r4=reference.get('geometry')==project
    modes={str(grid): ['A0-B','A0-P']+(['A0-E'] if grid==25 else []) for grid in grids}
    if r4 and '25' in modes and (R4_WINDOW.with_name(R4_WINDOW.name+'_audit')/'audit.json').is_file():
        modes['25'].append(R4_MODE)
    from geochemistry.v200.aqueous_preparation import raw_state
    feeds=CASE/'observed_feed_02'
    recipes={key:raw_state((feeds/g1_source_receipt.FEED_FILES[key]).read_text())['temp']
             for key in g1_source_receipt.FEED_EVENTS.values()} if grids else {}
    boundary=registered_boundary(reference if r4 else read_json(presets[grids[0]]/'configuration.json')) if grids else {}
    return dict(grids=grids,events=EVENTS,supply_recipes=recipes,supply_boundary=boundary,
                default_rock_sr_ug_g=(reference.get('rock_sr_tracer') or {}).get('reference_ug_g') if r4 else None,regional_models=g1_regional_archive.metadata(CASE,project,r4_case=R4_CASE),
                initial_modes=modes,sealed_campaign_available=(
                    r4 and (R4_SEALED_CAMPAIGN/'campaign.json').is_file()))


def read_json(path):
    return json.loads(path.read_bytes())


def sealed_campaign_status(project):
    """Read the published D0 clocks without opening or re-auditing a native checkpoint."""
    path = R4_SEALED_CAMPAIGN/'campaign.json'
    if not path.is_file() or not (R4_WINDOW/'configuration.json').is_file() or read_json(R4_WINDOW/'configuration.json')['geometry']!=project:
        return None
    campaign = read_json(path)
    accepted = campaign.get('latest_solver_accepted')
    verified = campaign.get('latest_independent')
    target = positive(campaign['requested_sealed_seconds'],'封闭目标历时')
    if not accepted or not verified:
        return dict(status=campaign['status'],target_sealed_s=target,
                    solver_accepted_sealed_s=None,independently_audited_sealed_s=None)
    b_endpoint = verified['physical_s']-verified['sealed_s']
    accepted_time = accepted['endpoint_s']
    halted = (R4_SEALED_CAMPAIGN/'audit_stop.json').is_file()
    active = campaign.get('active_segment')
    if active and campaign['status']=='RUNNING' and not halted:
        try:
            folder = recorded_path(active['path']).resolve()
            cfg = read_json(local_file(R4_SEALED_CAMPAIGN,folder/'configuration.json'))
            doc = read_json(local_file(R4_SEALED_CAMPAIGN,folder/'result.json'))
            last = next((row for row in reversed(doc['records'])
                         if row['status']=='REFINEMENT_ACCEPTED'), None)
            if (last and cfg['geological_anchor_s']==accepted_time
                    and cfg['sample']==project and cfg['phase_profile']=='brothers_r4_e19'
                    and cfg['representation']=='D0' and cfg['full_grid']
                    and last['accepted_end_s']==doc['accepted_local_sealed_seconds']):
                step = last['trajectories'][-1]
                local_file(folder,step['native'])
                local_file(folder,step['ledger'])
                accepted_time += last['accepted_end_s']
        except (OSError,ValueError,KeyError,TypeError,IndexError):
            # A new batch may be starting or publishing its result. The completed
            # batch receipt still provides a usable solver-accepted clock.
            pass
    audited_s = verified['sealed_s']
    accepted_s = accepted_time-b_endpoint
    clock_roundoff = 4*max(math.ulp(target), math.ulp(accepted_time), math.ulp(verified['physical_s']))
    if (audited_s < 0. or audited_s-accepted_s > clock_roundoff
            or accepted_s-target > clock_roundoff):
        raise ValueError('已发布的封闭物理时钟不一致')
    audited_s = min(audited_s,target)
    accepted_s = min(max(accepted_s,audited_s),target)
    return dict(status=campaign['status'],target_sealed_s=target,
                solver_accepted_sealed_s=accepted_s,independently_audited_sealed_s=audited_s,
                audit_stop=halted)


def checked_int(value, label, choices):
    if type(value) is not int or value not in choices:
        raise ValueError(f'{label}须为受支持的整数')
    return value


def positive(value, label):
    if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label}须为正有限值')
    return float(value)


@lru_cache(maxsize=4)
def screen_capacity(path, receipt_sha, cells):
    receipt = read_json(local_file(path,'domain_receipt.json'))
    if receipt['stages_accepted']!=[cells] or receipt['cells_missing_full_path']:
        raise ValueError('A0 初态仍含未验收反应格')
    count,total = 0,0.
    for shard in receipt['ranks']:
        member = local_file(path,shard['archive'])
        if sha256_file(member)!=shard['sha256']:
            raise ValueError('A0 原生分片指纹已变化')
        with gzip.open(member,'rt',encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['cell']!=count or row['accepted_stages']<1:
                    raise ValueError('A0 原生分片覆盖或状态不同')
                count += 1
                total += float(row['history'][0]['liquid_volume_m3'])
    if count!=cells or total<=0.:
        raise ValueError('A0 液容不完整')
    return total


def preview(db, project, settings, *, launcher, runtime, python, root):
    if not isinstance(settings,dict) or set(settings)-CONFIG_KEYS:
        raise ValueError('事件配置含有未识别的字段')
    if runtime is None or not launcher:
        raise ValueError('原生事件需要已登记的 PhreeqcRM 和 MPI')
    project_root = db.project_dir(project)
    grids = registered_grids(project)
    grid = checked_int(settings['grid'],'化学网格',grids)
    modes = catalogue(project)['initial_modes'][str(grid)]
    a0_mode = settings.get('a0_mode','A0-B')
    if a0_mode not in modes:
        raise ValueError('该网格缺少选定的 A0 初态')
    r4 = a0_mode==R4_MODE
    if r4:
        anchor = R4_WINDOW
        cfg_path = local_file(R4_CASE,anchor/'configuration.json')
        pilot = read_json(local_file(R4_CASE,anchor.with_name(anchor.name+'_audit')/'audit.json'))
        cfg = read_json(cfg_path)
        if (cfg['phase_profile']!='brothers_r4_e19'
                or pilot['configuration_sha256']!=g1_checkpoint.digest(cfg_path)
                or pilot['source_sha256']!=g1_checkpoint.digest(local_file(anchor,'result.json'))
                or pilot['execution_status']!='COMPLETE'):
            raise ValueError('R4-E19 初态缺少相容的全域原生检查证据')
    else:
        anchor = A0_E if a0_mode=='A0-E' else grids[grid]
        cfg_path = local_file(CASE,anchor/'configuration.json')
        cfg = read_json(local_file(CASE,grids[grid]/'configuration.json'))|read_json(cfg_path)
    if cfg['geometry']!=project or cfg['transport_shape']!=[grid]*3:
        raise ValueError('冻结初态与项目化学网格不相容')
    overlay,_,db_sha,gas_sha = g1_gas_properties.pr_overlay()
    overlay_sha = g1_gas_properties.fingerprint(overlay)
    g1_gas_properties.require_compatible(cfg,overlay_sha)
    native = read_json(local_file(runtime,'runtime_manifest.json'))
    if (db_sha!=cfg['database_sha256'] or gas_sha!=cfg['gas_properties_sha256']
            or native['files'][native['extension']]!=cfg['engine_sha256']):
        raise ValueError('Thermoddem、气相物性或原生运行时已变化')
    for name, digest in cfg['data_sha256'].items():
        path = recorded_path(name)
        owner = project_root if path.resolve().is_relative_to(project_root.resolve()) else CASE.parent
        if g1_checkpoint.digest(local_file(owner,path))!=digest:
            raise ValueError(f'冻结初态输入已变化：{path.name}')
    event = settings['event']
    if event not in EVENTS:
        raise ValueError('请选择受支持的冻结流体事件')
    legacy_b=settings.get('continue_b',False)
    chain=settings.get('continue_from_checkpoint',False)
    if type(legacy_b) is not bool or type(chain) is not bool or (legacy_b and event!='B_supply'):
        raise ValueError('检查点继续方式与事件不相容')
    extend=legacy_b or chain
    if (event=='sealed_hold' and not extend) or (extend and (
            event not in g1_source_receipt.CONTINUATION_EVENTS or not settings.get('restart_run'))):
        raise ValueError('选择相容的已审核原生检查点继续事件')
    sealed=event=='sealed_hold'
    hydraulic_feedback=settings.get('hydraulic_feedback')
    if hydraulic_feedback is not None and (
            hydraulic_feedback not in (coarse_feedback.FIXED_DISCHARGE,'coarse-fixed-pressure') or (not extend and not r4) or sealed):
        raise ValueError('粗格水力重解用于从已审核检查点继续供液')
    adaptive=settings.get('adaptive')
    if adaptive is not None and (not sealed or not isinstance(adaptive,dict)
            or set(adaptive)!={'start_s','min_s','max_s'}):
        raise ValueError('自适应时钟适用于有检查点的物理封闭阶段')
    initial_splits=range(1,65) if r4 and hydraulic_feedback else (1,2,4,8) if r4 else (1,2,4)
    splits = checked_int(settings.get('splits',1),'耦合段数',range(1,65) if extend else initial_splits)
    steps = implicit_transport.normalize(settings.get('transport_steps',4))
    dose, duration = settings.get('dose_pv'), settings.get('duration_s')
    if (dose is None)==(duration is None) or (sealed and dose is not None):
        raise ValueError('请输入剂量或历时之一，封闭期间须用秒指定历时')
    q = cfg['initial_boundary_q_m3_s']
    if 'target_q_m3_s' in settings:
        if sealed or hydraulic_feedback=='coarse-fixed-pressure':
            raise ValueError('固定总流量须用于开放流量边界')
        q = positive(settings['target_q_m3_s'],'入口总流量')
    if (hydraulic_feedback=='coarse-fixed-pressure') != ('target_dp_Pa' in settings):
        raise ValueError('固定压差须同时设置水力重解和正压差')
    if hydraulic_feedback=='coarse-fixed-pressure' and dose is not None:
        raise ValueError('变流量阶段须按物理时间结束')
    source_root = R4_CASE if r4 else CASE
    sources = [local_file(source_root,recorded_path(p)/'domain_receipt.json').parent
               for p in cfg['initial_screen_sources']]
    if a0_mode=='A0-P':
        sources = [A0_P[grid]]
    if not sources:
        raise ValueError('该化学网格缺少 A0 初态')
    source_hashes = {}
    asset_paths = [cfg['grid_path'],cfg['access_path']]+[p for p in cfg['data_sha256']
                  if Path(p).name in ('candidate_configuration.json','r4_candidate_configuration.json')]
    r4_audit_path = None
    if r4:
        r4_audit_path = local_file(R4_CASE,sources[0]/'independent_audit.json')
        a0_proof = read_json(r4_audit_path)
        if (len(sources)!=1 or a0_proof['status']!='INDEPENDENT_A0_ACCEPTED' or a0_proof['phase_system']!='R4'
                or a0_proof['configuration_sha256']!=g1_checkpoint.digest(sources[0]/'configuration.json')
                or a0_proof['domain_receipt_sha256']!=g1_checkpoint.digest(sources[0]/'domain_receipt.json')
                or a0_proof['cells']!=grid**3):
            raise ValueError('R4-E19 初态缺少匹配的独立库存和孔容审计')
    for source in sources:
        receipt = local_file(source,'domain_receipt.json')
        state = local_file(source,'configuration.json')
        screen = read_json(state)
        g1_gas_properties.require_compatible(screen,overlay_sha)
        if any(screen['input_hashes'].get(p)!=cfg['data_sha256'][p] for p in asset_paths):
            raise ValueError('A0 初态与冻结网格、可达库存或项目不同')
        source_hashes[source.name] = [g1_checkpoint.digest(state),g1_checkpoint.digest(receipt)]
    capacity = (screen_capacity(sources[0],source_hashes[sources[0].name][1],grid**3)
                if a0_mode=='A0-P' else cfg['initial_liquid_capacity_m3'])
    clock_setting = {}
    if dose is not None:
        dose = positive(dose,'PV 剂量')
        duration = dose*capacity/q
        clock_setting['dose_pv'] = dose
        clock_opts = ['--dose-PV',str(dose)]
    else:
        duration = positive(duration,'历时')
        dose = 0. if sealed else duration*q/capacity
        clock_setting['duration_s'] = duration
        clock_opts = ['--supply-duration-s',str(duration)]
    sr = settings.get('rock_sr_ug_g',(cfg.get('rock_sr_tracer') or {}).get('reference_ug_g') if r4 else None)
    if sr is not None:
        sr = positive(sr,'全岩 Sr 参考含量')
        if a0_mode=='A0-E':
            raise ValueError('被动岩石 Sr 需要保存原岩活性长石的 A0-P 或 A0-B')
    # Check only immutable launch inputs. The worker rechecks before starting MPI.
    entrypoints = g1_source_receipt.entrypoint_dir(root)
    driver = local_file(entrypoints,g1_source_receipt.DRIVER)
    auditor = local_file(entrypoints,g1_source_receipt.AUDITOR)
    driver_opts = ['--grid',str(recorded_path(cfg['grid_path'])),'--access',str(recorded_path(cfg['access_path'])),
                   '--initial-screen',str(sources[0]),'--substeps',str(steps),'--flow-mode','candidate-rq',
                   '--temperature-mode','frozen-feed']
    if hydraulic_feedback is not None:
        driver_opts += ['--hydraulic-feedback',hydraulic_feedback]
    if r4:
        driver_opts += ['--candidate-configuration',str(R4_CASE/'r4_candidate_configuration.json')]
    for entry in sources[1:]:
        driver_opts += ['--initial-retry',str(entry)]
    if not extend:
        driver_opts += [*clock_opts,'--event-splits',str(splits)]
    if event=='extended':
        driver_opts += ['--event-schedule','extended','--stage-limit','7']
    elif not sealed:
        driver_opts += ['--single-event',event]
    if sr is not None:
        driver_opts += ['--rock-sr-ug-g',str(sr)]
    clean = dict(grid=grid,event=event,splits=splits,transport_steps=steps,**clock_setting)
    if 'inlet_labels' in settings:
        if type(settings['inlet_labels']) is not bool:
            raise ValueError('入口示踪开关须为布尔值')
        clean['inlet_labels']=settings['inlet_labels']
        if clean['inlet_labels']:
            driver_opts.append('--inlet-labels')
    for key,flag in (('target_q_m3_s','--target-q'),('target_dp_Pa','--target-dp')):
        if key in settings:
            clean[key]=positive(settings[key],key)
            driver_opts.extend((flag,str(clean[key])))
    if hydraulic_feedback is not None:
        clean['hydraulic_feedback'] = hydraulic_feedback
    if sr is not None:
        clean['rock_sr_ug_g'] = sr
    if a0_mode!='A0-B':
        clean['a0_mode'] = a0_mode
    if legacy_b:
        clean['continue_b'] = True
    if chain:
        clean['continue_from_checkpoint'] = True
    if 'advective_thermal_onset' in settings:
        if (settings['advective_thermal_onset'] is not True or event!='MIX1_supply'
                or not chain or duration>2.):
            raise ValueError('绝热供液起步只适用于已审核检查点后的 2 秒内 MIX1 研究')
        clean['advective_thermal_onset']=True
        driver_opts.append('--advective-thermal-onset')
    numerical_policy=settings.get('numerical_policy')
    if numerical_policy is None and r4 and not adaptive and (extend or not settings.get('restart_run')):
        numerical_policy=charge_policy.VERSION
    if numerical_policy is not None:
        if numerical_policy!=charge_policy.VERSION:
            raise ValueError('Unknown numerical policy version')
        clean['numerical_policy']=numerical_policy
        driver_opts+=['--numerical-policy',numerical_policy]
    mode=settings.get('checkpoint_mode', g1_checkpoint.MODE if numerical_policy and (extend or not settings.get('restart_run')) else None)
    timed_checkpoint = (mode == g1_checkpoint.MODE and 'duration_s' in clock_setting
                        and event in g1_source_receipt.CONTINUATION_EVENTS and not adaptive)
    if not timed_checkpoint:
        if extend and dose/splits>.125000000001:
            raise ValueError('旧代表窗口的追加剂量每段须在 0.125 PV 范围内')
        if not extend and dose>.2 and not ((hydraulic_feedback or settings.get('inlet_labels')) and dose/splits<=.125000000001):
            raise ValueError('旧代表窗口接受 0–0.2 PV 单次供液')
    if 'step_durations_s' in settings:
        if not timed_checkpoint:
            raise ValueError('显式耦合步长表需要带原生检查点的定时事件')
        intervals=supply_time.explicit_intervals(settings['step_durations_s'],duration,splits)
        clean['step_durations_s']=intervals
        driver_opts.extend(('--step-durations-s',json.dumps(intervals,separators=(',',':'))))
    if mode is not None:
        if mode!=g1_checkpoint.MODE:
            raise ValueError('未知的检查点接续方式')
        clean['checkpoint_mode']=mode
        driver_opts.append('--framework-checkpoint')
    if 'open_charge_budget' in settings:
        if settings['open_charge_budget'] is not True or (not numerical_policy and (not chain or sealed)):
            raise ValueError('开放段电荷恢复须使用已审核父态')
        clean['open_charge_budget']=True
        driver_opts.append('--open-charge-budget')
    if adaptive is not None:
        times={k:positive(adaptive[k],k) for k in ('start_s','min_s','max_s')}
        if not times['min_s']<=times['start_s']<=times['max_s']<=duration or splits!=1 or steps<4 or steps%2:
            raise ValueError('自适应要求有序的时间上下限、单段及至少 4 个偶数输运步')
        clean['adaptive']=times
        driver_opts += ['--adaptive-start-s',str(times['start_s']),'--adaptive-min-s',str(times['min_s']),
                        '--adaptive-max-s',str(times['max_s'])]
    restart_identity = None
    archived_resume = False
    inherited_audit = None
    if restart_run := settings.get('restart_run'):
        row = db.read_manifest(project,restart_run)
        if (row['scenario_id'] not in CHECKPOINT_SCENARIOS or row['status'] in ('QUEUED','RUNNING')
                or (row['scenario_id']==SDIRK2_ARCHIVE and not extend)):
            raise ValueError('请选择相容的已停止原生事件任务或已审计封闭检查点')
        previous = dict(row['parameters']['event_settings'])
        previous.pop('restart_run',None)
        if not extend and previous!=clean:
            raise ValueError('恢复要求同一事件设置')
        external = g1_archive.anchor(archive_case(row),row)
        parent = external[0] if external else db.run_dir(project,restart_run)/'fields/g1_native'
        result = local_file(parent,'result.json')
        cfg_path_parent = local_file(parent,'configuration.json')
        native_record = read_json(result)
        accepted = [s for s in native_record['stages'] if s['state']=='ACCEPTED']
        if not accepted:
            raise ValueError('父任务没有可用的检查点')
        stage = accepted[-1]['stage']
        complete = native_record.get('execution_status')=='COMPLETE'
        if not extend and complete:
            raise ValueError('已完成任务请选择从已审核末态继续事件')
        driver_opts += ['--restart',str(parent),'--from-stage',stage]
        restart_identity = dict(run=restart_run,stage=stage,result_sha256=g1_checkpoint.digest(result),
                                configuration_sha256=g1_checkpoint.digest(cfg_path_parent))
        if not extend:
            archived_resume = True
            previous_config = read_json(cfg_path_parent)
            archived = g1_source_receipt.verify(parent,previous_config['source_snapshot_sha256'],root,CASE)
            driver = archived[g1_source_receipt.DRIVER]
            auditor = archived[g1_source_receipt.AUDITOR]
            if mode:
                driver_opts+=['--parent-hashes',restart_identity['configuration_sha256'],restart_identity['result_sha256']]
        if extend:
            before=g1_source_receipt.event_kind(accepted[-1].get('base_stage',stage))
            admission=row.get('scientific_validation')
            if (admission not in ((g1_checkpoint.ACCEPTED,g1_checkpoint.HISTORICAL) if mode else (g1_checkpoint.HISTORICAL,))
                    or before is None or (legacy_b and before!='B_supply')
                    or any(previous.get(k)!=clean.get(k) for k in ('grid','a0_mode','rock_sr_ug_g'))):
                raise ValueError('接续须沿用相邻已接受末态的 A0、网格和 Sr 设置')
            driver_opts += ['--continue-event',event,'--extension-seconds',str(duration),
                            '--extension-splits',str(splits)]
            if admission==g1_checkpoint.HISTORICAL:
                proof = external[1] if external else local_file(parent.parent/'g1_audit','audit.json')
                ledger = read_json(proof)
                if (ledger['source_sha256']!=restart_identity['result_sha256']
                        or ledger['configuration_sha256']!=restart_identity['configuration_sha256']
                        or ledger['verified_stages'][-1]['stage']!=stage):
                    raise ValueError('历史接续点与原始登记不符')
                restart_identity['audit_sha256'] = g1_checkpoint.digest(proof)
                if not external:
                    registered={a['path']:a['sha256'] for a in row['artifacts']}
                    if registered.get('fields/g1_audit/audit.json')!=restart_identity['audit_sha256']:
                        raise ValueError('历史接续点的已登记收支发生变化')
                inherited_audit = proof
                driver_opts += ['--continuation-audit',str(proof)]
            else:
                registered={a['path']:a['sha256'] for a in row['artifacts']}
                if (registered.get('fields/g1_native/result.json')!=restart_identity['result_sha256'] or
                        registered.get('fields/g1_native/configuration.json')!=restart_identity['configuration_sha256']):
                    raise ValueError('接续的原生状态与保存时的登记不符')
                g1_checkpoint.stages(native_record)
            if mode:
                driver_opts+=['--parent-hashes',restart_identity['configuration_sha256'],restart_identity['result_sha256']]
            if sealed and not numerical_policy:
                driver_opts.append('--sealed-charge-budget')
        clean['restart_run'] = restart_run
    if not archived_resume:
        driver_opts += ['--geometry-reference',str(cfg_path)]
    plan = dict(schema='frlbm.g1-event-configuration/1',project=project,settings=clean,
                start=a0_mode if restart_identity is None else restart_identity['stage'],
                initial_state=a0_mode,source_hashes=source_hashes,
                cells=grid**3,mpi_ranks=30,nominal_pv=dose,supply_duration_s=duration,
                modeled_duration_s=duration*(7 if event=='extended' else 1),
                imposed_discharge_m3_s=0. if sealed else q,rock_sr_mode=rock_sr.MODEL if sr is not None else None,
                sealed_method='split-physical-time' if sealed or event=='extended' else None,
                workflow_status='RESEARCH_WINDOW',restart=restart_identity,
                element_audit_policy='archive_default' if archived_resume and not numerical_policy else 'recorded_stage_balance',
                sha256=dict(anchor=g1_checkpoint.digest(cfg_path),driver=g1_checkpoint.digest(driver),
                    auditor=g1_checkpoint.digest(auditor),database=db_sha,gas_overlay=overlay_sha,
                    rock_sr=g1_checkpoint.digest(Path(rock_sr.__file__)) if sr is not None else None))
    if numerical_policy:
        plan['numerical_policy']=charge_policy.POLICY
        plan['native_controls']={k:dict(zip(charge_policy.KNOB_NAMES,v,strict=True)) for k,v in charge_policy.MODES.items()}
        plan['sha256']['attempt_controller']={n:g1_checkpoint.digest(Path(__file__).with_name(n)) for n in ('g1_events.py','supply_schedule.py','supply_recovery.py')}
        plan['sha256']['numerical_policy']=g1_checkpoint.digest(Path(charge_policy.__file__))
    if mode:
        plan['checkpoint_mode']=mode
        plan['sha256']['checkpoint_writer']=g1_checkpoint.digest(Path(g1_checkpoint.__file__))
        plan['sha256']['raw_readback']={member:g1_checkpoint.digest(root/member)
                                       for member in (*RAW_SCALAR_READERS,RAW_BATCH_READER)}
    if clean.get('inlet_labels'):
        from . import inlet_sources
        plan['sha256']['inlet_sources'] = g1_checkpoint.digest(Path(inlet_sources.__file__))
    if r4:
        plan['sha256']['r4_a0_audit'] = g1_checkpoint.digest(r4_audit_path)
        plan['phase_profile'] = cfg['phase_profile']
    if extend and not sealed:
        feed=g1_source_receipt.FEED_EVENTS[event]
        feed_path=local_file(CASE/'observed_feed_02',g1_source_receipt.FEED_FILES[feed])
        plan['sha256']['continuation_feed']=g1_checkpoint.digest(feed_path)
    if hydraulic_feedback is not None:
        plan['sha256']['hydraulic_feedback'] = {
            p.name: g1_checkpoint.digest(p) for p in coarse_feedback.code_paths()}
    plan['submission_identity'] = project_pipeline.identity(plan)
    options = dict(prefix=[str(launcher),'-n','30','--map-by','core',str(python),'-B',str(driver)],
                   suffix=driver_opts,pythonpath=os.pathsep.join(map(str,(root,root/'gui',runtime,g1_source_receipt.entrypoint_dir(root),CASE))),
                   auditor=auditor,inherited_audit=inherited_audit)
    return plan,options


ACTIVE_INDEX = 'frreact.g1-active-events/1'


def active_index_path(db, project):
    return db.project_dir(project)/'model/g1_active_events.json'


def read_active_index(db, project, path):
    try:
        document=read_json(path)
        if document['schema']==ACTIVE_INDEX and isinstance(document['runs'],dict):
            return document['runs']
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    runs={}
    for row in db.list_runs(project,verify_dependencies=False):
        if row['scenario_id']==SCENARIO and row['status'] in ('CREATED','RUNNING','QUEUED'):
            runs.setdefault(row['parameters']['event_identity'],row['run_id'])
    _write_json(path,dict(schema=ACTIVE_INDEX,runs=runs))
    return runs


def queue(db, project, settings, identity, **environment):
    started=perf_counter()
    plan,_ = preview(db,project,settings,**environment)
    return queue_validated(db,project,plan,identity,preview_s=perf_counter()-started)


def queue_validated(db, project, plan, identity, *, preview_s=0.):
    if identity!=plan['submission_identity']:
        raise ValueError('事件设置或冻结数据已变更，请重新预检')
    lookup=perf_counter()
    index=active_index_path(db,project)
    with _path_lock(index):
        runs=read_active_index(db,project,index)
        indexed=runs.get(identity)
        if indexed and not re.fullmatch(r'analysis_[0-9]{8}T[0-9]{12}',indexed):
            raise ValueError('活动原生事件索引包含非法任务编号')
        manifest=(db.results_root(project)/indexed/'run_manifest.json') if indexed else None
        saved=db.read_manifest(project,indexed) if manifest and manifest.is_file() else None
        if saved and (saved['scenario_id']!=SCENARIO or saved['parameters']['event_identity']!=identity):
            raise ValueError('活动原生事件索引与任务身份不符')
        if saved and saved['status'] in ('RUNNING','QUEUED'):
            return indexed,False
        measured=perf_counter()-lookup
        if saved and saved['status']=='CREATED':
            job=indexed
        else:
            # Reserve the locator first. A restart can finish a CREATED manifest
            # or allocate a fresh locator if creation never reached that manifest.
            job=datetime.now(timezone.utc).strftime('analysis_%Y%m%dT%H%M%S%f')
            runs[identity]=job
            _write_json(index,dict(schema=ACTIVE_INDEX,runs=runs))
            db.create_run(project,scenario_id=SCENARIO,title='E–G1 原生反应输运事件',
                solver_version='Thermoddem V1.10 / PhreeqcRM; MPI 30',parameters=dict(
                    event_settings=plan['settings'],event_identity=identity),status='CREATED',
                run_id=job,incremental_latest=True)
        db.save_diagnostic(project,job,'g1_event_plan.json',plan)
        db.update_run(project,job,status='QUEUED',submission_timing=dict(
            event_preview_wall_s=preview_s,active_lookup_wall_s=measured,
            result_registration_wall_s=perf_counter()-lookup-measured))
        return job,True


def remove_active_event(db, project, identity, job):
    path=active_index_path(db,project)
    if not path.is_file():
        return
    with _path_lock(path):
        runs=read_active_index(db,project,path)
        if runs.get(identity)==job:
            del runs[identity]
            _write_json(path,dict(schema=ACTIVE_INDEX,runs=runs))


def templates(db, project):
    return [dict(run=r['run_id'],title=r['title'],settings=r['parameters']['event_settings'])
            for r in db.list_runs(project,verify_dependencies=False)
            if r['scenario_id']==TEMPLATE and r['status']=='COMPLETED']


def save_template(db, project, title, settings, **environment):
    if not isinstance(title,str) or not title.strip() or len(title)>100:
        raise ValueError('模板名称须为 1–100 个字符')
    if settings.get('restart_run') or settings.get('continue_b') or settings.get('continue_from_checkpoint'):
        raise ValueError('模板由可重复的 A0 设置定义')
    plan,_ = preview(db,project,settings,**environment)
    job = db.create_run(project,scenario_id=TEMPLATE,title=title.strip(),parameters=dict(
        event_settings=plan['settings']),status='CREATED')['run_id']
    db.save_diagnostic(project,job,'g1_event_plan.json',plan)
    db.update_run(project,job,status='COMPLETED')
    return dict(run=job,title=title.strip(),settings=plan['settings'])


def status(db, project, job, *, summary=None):
    row = db.read_manifest(project,job)
    if row['scenario_id'] not in CHECKPOINT_SCENARIOS:
        raise ValueError('请选择原生事件任务')
    fields = db.run_dir(project,job)/'fields'
    external = g1_archive.anchor(archive_case(row),row)
    stages=[]
    if external:
        stages=external[2]['verified_stages']
        last=stages[-1]
        doc=dict(accepted_physical_time_s=last['end_s'],
                 stages=[dict(r,state='ACCEPTED') for r in stages])
    else:
        result = fields/'g1_native/result.json'
        doc=(dict(stages=summary['stages'],accepted_physical_time_s=summary['end_s'],
                  execution_status=summary['execution_status'],wall_s=summary['wall_s'],
                  active_error=summary['error']) if summary is not None and row['status']!='COMPLETED'
             else read_json(result) if result.is_file() else {})
        proof = fields/'g1_audit/audit.json'
        if row.get('scientific_validation')==g1_checkpoint.ACCEPTED and row['status']=='COMPLETED':
            stages=g1_checkpoint.stages(doc)
        elif proof.is_file() and row['status']=='COMPLETED':
            stages=read_json(proof)['verified_stages']
        last=stages[-1] if stages else {}
    return dict(run=job,status=row['status'],error=row.get('error'),
                completion_reason=row.get('event_completion_reason'),
                event_accepted_s=row.get('event_accepted_s'),
                event_requested_s=row.get('event_requested_s'),
                actual_water_rock=last.get('cumulative_actual_inlet_solvent_to_initial_dry_rock_kg_per_kg'),
                nominal_pv=last.get('cumulative_nominal_inlet_PV'),
                settings=row['parameters']['event_settings'],
                audited=row.get('scientific_validation')=='AUDITED_EVENT_WINDOW',
                recoverable=row['status']=='COMPLETED' and row.get('scientific_validation') in
                            (g1_checkpoint.HISTORICAL,g1_checkpoint.ACCEPTED),
                accepted_time_s=doc.get('accepted_physical_time_s'),execution_status=doc.get('execution_status'),
                native_wall_s=doc.get('wall_s'),active_error=doc.get('active_error'),
                history_stages=[{k:s.get(k) for k in ('stage','end_s','temperature_C','fluid')} for s in stages],
                stages=[{k:s.get(k) for k in ('stage','state','cells','wall_s')}
                        for s in doc.get('stages',())])


def volume(db, project, job, stage_name, field_name):
    fields,spacing,_=verified_volume(db,project,job,stage_name)
    return volume_payload(fields,spacing,field_name)


def verified_volume(db,project,job,stage_name):
    row = db.read_manifest(project,job)
    if row['scenario_id'] not in CHECKPOINT_SCENARIOS or row.get('scientific_validation') not in (
            g1_checkpoint.ACCEPTED,g1_checkpoint.HISTORICAL):
        raise ValueError('三维显示需要已保存的原生状态')
    run = db.run_dir(project,job)
    external = g1_archive.anchor(archive_case(row),row)
    if row.get('scientific_validation')==g1_checkpoint.ACCEPTED:
        from geochemistry.v200.simulation import registered_input
        from project_results.workflow import WorkflowRegistry
        reg=WorkflowRegistry(db,project)
        native=run/'fields/g1_native'
        _,config_file=registered_input(reg,job,'fields/g1_native/configuration.json')
        _,result_file=registered_input(reg,job,'fields/g1_native/result.json')
        configuration=read_json(config_file)
        chosen=next((r for r in read_json(result_file)['stages'] if r['state']=='ACCEPTED' and r['stage']==stage_name),None)
        if not chosen:
            raise ValueError('请选择已保存的格点状态')
        ref,path=registered_input(reg,job,'fields/g1_native/'+chosen['stage']+'.npz')
        if ref['sha256']!=chosen['framework_checkpoint']['field_sha256']:
            raise ValueError('空间场与检查点登记不符')
    elif external:
        native,configuration,chosen,path=g1_archive.locate(
            archive_case(row),external[0],external[2],stage_name,results_root=run.parent)
    else:
        native = run/'fields/g1_native'
        audit = run/'fields/g1_audit'
        proof=local_file(audit,'audit.json')
        relative=proof.relative_to(run).as_posix()
        entry=next((r for r in row.get('artifacts',()) if r['path']==relative),None)
        if entry is None or sha256_file(proof)!=entry['sha256']:
            raise ValueError('原生独立审计登记后已变化')
        ledger=read_json(proof)
        if (ledger['configuration_sha256']!=sha256_file(local_file(native,'configuration.json'))
                or ledger['source_sha256']!=sha256_file(local_file(native,'result.json'))):
            raise ValueError('原生事件身份登记后已变化')
        native,configuration,chosen,path=g1_archive.locate(
            archive_case(row),native,ledger,stage_name,results_root=run.parent)
    fields,spacing,_ = g1_fields.read_fields(native,chosen,path,configuration)
    return fields,spacing,configuration


def regional_volume(project,model,field_name):
    fields,spacing=g1_regional_archive.read(CASE,project,model,r4_case=R4_CASE)
    return volume_payload(fields,spacing,field_name)


def volume_payload(fields,spacing,field_name):
    key = field_name or 'pH'
    if key not in fields:
        raise ValueError('请选择有效的三维量')
    full = fields[key]
    stride = max(1,math.ceil((full.size/12000.)**(1./3.)))
    reduced = full[::stride,::stride,::stride]
    return dict(fields=list(fields),selected=key,shape=full.shape,
                step=stride,spacing_m=spacing,sampled_shape=reduced.shape,
                color_limits=np.percentile(full,[2,98]).tolist(),values=reduced.ravel().tolist())


class ChargeRejected(subprocess.CalledProcessError):
    """A charge rejection tied to this exact native result and audit inputs."""


def rejection_identity(native, plan, auditor, inherited, accepted):
    cfg=read_json(local_file(native,'configuration.json'))
    required=plan.get('numerical_policy')
    if required is not None:
        charge_policy.require_policy(required)
        if cfg.get('numerical_policy')!=required:
            raise ValueError('Conflicting native charge policy')
    snapshots=g1_source_receipt.verify(native,cfg['source_snapshot_sha256'],ROOT,CASE)
    if sha256_file(snapshots[g1_source_receipt.AUDITOR])!=sha256_file(auditor):
        raise ValueError('Conflicting rejection auditor')
    for stage in accepted:
        if len(stage['shards'])!=cfg['MPI_ranks'] or sum(b-a for a,b in (s['span'] for s in stage['shards']))!=stage['cells']:
            raise ValueError('Incomplete rejection checkpoint')
        assets=[stage['boundary_transport'].get('faces')]
        for shard in stage['shards']:
            assets.extend((shard,shard.get('rock_sr_tracer'),shard.get('inlet_sources')))
        for asset in filter(None,assets):
            if sha256_file(local_file(native,asset['archive']))!=asset['sha256']:
                raise ValueError('Incomplete or changed rejection shard')
    parent=cfg.get('restart')
    if parent:
        folder=recorded_path(parent['parent'])
        for filename,k in [('result.json','parent_result_sha256'),('configuration.json','parent_config_sha256')]:
            if sha256_file(local_file(folder,filename))!=parent[k]:
                raise ValueError('Changed rejection parent identity')
    return dict(plan=plan['submission_identity'],parent=plan['restart'],policy=required,
                source_sha256=sha256_file(native/'result.json'),configuration_sha256=sha256_file(native/'configuration.json'),
                auditor_sha256=sha256_file(auditor),dispatcher_sha256=sha256_file(g1_source_receipt.entrypoint_dir(ROOT)/g1_source_receipt.AUDITOR),parent_audit_sha256=sha256_file(inherited) if inherited else None)


def publish_native_window(db, project, job, run, plan, *, restoring=False):
    """Register already committed fields using the writer's digests. Rehash data only on recovery."""
    started=perf_counter()
    native=run/'fields/g1_native'
    config=read_json(local_file(native,'configuration.json'))
    raw=read_json(local_file(native,'result.json'))
    committed=g1_checkpoint.stages(raw)
    fingerprints=config['source_snapshot_sha256']
    if (config.get('checkpoint_mode')!=plan['checkpoint_mode'] or config.get('numerical_policy')!=plan.get('numerical_policy')
            or fingerprints.get(g1_source_receipt.DRIVER)!=plan['sha256']['driver']
            or fingerprints.get('geochemistry/v250/g1_checkpoint.py')!=plan['sha256']['checkpoint_writer']):
        raise ValueError('原生检查点与提交的计算模式或源码不符')
    readers=plan['sha256'].get('raw_readback')
    if readers is not None:
        used=(*RAW_SCALAR_READERS,RAW_BATCH_READER) if config.get('native_anchor_batch_size',1)>1 else RAW_SCALAR_READERS
        if any(fingerprints.get(member)!=readers[member] for member in used):
            raise ValueError('原生检查点与提交的 RAW 读回源码不符')
    if parent:=plan.get('restart'):
        restored=config['restart']
        if any(restored[k]!=parent[j] for k,j in (('stage','stage'),('parent_result_sha256','result_sha256'),
                                                   ('parent_config_sha256','configuration_sha256'))):
            raise ValueError('原生检查点与提交的父态不符')
    files=[db._describe_artifact(project,job,native/name,'diagnostic') for name in ('configuration.json','result.json')]
    scan_start=perf_counter()
    owner=native.resolve()
    run_root=run.resolve()
    with os.scandir(owner) as entries:
        members={entry.name:entry for entry in entries}
    scan_wall=perf_counter()-scan_start
    member_start=perf_counter()
    def register(name, digest, kind):
        if Path(name).name!=name or name not in members:
            raise ValueError(f'检查点成员不在原生结果目录中 {name}')
        entry=members[name]
        info=entry.stat(follow_symlinks=False)
        path=owner/name
        if not stat.S_ISREG(info.st_mode):
            path=local_file(owner,name)
            info=path.stat()
        if restoring and sha256_file(path)!=digest:
            raise ValueError(f'恢复时检查点成员校验失败 {name}')
        files.append(dict(path=path.relative_to(run_root).as_posix(),sha256=digest,size_bytes=info.st_size,kind=kind))
    for record,state in zip(raw['stages'][:len(committed)],committed,strict=True):
        cursor=0
        for shard in record['shards']:
            first,last=shard['span']
            if first!=cursor or last<=first:
                raise ValueError('检查点分片缺失或重复')
            cursor=last
            register(shard['archive'],shard['sha256'],'native_checkpoint')
            for key in ('inlet_sources','rock_sr_tracer'):
                if key in shard:
                    register(shard[key]['archive'],shard[key]['sha256'],'native_checkpoint')
        if cursor!=plan['cells'] or record['cells']!=cursor:
            raise ValueError('原生检查点覆盖范围不完整')
        if faces:=record['boundary_transport'].get('faces'):
            register(faces['archive'],faces['sha256'],'field')
        register(record['stage']+'.npz',state['field_sha256'],'field')
    reference=committed[0]['initial_minerals']
    if Path(reference['path']).parent==native:
        register('initial_minerals.npz',reference['sha256'],'field')
    member_wall=perf_counter()-member_start
    db._commit_artifacts(project,job,files,replace=False)
    db.save_diagnostic(project,job,'g1_publication_timing.json',dict(checkpoint_mode=g1_checkpoint.MODE,
        independent_audit_wall_s=0.,publication_export_hash_and_io_wall_s=perf_counter()-started,
        member_scan_wall_s=scan_wall,member_registration_wall_s=member_wall,
        members=len(files)))
    elapsed=committed[-1]['end_s']-committed[0]['start_s']
    db.update_run(project,job,status='COMPLETED',error=None,scientific_validation=g1_checkpoint.ACCEPTED,
        checkpoint_mode=g1_checkpoint.MODE, model_duration_s=raw['accepted_physical_time_s'],
        event_accepted_s=elapsed,event_requested_s=plan['modeled_duration_s'],
        event_completion_reason='REQUESTED_WINDOW_ACCEPTED' if raw['execution_status']=='COMPLETE' else 'ACCEPTED_PREFIX')


def publish_audited_window(db, project, job, run, plan, auditor, inherited, env, python):
    publish_start=perf_counter()
    audit_seconds=0.
    native=run/'fields/g1_native'
    audit=run/'fields/g1_audit'
    document = read_json(local_file(native,'result.json'))
    accepted = [s for s in document['stages'] if s['state']=='ACCEPTED']
    if not accepted or any(s['cells']!=plan['cells'] for s in accepted):
        raise ValueError('原生执行停止且没有可独立审核的阶段')
    requested_policy=plan.get('numerical_policy')
    if requested_policy:
        charge_policy.require_policy(requested_policy)
        cfg=read_json(local_file(native,'configuration.json'))
        if (cfg.get('numerical_policy')!=requested_policy or
                cfg.get('source_snapshot_sha256',{}).get('geochemistry/v250/charge_policy.py')!=plan['sha256']['numerical_policy']):
            raise ValueError('Native event used a different numerical policy')
    label_digest=plan['sha256'].get('inlet_sources')
    if label_digest:
        cfg=read_json(local_file(native,'configuration.json'))
        archived=local_file(native,'source_snapshot/inlet_sources.py')
        if cfg['inlet_sources']['helper_sha256']!=label_digest or sha256_file(archived)!=label_digest:
            raise ValueError('入口来源计算依赖与提交身份不一致')
    dispatcher=g1_source_receipt.entrypoint_dir(ROOT)/g1_source_receipt.AUDITOR
    audit_args = [str(python),'-B',str(dispatcher),str(native),str(audit)]
    if plan['element_audit_policy']=='recorded_stage_balance':
        audit_args.append('--recorded-stage-balance')
    if inherited:
        if sha256_file(inherited)!=plan['restart']['audit_sha256']:
            raise ValueError('提交后的检查点审计文件已变化')
        audit_args.extend(('--inherited-audit',str(inherited)))
    registered={r['path']:r for r in db.read_manifest(project,job).get('artifacts',[])}
    proof_key='fields/g1_audit/audit.json'
    if proof_key in registered:
        if sha256_file(local_file(audit,'audit.json'))!=registered[proof_key]['sha256']:
            raise ValueError('恢复时发现已登记的独审回执发生变化')
    else:
        rejection_file=run/'diagnostics/g1_independent_charge_rejection.json'
        if rejection_file.is_file():
            cached=read_json(rejection_file)
            registered_rejection=registered.get('diagnostics/g1_independent_charge_rejection.json',{})
            if (registered_rejection.get('sha256')==sha256_file(rejection_file) and
                    cached.get('stage_owner')==job and cached.get('identity')):
                try:
                    unchanged=cached['identity']==rejection_identity(native,plan,auditor,inherited,accepted)
                except (ValueError,KeyError,OSError):
                    unchanged=False
                if unchanged:
                    raise ChargeRejected(1,audit_args,stderr='Verified cached independent charge rejection')
        if audit.exists():
            # The auditor creates its private output before processing its first cell.
            # Discard only unpublished, regenerable outputs from this same window.
            allowed={'audit.json'}|{s['stage']+ext for s in accepted for ext in ('.npz','.vti')}
            files=list(audit.iterdir())
            if (audit.is_symlink() or any(p.is_symlink() or not p.is_file() or p.name not in allowed
                    or p.relative_to(run).as_posix() in registered for p in files)):
                raise ValueError('独审目录包含非本窗口的产物')
            for path in files:
                path.unlink()
            audit.rmdir()
        audit_start=perf_counter()
        completed=subprocess.run(audit_args,env=env,cwd=CASE,text=True,stderr=subprocess.PIPE)
        audit_seconds=perf_counter()-audit_start
        if completed.stderr:
            print(completed.stderr,end='',flush=True)
        if completed.returncode:
            charge=re.search(r'^ValueError: Independent G1 charge_eq cumulative defect ([-+0-9.e]+) mol exceeds ([-+0-9.e]+) mol$',
                             completed.stderr,re.MULTILINE)
            if charge:
                db.save_diagnostic(project,job,'g1_independent_charge_rejection.json',
                    dict(residual_mol=float(charge[1]),gate_mol=float(charge[2]),stage_owner=job,
                         source_sha256=sha256_file(native/'result.json'),parent=plan['restart'],
                         identity=rejection_identity(native,plan,auditor,inherited,accepted)))
                raise ChargeRejected(completed.returncode,audit_args,stderr=completed.stderr)
            completed.check_returncode()
    proof = local_file(audit,'audit.json')
    ledger = read_json(proof)
    config=read_json(local_file(native,'configuration.json'))
    version, _, submitted_rule = g1_source_receipt.inspect_native(native,config,ROOT,CASE)
    registered_original=False
    if (config['source_snapshot_sha256'][g1_source_receipt.AUDITOR] in g1_source_receipt.UNTAGGED_AUDITORS
            and 'record_format_version' not in ledger):
        registered_original=ledger==g1_source_receipt.registered_frozen_receipt(native,config,submitted_rule)[0]
    g1_source_receipt.check_audit_policy(config,document,ledger,version,sha256_file(dispatcher),submitted_rule,
                                        registered_original=registered_original)
    if (config.get('numerical_policy')!=requested_policy or
            ledger['source_sha256']!=sha256_file(local_file(native,'result.json'))
            or ledger['configuration_sha256']!=sha256_file(local_file(native,'configuration.json'))
            or ledger['verified_new_stages']!=len(accepted)):
        raise ValueError('独立物质账与阶段检查点不一致')
    files = [(proof,'diagnostic'),(native/'configuration.json','diagnostic'),
             (native/'result.json','diagnostic')]
    native_config = read_json(local_file(native,'configuration.json'))
    sr_ledgers = {}
    for record in accepted:
        name = record['stage']
        field = local_file(audit,name+'.npz')
        volume = audit/(name+'.vti')
        sr_budget = g1_fields.export_stage(native,record,field,volume,native_config)
        if sr_budget is not None:
            sr_ledgers[name] = sr_budget
        files.extend(((field,'field'),(volume,'field')))
        if faces := record['boundary_transport'].get('faces'):
            files.append((local_file(native,faces['archive']),'field'))
        for shard in record['shards']:
            if label := shard.get('inlet_sources'):
                files.append((local_file(native,label['archive']),'native_checkpoint'))
            files.append((local_file(native,shard['archive']),'native_checkpoint'))
            if tracer := shard.get('rock_sr_tracer'):
                files.append((local_file(native,tracer['archive']),'native_checkpoint'))
    if sr_ledgers:
        db.save_diagnostic(project,job,'g1_passive_sr_ledger.json',sr_ledgers)
    db._commit_artifacts(project,job,[db._describe_artifact(project,job,p,kind)
                                     for p,kind in files],replace=False)
    db.save_diagnostic(project,job,'g1_publication_timing.json',dict(independent_audit_wall_s=audit_seconds,
          publication_export_hash_and_io_wall_s=perf_counter()-publish_start-audit_seconds))
    first,last=ledger['verified_stages'][-len(accepted)],ledger['verified_stages'][-1]
    elapsed=last['end_s']-first['start_s']
    db.update_run(project,job,status='COMPLETED',error=None,scientific_validation='AUDITED_EVENT_WINDOW',
                  model_duration_s=document['accepted_physical_time_s'],
                  event_accepted_s=elapsed,event_requested_s=plan['modeled_duration_s'],
                  event_completion_reason=('REQUESTED_WINDOW_AUDITED' if document.get('execution_status')=='COMPLETE'
                                           else 'ACCEPTED_PREFIX_AUDITED'))



def recover_prefix(db, project, job, *, launcher, runtime, python, root):
    """Audit and publish flushed native stages of an interrupted continuation."""
    run=db.run_dir(project,job)
    row=db.read_manifest(project,job)
    if row['scenario_id']!=SCENARIO or row['status'] not in ('FAILED','INTERRUPTED'):
        raise ValueError('恢复仅适用于已停止的原生事件')
    native=run/'fields/g1_native'
    config=read_json(local_file(native,'configuration.json'))
    raw=read_json(local_file(native,'result.json'))
    if not any(s['state']=='ACCEPTED' for s in raw.get('stages',())):
        raise ValueError('事件没有留下可独立审计的原生检查点')
    plan=read_json(local_file(run,'diagnostics/g1_event_plan.json'))
    if plan['submission_identity']!=row['parameters']['event_identity']:
        raise ValueError('事件恢复要求原计划及其检查点身份')
    if plan.get('checkpoint_mode')==g1_checkpoint.MODE:
        publish_native_window(db,project,job,run,plan,restoring=True)
        db.save_diagnostic(project,job,'g1_prefix_recovery.json',dict(interrupted_status=row['status'],
            interruption=row.get('error'),published_stages=sum(r['state']=='ACCEPTED' for r in raw['stages']),
            original_native_state=raw['execution_status']))
        return
    source=g1_source_receipt.verify(native,config['source_snapshot_sha256'],root,CASE)
    if any(sha256_file(source[name])!=plan['sha256'][key] for name,key in
           ((g1_source_receipt.DRIVER,'driver'),(g1_source_receipt.AUDITOR,'auditor'))):
        raise ValueError('事件恢复与原生提交源码指纹不同')
    inherited=None
    if plan['restart']:
        old_id=plan['restart']['run']
        previous=db.read_manifest(project,old_id)
        external=g1_archive.anchor(archive_case(previous),previous)
        inherited=external[1] if external else local_file(db.run_dir(project,old_id),'fields/g1_audit/audit.json')
        prior=read_json(inherited)
        restart=config['restart']
        if any(restart[k]!=plan['restart'][j] for k,j in (
               ('parent_result_sha256','result_sha256'),('parent_config_sha256','configuration_sha256'),('stage','stage'))):
            raise ValueError('事件恢复与冻结的源检查点不同')
        if prior['source_sha256']!=restart['parent_result_sha256']:
            raise ValueError('事件恢复的源检查点尚未通过独立审核')
    old_error=row.get('error')
    env=os.environ|dict(PYTHONPATH=os.pathsep.join(map(str,(root,root/'gui',runtime,g1_source_receipt.entrypoint_dir(root),CASE))),
         OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    publish_audited_window(db,project,job,run,plan,source[g1_source_receipt.AUDITOR],inherited,env,python)
    db.save_diagnostic(project,job,'g1_prefix_recovery.json',dict(interrupted_status=row['status'],
          interruption=old_error,published_stages=len(raw['stages']),original_native_state=raw['execution_status']))


def execute(db, project, job, **environment):
    with (_path_lock(db.root/'v250_native_compute',wait_for_slot=True),
          _path_lock(db.root/'v250_reserved_archive_core',wait_for_slot=True)):
        row = db.read_manifest(project,job)
        if row['scenario_id']!=SCENARIO or row['status']!='QUEUED':
            return
        db.update_run(project,job,status='RUNNING',pid=os.getpid())
        run = db.run_dir(project,job)
        try:
            settings = row['parameters']['event_settings']
            plan,opts = preview(db,project,settings,**environment)
            saved_plan = read_json(local_file(run,'diagnostics/g1_event_plan.json'))
            if saved_plan!=plan or row['parameters']['event_identity']!=plan['submission_identity']:
                raise ValueError('提交后冻结输入已变更')
            native = run/'fields/g1_native'
            env = os.environ|dict(PYTHONPATH=opts['pythonpath'],OPENBLAS_NUM_THREADS='1',
                                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            subprocess.run([*opts['prefix'],str(native),*opts['suffix']],env=env,cwd=CASE,
                           stdin=subprocess.DEVNULL,check=True)
            if plan.get('checkpoint_mode')==g1_checkpoint.MODE:
                publish_native_window(db,project,job,run,plan)
            else:
                publish_audited_window(db,project,job,run,plan,opts['auditor'],opts['inherited_audit'],env,
                                       environment['python'])
        except Exception as error:
            db.update_run(project,job,status='FAILED',error=str(error))
            raise
        finally:
            remove_active_event(db,project,row['parameters']['event_identity'],job)
