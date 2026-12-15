"""Register and verify reproducibility of accepted representative E-G1 windows."""
import json
import os
from pathlib import Path
from shlex import join, quote

from geochemistry.v250 import g1_gas_properties, g1_source_receipt
from geochemistry.v200.simulation import registered_input

from project_results.locations import recorded_path, recorded_hashes
from project_results.store import sha256_file
from project_results.workflow import WorkflowRegistry, local_file


SCENARIO = 'v250_g1_window_qualification'
_ACCEPTED_ORDER = ('B_supply','sealed_hold','MIX1_supply')
_REPLAY_SCHEMA = 'frlbm.e-g1.representative-replay/1'
_REPLAY_INPUT = 'diagnostics/g1_replay_receipt.json'
_CONFIG_INPUT = 'diagnostics/g1_frozen_window.json'
_SEALED = 'sealed_hold'
_INITIAL = 'A0'
_MPI_RANKS = 30


def _check(path, sha, label):
    if sha256_file(path)!=sha:
        raise ValueError(f'G1 {label} SHA-256 与已接受归档不一致')
    return path


def _shards(folder, records):
    if len(records)!=_MPI_RANKS or len({row['archive'] for row in records})!=_MPI_RANKS:
        raise ValueError('G1 原生分片清单不完整')
    for row in records:
        _check(local_file(folder,row['archive']),row['sha256'],'原生分片')
    return len(records)



def _snapshot_helpers(root, case):
    helpers = g1_source_receipt._helpers(root, case)
    return helpers


def _reproduction_entrypoints(run, fingerprints, root, case):
    """Validate the archived snapshot and decide which case helpers must come from the archive.

    The archived driver and auditor always run from the snapshot. Case-level helpers are copied from
    the snapshot into a private overlay, so a changed worktree file cannot change a historical replay.
    Core helpers must match the recorded digest or a registered compatible revision.
    """
    helpers = _snapshot_helpers(root, case)
    if not isinstance(fingerprints, dict) or set(fingerprints) != (
            set(g1_source_receipt._ENTRYPOINTS) | set(helpers)):
        raise ValueError('G1 冻结源码清单缺失或不完整')
    snapshot = run / 'source_snapshot'
    if snapshot.is_symlink():
        raise ValueError('G1 冻结源码目录须随本次运行归档')
    entries = {}
    fallback = []
    for member, expected in fingerprints.items():
        archived = local_file(snapshot, member)
        if sha256_file(archived) != expected:
            raise ValueError(f'G1 归档源码指纹变化：{member}')
        if member in helpers:
            worktree = helpers[member]
            same = worktree.is_file() and g1_source_receipt.compatible_helper(member, expected, sha256_file(worktree))
            if same:
                continue
            if member.startswith('case_helpers/'):
                fallback.append(member)
            else:
                raise ValueError(f'G1 核心依赖已变化且无法用模块覆盖复现：{member}')
        else:
            entries[member] = archived
    return entries, sorted(fallback)


def _frozen_case_helpers(run):
    return (run / 'source_snapshot').resolve() / 'case_helpers'


def preflight(reg, run, start, **environment):
    """Verify numerical inputs and return the public short-window plan."""
    return replay_plan(reg,run,start,**environment)[0]


def replay_plan(reg, run, start, *, root, python, runtime, launcher):
    """Return a verified public plan and the local execution paths."""
    if start not in (_INITIAL,_SEALED):
        raise ValueError('请选择 A0 初态或已验收的封闭检查点')
    if runtime is None or not launcher:
        raise ValueError('G1 复现需要原生 PhreeqcRM 和 MPI 环境')
    window=reg.run(run)
    if window['scientific_validation']==g1_gas_properties.INVALID_VALIDATION:
        raise ValueError(g1_gas_properties.REQUALIFY)
    if (window['scenario_id'],window['status'],window['scientific_validation'])!=(
            SCENARIO,'COMPLETED','REPRESENTATIVE_WINDOW'):
        raise ValueError('请选择已验收的 E–G1 代表性短窗')
    config_ref, config_path=registered_input(reg,run,_CONFIG_INPUT)
    _, recipe_path=registered_input(reg,run,_REPLAY_INPUT)
    config=json.loads(config_path.read_bytes())
    recipe=json.loads(recipe_path.read_bytes())
    flow=reg.run(window['source_run_id'])
    hashes=reg.store.read_manifest(reg.project_id,run)['input_hashes']
    if (recipe['schema']!=_REPLAY_SCHEMA or recipe['project']!=reg.project_id
            or recipe['settings']!=config or recipe['field_run']!=flow['run_id']
            or recipe['configuration_artifact']!=_CONFIG_INPUT
            or flow['status']!='COMPLETED'
            or flow['manifest_sha256']!=hashes['原生面通量运行登记']):
        raise ValueError('G1 归档与水力来源的身份不一致')
    reports=(root/'reports/flow_v2_5').resolve()
    original=_check(local_file(reports,recorded_path(recipe['checkpoint_receipt'])),
                    recipe['reference_result_sha256'],'接受态清单')
    archive=original.parent
    source_dir=archive.parent
    _check(local_file(archive,'configuration.json'),config_ref['sha256'],'原模型配置')
    cells=25**3
    result=json.loads(original.read_bytes())
    events=list(zip(_ACCEPTED_ORDER,('B',None,'MIX1'),strict=True))
    if (config['geometry']!=reg.project_id or config['native_hydraulic_shape']!=list(reg.shape)
            or config['transport_shape']!=[25]*3 or config['MPI_ranks']!=_MPI_RANKS
            or config['events']!=[list(event) for event in events]
            or tuple(row['stage'] for row in result['stages'])!=_ACCEPTED_ORDER
            or any((row['state'],row['cells'])!=('ACCEPTED',cells) for row in result['stages'])):
        raise ValueError('G1 已接受归档的网格、阶段或分片设置不同')
    overlay,_,td_sha,gas_sha=g1_gas_properties.pr_overlay()
    overlay_sha=g1_gas_properties.fingerprint(overlay)
    g1_gas_properties.require_compatible(config,overlay_sha)
    native=json.loads(local_file(runtime,'runtime_manifest.json').read_bytes())
    if (td_sha!=config['database_sha256'] or gas_sha!=config['gas_properties_sha256']
            or native['files'][native['extension']]!=config['engine_sha256']):
        raise ValueError('G1 Thermoddem、气相物性或 PhreeqcRM 与冻结运行不一致')
    for given, expected in config['data_sha256'].items():
        path=recorded_path(given).resolve()
        owner=reg.root if path.is_relative_to(reg.root.resolve()) else source_dir.parent
        _check(local_file(owner,path),expected,'冻结输入 '+path.name)
    entrypoints,frozen_helper_fallback=_reproduction_entrypoints(
        archive,config.get('source_snapshot_sha256'),root,source_dir)
    driver=entrypoints[g1_source_receipt.DRIVER]
    audit=entrypoints[g1_source_receipt.AUDITOR]
    frozen_case_helpers=_frozen_case_helpers(archive)
    args=[launcher,'-n',str(_MPI_RANKS),'--map-by','core',python,'-Bu']
    opts=['--dose-PV',str(config['nominal_liquid_PV_per_supply']),
          '--substeps',str(config['implicit_substeps']),'--stage-limit',str(len(events))]
    if 'imposed_advection' in config:
        opts+=['--flow-mode',config['imposed_advection']['mode']]
    if 'temperature_control' in config:
        opts+=['--temperature-mode',config['temperature_control']['mode']]
    if 'scientific_precision' in config:
        opts+=['--precision-profile',config['scientific_precision']['mode']]
    initial_sources=config['initial_screen_sources']
    screens=[local_file(reports,recorded_path(p)/'domain_receipt.json') for p in initial_sources]
    if not screens or len(screens)!=len(set(screens)):
        raise ValueError('G1 需要一个原始筛选来源及互异的复核来源')
    for path in screens:
        screening_config=local_file(path.parent,'configuration.json')
        if any(p not in recorded_hashes(config['data_sha256']) for p in (path,screening_config)):
            raise ValueError('G1 A0 来源清单未纳入冻结配置')
        g1_gas_properties.require_compatible(json.loads(screening_config.read_bytes()),overlay_sha)
    opts+=['--initial-screen',str(screens[0].parent)]
    for path in screens[1:]:
        opts+=['--initial-retry',str(path.parent)]
    if start==_INITIAL:
        count=sum(_shards(path.parent,json.loads(path.read_bytes())['ranks']) for path in screens)
        upcoming=_ACCEPTED_ORDER
    else:
        sealed=result['stages'][1]
        count=_shards(archive,sealed['shards'])
        opts+=['--restart',str(archive),'--from-stage',_SEALED]
        upcoming=_ACCEPTED_ORDER[2:]
    args.append(str(driver))
    search_path=os.pathsep.join(map(str,(root,root/'gui',runtime,g1_source_receipt.entrypoint_dir(root),source_dir)))
    command='\n'.join((
        f'cd {quote(str(root))} || exit 1',
        'mkdir -p .tmp || exit 1',
        'replay_parent=$(mktemp -d .tmp/55r-g1-replay.XXXXXXXX) || exit 1',
        'frozen_helpers="$replay_parent/frozen_helpers" || exit 1',
        'mkdir -p "$frozen_helpers" || exit 1',
        *(f'cp {quote(str(archive/"source_snapshot"/member))} "$frozen_helpers"/ || exit 1' for member in frozen_helper_fallback),
        'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
        f'export PYTHONPATH="$frozen_helpers":{quote(search_path)}',
        f'{join(args)} "$replay_parent/run" {join(opts)}',
    ))
    plan=dict(schema='frlbm.e-g1.replay-preflight/1',project=reg.project_id,run=run,
                launch=False,start=start,next_stages=list(upcoming),frozen_inputs=len(config['data_sha256']),
                verified_shards=count,cells=cells,mpi_ranks=_MPI_RANKS,
                duration_s=config['active_duration_s']*len(upcoming),hydraulic_run=flow['run_id'],
                sha256=dict(configuration=config_ref['sha256'],checkpoint_receipt=recipe['reference_result_sha256'],
                            driver=sha256_file(driver),auditor=sha256_file(audit),database=td_sha,gas_overlay=overlay_sha,
                            native_engine=config['engine_sha256']),
                command=command,
                frozen_helper_snapshot=str(frozen_case_helpers),
                frozen_helper_fallback=list(frozen_helper_fallback))
    if 'imposed_advection' in config:
        plan['imposed_advection']=config['imposed_advection']
    if 'temperature_control' in config:
        plan['temperature_control']=config['temperature_control']
    return plan,dict(argv_prefix=args,argv_suffix=opts,pythonpath=search_path,audit=audit,
                     frozen_configuration=config)


def register(store, project, *, hydraulic_run, run, audit, restart, step):
    """Publish the checked reports while preserving original native checkpoints."""
    reg=WorkflowRegistry(store,project)
    flow=reg.run(hydraulic_run)
    if flow['status']!='COMPLETED':
        raise ValueError('G1 qualification requires an accepted original hydraulic run')
    root=Path(__file__).resolve().parents[2]
    configuration_path=local_file(root/'reports/flow_v2_5',run.resolve()/'configuration.json')
    run=configuration_path.parent
    audit_path=audit/'audit.json'
    config=json.loads(configuration_path.read_bytes())
    overlay,_,_,_=g1_gas_properties.pr_overlay()
    g1_gas_properties.require_compatible(config,g1_gas_properties.fingerprint(overlay))
    g1_source_receipt.verify(run,config.get('source_snapshot_sha256'),root,run.parent)
    proof=json.loads(audit_path.read_bytes())
    continuation=json.loads(restart.read_bytes())
    step_data=json.loads(step.read_bytes())
    cells=1
    for n in config['transport_shape']:
        cells*=n
    stages=proof['verified_stages']
    thermal=config.get('temperature_control')
    if (config['geometry']!=project or proof['source_sha256']!=sha256_file(run/'result.json')
            or proof.get('configuration_sha256')!=sha256_file(configuration_path)
            or tuple(x['stage'] for x in stages)!=_ACCEPTED_ORDER
            or any(x['cells']!=cells or x['maximum_pore_volume_relative_defect']>5e-8
                    or abs(x['water_residual_kg'])>2e-17 for x in stages)
            or (thermal and any(x.get('temperature_C')!=thermal['by_stage_C'].get(x['stage'])
                               for x in stages))
            or continuation['cells']!=cells):
        raise ValueError('G1 final audit and supplied original window do not agree')
    input_hashes={name:sha256_file(p) for name,p in
                  [('原生面通量运行登记',store.run_dir(project,hydraulic_run)/'run_manifest.json'),
                   ('冻结 G1 窗口',configuration_path),('独立水与元素核对',audit_path),
                   ('封闭检查点恢复',restart),('同剂量步长对照',step)]}
    result=store.create_run(project,scenario_id=SCENARIO,run_type='analysis',
                  title='E–G1 含气三维代表性短窗',
                  parameters=dict(source_run_id=hydraulic_run,reaction_mode='E',gas_treatment='G1',
                      independent_grid_shape=config['transport_shape'],inlet_liquid_PV=config['nominal_liquid_PV_per_supply'],
                      temperature_C=config['prescribed_isothermal_C'],temperature_control=thermal,
                      frozen_duration_s=config['active_duration_s'],
                      scientific_scope='分段给定温度的短窗。原生主流固定，压力进行连通修正并保留局部气体。'),
                  input_hashes=input_hashes,solver_version='Thermoddem V1.10 / PhreeqcRM; MPI 30',status='CREATED')
    rid=result['run_id']
    for path,name in ((configuration_path,'g1_frozen_window.json'),(audit_path,'g1_scientific_audit.json'),
                      (restart,'g1_restore_verification.json'),(step,'g1_same_dose_timestep.json')):
        store.save_diagnostic(project,rid,name,path)
    recipe={'schema':_REPLAY_SCHEMA,'project':project,'field_run':hydraulic_run,
            'configuration_artifact':_CONFIG_INPUT,'settings':config,
            'reference_result_sha256':proof['source_sha256'],'checkpoint_receipt':str(run/'result.json'),
            'notes':'已验收科学窗口。长期生产需重新选择尺寸、时间、温压和含气反馈，现有生产入口保持其自身的单液相定义。'}
    store.save_diagnostic(project,rid,'g1_replay_receipt.json',recipe)
    figure=audit/'55R_G1_coupled_stages'
    store.save_figure(project,rid,'g1_three_stage_window',
                      {ext:figure.with_suffix('.'+ext) for ext in ('png','pdf')},
                      result_md=f'{project} 网格的 B 供液、封闭与 MIX1。气相与压力字段沿 x 投影，Cl 显示 ROI −x 首层。',
                      manifest=dict(title=f'{project} E–G1 三段代表性短窗',source_run_id=hydraulic_run,stage_order=list(_ACCEPTED_ORDER)),
                      overwrite=False)
    return store.update_run(project,rid,status='COMPLETED',scientific_validation='REPRESENTATIVE_WINDOW',
            g1_summary=dict(cells=cells,stages=len(stages),wall_s=proof['wall_s'],
                            pH_step_difference_p95=step_data['state_field_difference']['pH']['p95_abs']))
