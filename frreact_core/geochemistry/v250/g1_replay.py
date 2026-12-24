"""Workbench jobs that replay only an accepted E-G1 representative window."""
import json
import math
import os
import subprocess
from pathlib import Path
from shutil import copyfile

from geochemistry.v200.simulation import registered_input
from project_results.locations import comparable_setting
from project_results.store import _path_lock, sha256_file
from project_results.workflow import WorkflowRegistry, local_file

from . import g1_qualification, g1_source_receipt, project_pipeline


SCENARIO = 'v250_g1_representative_replay'
ACTIVE = ('QUEUED','RUNNING')
SUBMISSION = 'diagnostics/g1_replay_submission.json'


def preview(reg, source, start, **environment):
    document, options=g1_qualification.replay_plan(reg,source,start,**environment)
    replay_id=project_pipeline.identity({k:v for k,v in document.items() if k!='command'})
    return document|{'submission_identity':replay_id},options


def queue(db, project, source, start, identity, **environment):
    """Reserve an immutable job once. The caller holds the project operation lock."""
    reg=WorkflowRegistry(db,project)
    checked,_=preview(reg,source,start,**environment)
    if identity!=checked['submission_identity']:
        raise ValueError('复现源或起点已变化，请重新预检')
    for row in db.list_runs(project,verify_dependencies=False):
        if (row['scenario_id']==SCENARIO and row['status'] in ACTIVE
                and row['parameters'].get('submission_identity')==identity):
            return row['run_id'],False
    result=db.create_run(project,scenario_id=SCENARIO,title='55R E–G1 代表性短窗复现',
        input_hashes=dict(qualification_manifest=reg.run(source)['manifest_sha256']),
        parameters=dict(source_run_id=source,start=start,submission_identity=identity),
        solver_version='Thermoddem V1.10 / PhreeqcRM; MPI 30',status='CREATED')
    job=result['run_id']
    try:
        db.save_diagnostic(project,job,'g1_replay_submission.json',checked)
        db.update_run(project,job,status='QUEUED')
    except Exception as error:
        db.update_run(project,job,status='FAILED',error=str(error))
        raise
    return job,True


def status(db, project, job):
    meta=db.read_manifest(project,job)
    if meta['scenario_id']!=SCENARIO:
        raise ValueError('选择已登记的 E–G1 短窗复现任务')
    result=db.run_dir(project,job)/'fields/g1_native/result.json'
    doc=json.loads(result.read_bytes()) if result.is_file() else {}
    return dict(run=job,status=meta['status'],source=meta['parameters']['source_run_id'],
                start=meta['parameters']['start'],error=meta.get('error'),
                independently_audited=meta.get('scientific_validation')=='REPRESENTATIVE_REPLAY',
                stages=[dict(stage=item['stage'],state=item['state'],cells=item.get('cells'),
                             wall_s=item.get('wall_s')) for item in doc.get('stages',())])


def _source_snapshot_matches(data, config, submission):
    expected=config.get('source_snapshot_sha256')
    recorded=data.get('source_snapshot_sha256')
    if not isinstance(expected, dict) or not isinstance(recorded, dict) or set(recorded)!=set(expected):
        return False
    fallback=set(submission.get('frozen_helper_fallback') or ())
    for member, digest in expected.items():
        if member not in fallback and not g1_source_receipt.compatible_helper(member,digest,recorded[member]):
            return False
    if fallback:
        snapshot=submission.get('frozen_helper_snapshot')
        if not snapshot:
            return False
        for member in fallback:
            name=member.split('/', 1)[-1]
            archived=Path(snapshot)/name
            if not archived.is_file() or sha256_file(archived)!=expected[member]:
                return False
    return True


def _verify_native(folder, submission, config):
    data=json.loads(local_file(folder,'configuration.json').read_bytes())
    keys=('geometry','transport_shape','native_hydraulic_shape','MPI_ranks','prescribed_isothermal_C',
          'pressure_reference_Pa','data_sha256','engine_sha256','database_sha256','gas_properties_sha256',
          'nominal_liquid_PV_per_supply','implicit_substeps','pressure_storage','liquid_eos','equilibrium',
          'diffusion_m2_s','dispersivity_m','components','pressure_range_Pa',
          'gas_overlay_sha256','initial_screen_sources')
    expected_events=[event for event in config['events'] if event[0] in submission['next_stages']]
    if (any(comparable_setting(data,key)!=comparable_setting(config,key) for key in keys)
            or data.get('imposed_advection')!=config.get('imposed_advection')
            or data.get('temperature_control')!=config.get('temperature_control')
            or data.get('scientific_precision')!=config.get('scientific_precision')
            or not _source_snapshot_matches(data,config,submission)
            or not math.isclose(data['active_duration_s'],config['active_duration_s'],rel_tol=1e-12)
            or data['events']!=expected_events):
        raise ValueError('G1 原生执行输入与提交的代表性短窗不符')
    restart=data.get('restart')
    if submission['start']=='sealed_hold':
        if (not restart or restart['stage']!=submission['start']
                or restart['parent_config_sha256']!=submission['sha256']['configuration']
                or restart['parent_result_sha256']!=submission['sha256']['checkpoint_receipt']):
            raise ValueError('G1 续跑原生状态与提交的封闭检查点不符')
    elif restart:
        raise ValueError('从 A0 复现时原生执行器须读取预平衡初态')
    doc=json.loads(local_file(folder,'result.json').read_bytes())
    records=doc['stages']
    thermal=config.get('temperature_control')
    if thermal and any(r.get('temperature_C')!=thermal['by_stage_C'].get(r['stage']) for r in records):
        raise ValueError('G1 原生执行阶段的温度与冻结配置不符')
    if [(r['stage'],r['state'],r.get('cells')) for r in records]!=[
            (name,'ACCEPTED',submission['cells']) for name in submission['next_stages']]:
        raise ValueError('G1 短窗未接受所有指定阶段，原生输出已保留')
    return records


def _commit(db, project, job, folder, audit, submission, records):
    path=local_file(audit,'audit.json')
    proof=json.loads(path.read_bytes())
    cells=submission['cells']
    rows=proof['verified_stages']
    if (proof['source_sha256']!=sha256_file(local_file(folder,'result.json'))
            or [r['stage'] for r in rows]!=list(g1_qualification._ACCEPTED_ORDER)
            or not all(r['cells']==cells and 0<=r['maximum_pore_volume_relative_defect']<=5e-8
                       and abs(r['water_residual_kg'])<=2e-17
                       and 0<=r['independent_element_ledger_max_abs_mol']<=cells*1e-18
                       for r in rows)):
        raise ValueError('G1 独立水量、元素或孔容核对未通过')
    # The auditor verifies native shard bytes and reads actual states. Publish
    # the existing files under this run rather than making a second raw copy.
    artifacts=[(path,'diagnostic'),(local_file(folder,'configuration.json'),'diagnostic'),
               (local_file(folder,'result.json'),'diagnostic')]
    for record in records:
        artifacts.extend((local_file(folder,shard['archive']),'native_checkpoint') for shard in record['shards'])
        artifacts.append((local_file(audit,record['stage']+'.npz'),'field'))
    log=db.run_dir(project,job)/'logs/worker.log'
    if log.is_file():
        artifacts.append((log,'log'))
    db._commit_artifacts(project,job,[db._describe_artifact(project,job,p,kind)
                                     for p,kind in artifacts],replace=False)
    db.update_run(project,job,status='COMPLETED',scientific_validation='REPRESENTATIVE_REPLAY',
                  computed_stages=submission['next_stages'],model_duration_s=submission['duration_s'],
                  native_wall_s=proof['wall_s'])


def execute(db, project, job, **environment):
    with _path_lock(db.root/'v250_native_compute',wait_for_slot=True):
        row=db.read_manifest(project,job)
        if row['scenario_id']!=SCENARIO or row['status']!='QUEUED':
            return
        db.update_run(project,job,status='RUNNING',pid=os.getpid())
        root=db.run_dir(project,job)
        try:
            reg=WorkflowRegistry(db,project)
            _, path=registered_input(reg,job,SUBMISSION)
            submitted=json.loads(path.read_bytes())
            source=row['parameters']['source_run_id']
            checked, options=preview(reg,source,row['parameters']['start'],**environment)
            if (row['parameters']['submission_identity']!=checked['submission_identity']
                    or checked!=submitted
                    or reg.run(source)['manifest_sha256']!=row['input_hashes']['qualification_manifest']):
                raise ValueError('候选短窗归档在提交后变化，请重新预检')
            folder=root/'fields/g1_native'
            audit=root/'fields/g1_audit'
            env=os.environ|dict(PYTHONPATH=options['pythonpath'],OPENBLAS_NUM_THREADS='1',
                                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            if submitted['frozen_helper_fallback']:
                overlay=folder.parent/'g1_replay_helpers'
                overlay.mkdir(exist_ok=True)
                for member in submitted['frozen_helper_fallback']:
                    name=Path(member).name
                    source=local_file(Path(submitted['frozen_helper_snapshot']),name)
                    copyfile(source,overlay/name)
                env['PYTHONPATH']=os.pathsep.join([str(overlay),env['PYTHONPATH']])
            launch=[*options['argv_prefix'],str(folder),*options['argv_suffix']]
            subprocess.run(launch,env=env,cwd=environment['root'],check=True)
            records=_verify_native(folder,submitted,options['frozen_configuration'])
            subprocess.run([str(environment['python']),'-B',str(options['audit']),str(folder),str(audit)],
                           env=env,cwd=environment['root'],check=True)
            _commit(db,project,job,folder,audit,submitted,records)
        except Exception as error:
            print(str(error),flush=True)
            db.update_run(project,job,status='FAILED',error=str(error))
            raise
