"""Register an independently audited native history without copying its shards."""
from functools import lru_cache
import json
import os
from pathlib import Path
from project_results.locations import recorded_path

from project_results.store import sha256_file
from project_results.workflow import local_file
from . import g1_fields


def read_json(path):
    return json.loads(path.read_bytes())


def research_case(case):
    """A pinned workbench may share a registered case with the research workspace."""
    owner=os.environ.get('FRREACT_RESEARCH_ROOT')
    reports=Path(__file__).resolve().parents[3]/'research/reports'
    if owner and case.is_relative_to(reports):
        return Path(owner).resolve()/'research/reports'/case.relative_to(reports)
    return case


def verified_source(case, location):
    native = local_file(case,Path(location)/'result.json').parent
    result = native/'result.json'
    cfg = local_file(case,native/'configuration.json')
    proof = local_file(case,native.with_name(native.name+'_audit')/'audit.json')
    values = read_json(proof)
    hashes = dict(result=sha256_file(result),configuration=sha256_file(cfg),audit=sha256_file(proof))
    if hashes['result']!=values['source_sha256'] or hashes['configuration']!=values['configuration_sha256']:
        raise ValueError('原生归档及独立审计不相容')
    return native,proof,values,hashes


def anchor(case, row):
    archive = row['parameters'].get('event_archive')
    if archive is None:
        return None
    native,proof,audit,hashes = verified_source(research_case(case),archive['location'])
    if hashes!=archive['sha256']:
        raise ValueError('原生事件归档身份已变化')
    return native,proof,audit


def lineage_member(roots,path):
    actual=recorded_path(path).resolve()
    for root in roots:
        if actual.is_relative_to(root.resolve()):
            return local_file(root,actual)
    raise ValueError('三维阶段文件不属于已登记项目或归档')


@lru_cache(maxsize=8)
def _lineage(roots, native, result_digest, cfg_digest):
    config=read_json(lineage_member(roots,native/'configuration.json'))
    result=read_json(lineage_member(roots,native/'result.json'))
    prior=config.get('restart')
    preceding=()
    if prior:
        parent=lineage_member(roots,Path(prior['parent'])/'result.json').parent
        result_path=lineage_member(roots,parent/'result.json')
        config_path=lineage_member(roots,parent/'configuration.json')
        if sha256_file(result_path)!=prior['parent_result_sha256'] or sha256_file(config_path)!=prior['parent_config_sha256']:
            raise ValueError('归档祖先的指纹已变化')
        lineage=_lineage(roots,parent,prior['parent_result_sha256'],prior['parent_config_sha256'])
        stages=[x[2]['stage'] for x in lineage]
        preceding=lineage[:stages.index(prior['stage'])+1]
    seen=[]
    for r in result['stages']:
        if r['state']!='ACCEPTED':
            break
        seen.append((native,config,r))
    return preceding+tuple(seen)


def locate(case, native, audit, stage, *, results_root=None):
    roots=tuple(dict.fromkeys(p for p in (case,research_case(case),results_root) if p is not None))
    entry=next((r for r in audit['verified_stages'] if r['stage']==stage),None)
    if entry is None:
        raise ValueError('请选择经过独立审核的归档阶段')
    lineage=_lineage(roots,native,audit['source_sha256'],audit['configuration_sha256'])
    source,configuration,record=next(item for item in lineage if item[2]['stage']==stage)
    # The latest independent audit carries the original field path and digest
    # for inherited stages, as well as for its own computation.
    path=lineage_member(roots,entry['field_path'])
    if sha256_file(path)!=entry['field_sha256']:
        raise ValueError('归档三维场指纹已变化')
    return source,configuration,record,path


def register(db, project, case, location, scenario, title, *, a0_mode=None):
    native,proof,audit,hashes=verified_source(case,location)
    config=read_json(native/'configuration.json')
    if config['geometry']!=project or not audit['verified_stages']:
        raise ValueError('原生归档不属于当前项目或无接受阶段')
    path=native.relative_to(case).as_posix()
    archive=dict(location=path,sha256=hashes)
    for row in db.list_runs(project,verify_dependencies=False):
        if (row['scenario_id']==scenario and row['status']=='COMPLETED'
                and row['parameters'].get('event_archive')==archive):
            return row['run_id']
    last=audit['verified_stages'][-1]
    event=last['base_stage']
    if event.startswith('B_supply'):
        event='B_supply'
    elif event.startswith('sealed_hold'):
        event='sealed_hold'
    elif event.startswith('MIX1_supply'):
        event='MIX1_supply'
    else:
        raise ValueError('该归档阶段暂未开放连续事件登记')
    if (a0_mode=='A0-B · R4-E19') != (config.get('phase_profile')=='brothers_r4_e19'):
        raise ValueError('R4-E19 归档须绑定独立 A0 模式')
    tracer=config.get('rock_sr_tracer')
    sdirk2=config.get('integration_method')=='SDIRK2'
    settings=dict(grid=config['transport_shape'][0],event=event,duration_s=last['interval_s'] if sdirk2 else last['end_s'],
                  splits=1,transport_steps=config['implicit_substeps'])
    if a0_mode is not None:
        settings['a0_mode']=a0_mode
    if tracer:
        settings['rock_sr_ug_g']=tracer['reference_ug_g']
    job=db.create_run(project,scenario_id=scenario,title=title,solver_version='Thermoddem V1.10 / PhreeqcRM',
                       parameters=dict(event_settings=settings,event_archive=archive),status='CREATED')['run_id']
    root=db.run_dir(project,job)
    try:
        db.save_diagnostic(project,job,'g1_archive_identity.json',archive)
        db.save_diagnostic(project,job,'g1_archive_audit.json',audit)
        source,cfg,record,field=locate(case,native,audit,last['stage'],results_root=root.parent)
        volume=root/'fields/terminal.vti'
        passive=g1_fields.export_stage(source,record,field,volume,cfg)
        db._commit_artifacts(project,job,[db._describe_artifact(project,job,volume,'field')],replace=False)
        if passive is not None:
            db.save_diagnostic(project,job,'g1_passive_sr_ledger.json',passive)
        event_time=dict(event_accepted_s=last['interval_s']) if sdirk2 else {}
        db.update_run(project,job,status='COMPLETED',scientific_validation='AUDITED_EVENT_WINDOW',
                      model_duration_s=last['end_s'],**event_time)
    except Exception as exc:
        db.update_run(project,job,status='FAILED',error=str(exc))
        raise
    return job
