"""Read the registered lineage and native checkpoints of a completed OpenLB replay."""
from contextlib import ExitStack
import gzip
from hashlib import file_digest
from io import BufferedReader

from geochemistry.v200.simulation import registered_input

from . import history
from .openlb_window_registry import DIAGNOSTIC, FIELD, SCHEMA, qualified_source, read
from .openlb_window_run import MODE, PLAN_FILE


def _pinned_input(reg, record, owner, relative):
    entry, path = registered_input(reg,owner,relative)
    if record['input_hashes'].get(f'results/{owner}/{relative}') != entry['sha256']:
        raise ValueError(f'Archived measured-window input differs from its frozen identity: {relative}')
    return entry,path


def _native_dump_hash(path):
    # Older checkpoints may have two gzip layers. The checkpoint hash covers
    # the plain native dump, while the run manifest covers the stored artifact.
    with ExitStack() as resources:
        stream=resources.enter_context(path.open('rb'))
        for _ in range(2):
            if not stream.peek(2).startswith(b'\x1f\x8b'):
                break
            stream=resources.enter_context(BufferedReader(gzip.GzipFile(fileobj=stream)))
        return file_digest(stream,'sha256').hexdigest()


def completed_window(reg, run):
    """Link a verified crop result to its exact stored frames without running a solver."""
    record=reg.store.read_manifest(reg.project_id,run)
    params=record.get('parameters',{})
    if (record['scenario_id']!=history.RUN or record['status']!='COMPLETED'
            or params.get('hydraulic_mode')!=MODE):
        raise ValueError('选择已完成的 OpenLB 瞬态回放')
    plan_id,grid_id=params['source_run_id'],params['source_grid_run_id']
    plan_ref,plan_path=_pinned_input(reg,record,plan_id,PLAN_FILE)
    grid_ref,grid_path=_pinned_input(reg,record,grid_id,DIAGNOSTIC)
    field_ref,_=_pinned_input(reg,record,grid_id,FIELD)
    plan,grid=read(plan_path),read(grid_path)
    if plan['source_run_id']!=grid_id or plan['hydraulic_feedback']!=MODE or grid['model_schema']!=SCHEMA:
        raise ValueError('Archived measured plan and grid do not describe the same replay')
    source=grid['source_openlb_run']
    _,native,qualifier,qualification_ref=qualified_source(reg,source)
    grid_record=reg.store.read_manifest(reg.project_id,grid_id)
    if (grid['source_qualification_sha256']!=qualification_ref['sha256']
            or grid_record['input_hashes'].get(f'results/{source}/{qualification_ref["path"]}')!=qualification_ref['sha256']
            or grid['hydraulic_mpi_ranks']!=native['mpi_ranks']
            or grid['step_duration_s']!=native['dt_s']
            or tuple(grid['native_coordinates']['shape_zyx'])!=tuple(native['sample_shape_zyx_internal'][::-1])):
        raise ValueError('Measured chemistry grid differs from its native capture')
    steps=[row['native_step'] for row in grid['frames']]
    if steps!=list(range(qualifier['first_step'],qualifier['last_step']+1)):
        raise ValueError('The window must cover its registered native frame sequence')
    end_frames=[0,0]
    for event in plan['events']:
        if event['start_frame']!=end_frames[-1] or event['end_frame']<=event['start_frame']:
            raise ValueError('Measured event frames have a gap or overlap')
        end_frames.append(event['end_frame'])
    if end_frames[-1]!=len(steps) or record['completed_stage_index']!=len(end_frames)-1:
        raise ValueError('The archived replay does not reach the expected final frame')

    report_ref,report_path=registered_input(reg,run,'diagnostics/history_result.json')
    report=read(report_path)
    if (report['run'],report['plan'],report['source_grid'],report['source_openlb_run'],
            report['database_sha256'],report['completed_time_s'],report['hydraulic_mpi_ranks'])!=(
            run,plan_id,grid_id,source,plan['database_sha256'],grid['elapsed_s'],native['mpi_ranks']):
        raise ValueError('The cached report differs from the frozen measured replay')
    rows=report['stages']
    if len(rows)!=len(end_frames):
        raise ValueError('The measured report does not contain every committed stage')
    checkpoints=[]
    for index,(frame,row) in enumerate(zip(end_frames,rows,strict=True)):
        prefix=f'fields/stage-{index:02d}/'
        ledger_ref,ledger_path=registered_input(reg,run,prefix+'ledger.json')
        state_ref,_=registered_input(reg,run,prefix+'state.npz')
        checkpoint_ref,checkpoint_path=registered_input(reg,run,prefix+'native/checkpoint.json')
        native_ref,native_path=registered_input(reg,run,prefix+'native/engine.raw')
        checkpoint=read(checkpoint_path)
        if (read(ledger_path)!=row or row['stage_index']!=index or row['end_frame']!=frame
                or row['time_s']!=frame*grid['step_duration_s']
                or checkpoint['time_s']!=row['time_s'] or checkpoint['n']!=grid['reactors']
                or checkpoint['database_sha256']!=plan['database_sha256']
                or checkpoint['raw_sha256']!=_native_dump_hash(native_path)
                or not 0<=row['element_max_relative_residual']<=2e-8
                or not 0<=row['water_max_relative_residual']<=2e-10):
            raise ValueError(f'Measured checkpoint or ledger mismatch at stage {index}')
        artifacts=dict(ledger=ledger_ref,state=state_ref,checkpoint=checkpoint_ref,native=native_ref)
        if 'native_precision' in checkpoint:
            precise,_=registered_input(reg,run,prefix+'native/native_precision.npz')
            if precise['sha256']!=checkpoint['native_precision']['payload_sha256']:
                raise ValueError(f'Measured precision sidecar mismatch at stage {index}')
            artifacts['precision']=precise
        checkpoints.append(dict(stage=index,label=row['stage'],feed=row['feed'],
                                end_frame=frame,time_s=row['time_s'],**artifacts))

    element_error=max(row['element_max_relative_residual'] for row in rows)
    water_error=max(row['water_max_relative_residual'] for row in rows)
    if (report['element_max_relative_residual']!=element_error
            or report['water_max_relative_residual']!=water_error):
        raise ValueError('Measured report maxima differ from the committed stages')
    restart=None
    relative='diagnostics/restart_comparison.json'
    if any(item['path']==relative for item in record['artifacts']):
        restart_ref,restart_path=registered_input(reg,run,relative)
        proof=read(restart_path)
        if (proof['status']!='PASSED' or proof['reaction']!=run or proof['grid']!=grid_id
                or proof['plan']!=plan_id or proof['end_frames']!=end_frames
                or proof['completed_time_s']!=grid['elapsed_s']
                or proof['element_max_relative_residual']!=element_error
                or proof['water_max_relative_residual']!=water_error):
            raise ValueError('The registered restart proof does not match the measured replay')
        restart=dict(artifact=restart_ref,baseline=proof['baseline'],
                     after_frame=proof['interrupted_after_frame'],time_s=proof['interrupted_at_s'])
    return dict(run=run,plan=plan_id,grid=grid_id,source=source,
                shape_zyx=grid['native_coordinates']['shape_zyx'],bounds_zyx=grid['native_bounds_zyx'],
                frames=len(steps),first_native_step=steps[0],last_native_step=steps[-1],
                elapsed_s=grid['elapsed_s'],driving_Pa=grid['hydraulic']['driving_Pa'],
                hydraulic_mpi_ranks=grid['hydraulic_mpi_ranks'],chemistry_workers=report['native_workers'],
                reactors=grid['reactors'],water_components=grid['water_components'],
                element_max_relative_residual=element_error,water_max_relative_residual=water_error,
                report=report_ref,plan_artifact=plan_ref,grid_artifact=grid_ref,grid_field=field_ref,
                qualification=qualification_ref,checkpoints=checkpoints,restart=restart)
