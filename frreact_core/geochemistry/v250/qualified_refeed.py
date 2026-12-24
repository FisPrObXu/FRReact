"""Project records for accepted native Darcy fields at a reaction checkpoint."""
from hashlib import sha256
import json
import os

from geochemistry.v200.simulation import registered_input
from project_results.store import _path_lock
from .history import _read


SCENARIO = 'v250_qualified_native_refeed'
REPORT = 'diagnostics/native_refeed.json'
FIELD = 'fields/native_flow.npz'
SOLVER_REPORT = 'fields/native_flow.json'
PREFLIGHT = 'diagnostics/refeed_preflight.json'


def _coordinates(reg):
    return reg.coordinates() | {'shape_zyx': list(reg.shape)}


def read(reg, run):
    row = reg.run(run)
    if row['scenario_id'] != SCENARIO or row['status'] != 'COMPLETED':
        raise ValueError('请选择已验收的原生复供输入')
    result = _read(reg, run, REPORT)
    if (result['run'] != run or result['project'] != reg.project_id
            or row['source_package_id'] != reg.package or result['native_coordinates'] != _coordinates(reg)):
        raise ValueError('原生复供记录与项目坐标或来源不一致')
    if any(artifact['path']==PREFLIGHT for artifact in row['artifacts']):
        preflight = _read(reg, run, PREFLIGHT)
        _validate_preflight(result, preflight)
        result['preflight'] = preflight
    return result


def _validate_preflight(registered, preflight):
    if (preflight['status'] != 'NATIVE_REFEED_INPUT_PREFLIGHT_PASSED'
            or preflight['registered_feedback_run'] != registered['run']
            or preflight['source_checkpoint_s'] != registered['source_time_s']
            or preflight['source_committed_state_sha256'] != registered['source_state_sha256']
            or preflight['refeed_native_feedback']['face_array_sha256'] != registered['face_array_sha256']
            or preflight['mpi_ranks'] != registered['mpi_ranks']
            or preflight['transport_started'] or preflight['chemistry_started']):
        raise ValueError('复供预检与登记的水力场和化学检查点不一致')


def record_preflight(reg, run, document):
    with _path_lock(reg.store.root/'v250_native_refeed_registration'):
        result, _ = open_field(reg, run)
        _validate_preflight(result, document)
        saved = result.get('preflight')
        if saved is None:
            reg.store.save_diagnostic(reg.project_id, run, 'refeed_preflight.json', document)
        elif saved != document:
            raise ValueError('原有复供预检已归档，不能覆盖')
    return document


def open_field(reg, run):
    result = read(reg, run)
    ref, path = registered_input(reg, run, FIELD)
    if ref['sha256'] != result['face_array_sha256']:
        raise ValueError('原生面流量与验收摘要不一致')
    solver, _ = registered_input(reg, run, SOLVER_REPORT)
    if solver['sha256'] != result['provenance']['solver_report_sha256']:
        raise ValueError('求解器摘要与验收记录不一致')
    return result, path


def register(reg, native_path, solver_path, acceptance, provenance):
    """Register an already qualified native input without starting a job."""
    coarse = acceptance['coarse_flux_acceptance']
    face_digest = coarse['face_array_sha256']
    if (acceptance['status'] != 'NATIVE_DARCY_VERIFIED_REFEED_INPUT_QUALIFIED'
            or not acceptance['independent_bounds_passed'] or acceptance['refeed_started']
            or coarse['mode'] != 'R1-fine' or tuple(coarse['native_shape_zyx']) != reg.shape
            or coarse['ranks'] != acceptance['ranks']):
        raise ValueError('只有已通过验收的原生复供输入才能登记')
    key = sha256(json.dumps([reg.project_id, reg.package, acceptance['source_state_sha256'],
                    acceptance['source_time_s'], face_digest], separators=(',', ':')).encode()).hexdigest()
    with _path_lock(reg.store.root/'v250_native_refeed_registration'):
        for row in reg.store.list_runs(reg.project_id, verify_dependencies=False):
            if (row['scenario_id'] == SCENARIO and row['status'] == 'COMPLETED'
                    and row['parameters'].get('handoff_identity') == key):
                return open_field(reg, row['run_id'])[0]
        run = reg.store.create_run(
            reg.project_id, scenario_id=SCENARIO, run_type='flow', status='CREATED',
            title=f"R1-fine 复供输入 · {acceptance['source_time_s']:g} s",
            parameters={'handoff_identity': key, 'chemical_checkpoint_run': acceptance['source_reaction']}
        )['run_id']
        try:
            target = reg.store.run_dir(reg.project_id, run)/FIELD
            os.link(native_path, target)
            sidecar = reg.store.run_dir(reg.project_id, run)/SOLVER_REPORT
            os.link(solver_path, sidecar)
            artifacts = [reg.store._describe_artifact(reg.project_id, run, path, 'native_refeed_input')
                         for path in (target, sidecar)]
            if [item['sha256'] for item in artifacts] != [face_digest, provenance['solver_report_sha256']]:
                raise ValueError('原生流场或求解器摘要字节与验收记录不一致')
            reg.store._commit_artifacts(reg.project_id, run, artifacts)
            result = dict(
                project=reg.project_id, run=run, mode=coarse['mode'], source_reaction=acceptance['source_reaction'],
                source_time_s=acceptance['source_time_s'], source_state_sha256=acceptance['source_state_sha256'],
                native_coordinates=_coordinates(reg), coarse_shape_zyx=acceptance['coarse_shape_zyx'],
                face_array_sha256=face_digest, native_Q_m3_s=acceptance['native_Q_m3_s'],
                coarse_Q_in_m3_s=coarse['inlet_m3_s'], coarse_Q_out_m3_s=coarse['outlet_m3_s'],
                effective_K_m2=acceptance['native_effective_K_m2'], mpi_ranks=acceptance['ranks'],
                true_rel_residual=acceptance['solver_true_relative_residual'], refeed_started=False,
                provenance=provenance, artifact=FIELD,
            )
            reg.store.save_diagnostic(reg.project_id, run, 'native_refeed.json', result)
            reg.store.update_run(reg.project_id, run, status='COMPLETED',
                                 scientific_validity={'state': 'NUMERICALLY_VERIFIED'})
            return result
        except Exception as exc:
            reg.store.update_run(reg.project_id, run, status='FAILED', error=str(exc))
            raise
