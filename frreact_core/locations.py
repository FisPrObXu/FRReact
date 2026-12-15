"""Locate files identified by absolute paths in archived campaign receipts."""
import os
from pathlib import Path

ROOT = Path(os.environ.get('FRREACT_RUNTIME_ROOT') or Path(__file__).resolve().parents[1]).resolve()
FORMER_STUDY = ROOT/'ctpro_projects/runtime/frreact-all-phase-150y'
STUDY = ROOT/'var/optional/history'


def study_root():
    override = os.environ.get('FRREACT_ALL_PHASE_STUDY')
    if override:
        return Path(override).resolve()
    return STUDY


def asset_path(value):
    path = Path(value)
    previous_relative = FORMER_STUDY.relative_to(ROOT)
    if not path.is_absolute() and path.is_relative_to(previous_relative):
        return study_root()/path.relative_to(previous_relative)
    if path.is_relative_to(FORMER_STUDY):
        return study_root()/path.relative_to(FORMER_STUDY)
    absolute = path if path.is_absolute() else ROOT/path
    if absolute.is_relative_to(ROOT/'ctpro_flow') and absolute.parent == ROOT/'ctpro_flow':
        historical = ROOT/'research/_archive/core-records'/absolute.name
        if historical.is_file():
            return historical
    if absolute.parent == ROOT/'frlbm_phase2/hydraulics' and absolute.suffix=='.py':
        return ROOT/'frreact_core/hydraulics'/absolute.name
    if absolute.parent == ROOT/'frlbm_phase2/highT/runs':
        fluid = ROOT/'research/inputs/fluids'/absolute.name
        if fluid.exists():
            return fluid
    for old,new in (
        (ROOT/'ctpro_projects/projects', ROOT/'research/projects'),
        (ROOT/'ctpro_projects/project_backups', ROOT/'research/project_backups'),
        (ROOT/'ctpro_flow/inbox', ROOT/'research/observations'),
        (ROOT/'ctpro_flow/reports', ROOT/'research/reports'),
        (ROOT/'ctpro_flow/build', ROOT/'var/runtime/native-build'),
        (ROOT/'ctpro_flow/.analysis_env', ROOT/'var/runtime/analysis'),
        (ROOT/'ctpro_flow/runs', ROOT/'research/runs'),
        (ROOT/'ctpro_flow/output', ROOT/'research/_archive/outputs'),
        (ROOT/'ctpro_flow/.tmp', ROOT/'var/cache/legacy-core'),
        (ROOT/'ctpro_flow/.chem_env', ROOT/'var/runtime/chemistry'),
        *((ROOT/'ctpro_flow'/name, ROOT/'research/_archive/core-records'/name)
          for name in ('source_snapshots', 'archive', 'papers')),
        (ROOT/'ctpro_flow', ROOT/'frreact_core'),
        (ROOT/'frlbm_phase2', ROOT/'research/benchmarks'),
    ):
        if absolute.is_relative_to(old):
            candidate = new/absolute.relative_to(old)
            if candidate.exists() or not absolute.exists():
                return candidate
    return path


def coordinator_dir(workspace):
    """Production coordination files live apart from restartable scientific states."""
    workspace = Path(workspace).resolve()
    if workspace==STUDY.parent/'parallel':
        return ROOT/'var/run/petsc-all-phase-150y'
    return ROOT/'var/run/all-phase-150y' if workspace==STUDY else workspace
