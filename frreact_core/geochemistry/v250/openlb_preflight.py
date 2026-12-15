"""Run the pinned OpenLB native-face release qualification in the project worker."""
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from project_results.store import sha256_file


RELEASE = "openlb-1.9-native-owned-faces"
WINDOW_CASE = "55R_native_crop60_mass_window"
REFLECTION_CASE = "55R_native_crop60_reflection"
MEASURED_CASE = "55R_measured_window_reaction"
MEASURED_EXPORT_CASE = "55R_measured_window_export_recovery"
MEASURED_RESTART_CASE = "55R_measured_window_checkpoint"
MEASURED_MANIFESTS = {
    MEASURED_CASE: "measured_55r_window_release.json",
    MEASURED_EXPORT_CASE: "measured_55r_window_export_recovery.json",
    MEASURED_RESTART_CASE: "measured_55r_window_checkpoint.json",
}
DIRECTORY = Path("research/reports/flow_v2_5/20261127_openlb_native_candidate")


def release_assets(source, case):
    if case == REFLECTION_CASE:
        return (source / "native_reflection_release.json",
                source / "ctpro_rock3d_native_reflection_linux_x86_64.zip",
                source / "qualify_55r_native_window.py")
    if case == WINDOW_CASE:
        return (source / "native_mass_window_release.json",
                source / "ctpro_rock3d_native_mass_window_linux_x86_64.zip",
                source / "qualify_55r_native_window.py")
    if case == "pressure_ramp_checkpoint":
        return (source / "pressure_ramp_release.json",
                source / "ctpro_rock3d_pressure_ramp_linux_x86_64.zip",
                source / "qualify_pressure_ramp_resume.py")
    return (source / "candidate_manifest.json",
            source / "ctpro_rock3d_candidate_linux_x86_64.zip",
            source / "run_native_qualification.py")


def request(root, case="series_layers"):
    """Return the release and executable input identities for a frozen request."""
    source = root / DIRECTORY
    if case in MEASURED_MANIFESTS:
        base = Path(__file__).parent
        manifest = MEASURED_MANIFESTS[case]
        return dict(release=RELEASE, mpi_ranks=30, case=case,
                    worker_sha256=sha256_file(Path(__file__)),
                    manifest_sha256=sha256_file(source / manifest),
                    module_sha256={name:sha256_file(base / name) for name in (
                        "openlb_window_registry.py", "openlb_window_run.py", "openlb_transient.py",
                        "openlb_owned_faces.py", "openlb_reflection.py", "history.py")})
    manifest, _, runner = release_assets(source, case)
    spec = dict(
        release=RELEASE, mpi_ranks=30, case=case,
        worker_sha256=sha256_file(Path(__file__)),
        manifest_sha256=sha256_file(manifest),
        runner_sha256=sha256_file(runner),
    )
    if case in ("55R_native_crop60", "55R_native_crop60_resume", "55R_native_crop60_steady"):
        native_case = source / "cases" / "55R_native_crop60"
        spec["case_sha256"] = sha256_file(native_case / "case.json")
        if case.endswith(("_resume","_steady")):
            checkpoint = "steady_restart.json" if case.endswith("_steady") else "restart.json"
            spec["checkpoint_request_sha256"] = sha256_file(native_case / checkpoint)
    elif case in (WINDOW_CASE, REFLECTION_CASE):
        spec["window_audit_sha256"] = sha256_file(source / "audit_55r_native_window.py")
        if case == REFLECTION_CASE:
            spec["reflection_audit_sha256"] = sha256_file(source / "audit_55r_reflection.py")
            spec["reflection_reader_sha256"] = sha256_file(Path(__file__).with_name("openlb_reflection.py"))
    elif case not in ("series_layers", "pressure_ramp_checkpoint"):
        raise ValueError("请选择已登记的 OpenLB 资格试验")
    return spec


def run(root, run_dir, spec, ranks):
    if spec != request(root, spec['case']) or ranks != spec["mpi_ranks"]:
        raise ValueError("OpenLB 资格请求与冻结的原生版或 MPI 数量不一致")
    if not sys.platform.startswith("linux"):
        raise ValueError("OpenLB 原生资格使用项目的 Linux/OpenMPI worker")
    release = root / DIRECTORY
    if spec["case"]==MEASURED_RESTART_CASE:
        return run_checkpoint_acceptance(run_dir,release/MEASURED_MANIFESTS[spec["case"]])
    if spec["case"] in MEASURED_MANIFESTS:
        return run_measured_acceptance(run_dir,release/MEASURED_MANIFESTS[spec["case"]])
    manifest_path, archive_path, runner = release_assets(release, spec["case"])
    scratch = run_dir / "solver" / "openlb_native_preflight"
    scratch.mkdir(parents=True, exist_ok=False)
    executable = scratch / "ctpro_rock3d"
    manifest = json.loads(manifest_path.read_bytes())
    with zipfile.ZipFile(archive_path) as archive:
        info = archive.getinfo("ctpro_rock3d")
        if info.file_size != manifest["elf_bytes"]:
            raise ValueError("OpenLB 原生版文件尺寸与发布记录不符")
        with archive.open(info) as source, executable.open("xb") as out:
            shutil.copyfileobj(source, out)
    if sha256_file(executable) != manifest["elf_sha256"]:
        raise ValueError("OpenLB 原生版可执行文件摘要不符")
    executable.chmod(0o700)
    case = scratch / spec["case"]
    base = [sys.executable, str(runner), "--solver", str(executable), "--output", str(case)]
    restart_test = spec["case"] == "pressure_ramp_checkpoint"
    options = (["--manifest", str(manifest_path)] if restart_test or spec["case"] in (WINDOW_CASE, REFLECTION_CASE)
               else ["--bind-logical-cpus", "--case", spec["case"], "--execute"])
    with (run_dir / "logs" / "openlb_native_preflight.log").open("xb") as log:
        subprocess.run(base + options, check=True, stdout=log, stderr=subprocess.STDOUT)
    result = json.loads((case / "qualification_result.json").read_bytes())
    if result["status"] != "PASSED" or result["mpi_ranks"] != ranks:
        raise ValueError("OpenLB 原生版资格未通过")
    capture = case / "uninterrupted" if restart_test else case
    return result | {"case": str(case.relative_to(run_dir)), "release": RELEASE,
                     "native_manifest_sha256": sha256_file(capture / "native_faces_manifest.json")}


def run_measured_acceptance(run_dir, manifest):
    from project_results.store import ProjectResultStore
    from . import history, openlb_window_registry, openlb_window_run
    from project_results.workflow import WorkflowRegistry

    spec=json.loads(manifest.read_bytes())
    project=run_dir.parents[1].name
    store=ProjectResultStore(run_dir.parents[2],software_version='2.5-candidate')
    if 'finish_run' in spec:
        run=spec['finish_run']
        openlb_window_run.recover_export(store,project,run,spec['original_workflow_sha256'])
        param=store.read_manifest(project,run)['parameters']
        grid,plan=param['source_grid_run_id'],param['source_run_id']
    else:
        grid=openlb_window_registry.register(store,project,spec['source_run'],spec['configuration'],spec['material_ids'])
        plan=openlb_window_run.save_plan(store,project,grid,spec['name'],spec['configuration']['chemistry'],
                                        spec['events'],workers=spec['workers'])
        run=openlb_window_run.queue(store,project,plan)
        print('Measured OpenLB grid, plan and reaction',grid,plan,run,flush=True)
        openlb_window_run.execute(store,project,run)
    reg=WorkflowRegistry(store,project)
    result=history._read(reg,run,'diagnostics/history_result.json')
    if (store.read_manifest(project,run)['status']!='COMPLETED' or result['hydraulic_mpi_ranks']!=30
            or result['completed_time_s']!=result['expected_time_s']):
        raise ValueError('The native measured-window project acceptance did not finish')
    return dict(status='PASSED',mpi_ranks=result['hydraulic_mpi_ranks'],grid=grid,plan=plan,reaction=run,
                source_openlb_run=spec['source_run'],elapsed_s=result['completed_time_s'],
                maximum_relative_element_residual=result['element_max_relative_residual'])

def run_checkpoint_acceptance(job_dir, manifest):
    """Confirm a fresh PhreeqcRM instance can continue a saved real fluid switch."""
    import numpy as np

    from geochemistry.v200.simulation import registered_input
    from project_results.store import ProjectResultStore
    from project_results.workflow import WorkflowRegistry
    from . import history, openlb_window_run as measured

    spec=json.loads(manifest.read_bytes())
    project=job_dir.parents[1].name
    store=ProjectResultStore(job_dir.parents[2],software_version='2.5-candidate')
    reg=WorkflowRegistry(store,project)
    baseline=spec['baseline']
    record=store.read_manifest(project,baseline)
    baseline_plan=record['parameters']['source_run_id']
    baseline_result=history._read(reg,baseline,'diagnostics/history_result.json')
    index=record['completed_stage_index']
    if (record['status']!='COMPLETED' or record['parameters'].get('hydraulic_mode')!=measured.MODE
            or index<3 or baseline_result['hydraulic_mpi_ranks']!=30):
        raise ValueError('Expected a completed measured reference with at least two events')
    plan=history._read(reg,baseline_plan,measured.PLAN_FILE)
    chemistry={
        'database':plan['database_id'], 'fluids':plan['fluid_library'],
        'initial_fluid':plan['initial_fluid'], 'equilibrium_phases':plan['equilibrium_phases'],
        'kinetic_phases':plan['kinetic_phases'],
        'kinetic_integrator':plan.get('kinetic_integrator','rk'),
    }
    events=[dict(event,frames=event['end_frame']-event['start_frame']) for event in plan['events']]
    grid=plan['source_run_id']
    plan_id=measured.save_plan(store,project,grid,spec['name'],chemistry,events,workers=plan['workers'])
    run=measured.queue(store,project,plan_id)
    print('Measured OpenLB checkpoint qualification',grid,plan_id,run,flush=True)
    measured.execute(store,project,run,max_events=1)
    interrupted=store.read_manifest(project,run)
    if (interrupted['status']!='INTERRUPTED' or interrupted.get('pid') is not None
            or interrupted['completed_stage_index']!=2):
        raise ValueError('Measured run did not stop after its first physical event')
    check_name='fields/stage-02/native/checkpoint.json'
    saved,_=registered_input(reg,run,check_name)
    stopped=history._read(reg,run,'fields/stage-02/ledger.json')
    print('Saved native stage and closed the RM instance',stopped['end_frame'],stopped['time_s'],flush=True)
    measured.execute(store,project,run)
    checkpoint,_=registered_input(reg,run,check_name)
    passed=store.read_manifest(project,run)
    if passed['status']!='COMPLETED' or checkpoint['sha256']!=saved['sha256']:
        raise ValueError('The completed run did not preserve the interrupted checkpoint')
    result=history._read(reg,run,'diagnostics/history_result.json')
    initial_frames=[row['end_frame'] for row in baseline_result['stages']]
    if [row['end_frame'] for row in result['stages']]!=initial_frames:
        raise ValueError('Resume changed the measured frame schedule')
    differences={}
    for stage in (2,index):
        path=f'fields/stage-{stage:02d}/state.npz'
        _,a=registered_input(reg,baseline,path)
        _,b=registered_input(reg,run,path)
        with np.load(a,allow_pickle=False) as expected,np.load(b,allow_pickle=False) as actual:
            np.testing.assert_array_equal(actual['regional_cell'],expected['regional_cell'])
            left={key:expected[key] for key in ('stock_mol','water_volume_m3','water_reaction_kg','inlet','outlet','pH')}
            right={key:actual[key] for key in left}
            for target,arrays in ((left,expected),(right,actual)):
                target['aqueous_mol']=arrays['concentration_mol_L']*(1000.*arrays['water_volume_m3'][:,None])
            absolute={}
            for field,want in left.items():
                got=right[field]
                atol={'pH':1e-7,'water_volume_m3':2e-23,'water_reaction_kg':2e-19,
                      'inlet':2e-19,'outlet':2e-19}.get(field,5e-18)
                np.testing.assert_allclose(got,want,rtol=2e-8,atol=atol,err_msg=f'stage {stage} {field}')
                absolute[field]=float(np.max(np.abs(got-want)))
            differences[str(stage)]=absolute
    evidence=dict(status='PASSED',baseline=baseline,reaction=run,plan=plan_id,grid=grid,
        mpi_ranks=result['hydraulic_mpi_ranks'],native_chemistry_workers=result['native_workers'],
        interrupted_after_frame=stopped['end_frame'],interrupted_at_s=stopped['time_s'],
        completed_time_s=result['completed_time_s'],end_frames=initial_frames,
        original_checkpoint_sha256=saved['sha256'],maximum_absolute_differences=differences,
        element_max_relative_residual=result['element_max_relative_residual'],
        water_max_relative_residual=result['water_max_relative_residual'])
    store.save_diagnostic(project,run,'restart_comparison.json',evidence)
    return evidence
