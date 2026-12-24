"""MPI actions for one content-addressed, author-defined CT experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import os
import sys

from project_results.store import _write_json, sha256_file
from transport_runtime.contract import read, checked_contract, now, ROOT, DRIVER
from transport_runtime.identity import fingerprint
from transport_runtime.native_libraries import libraries


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources(contract):
    return {Path(k).name: h for k,h in contract['files'].items() if k.endswith('.py')
            and (ROOT/k).parent in (DRIVER, ROOT/'frreact_core/geochemistry/v250')}


def plan_for(package, a0, experiment, binding):
    """Bind the actual saved stage list to the common adaptive continuation API."""
    from transport_runtime.adaptive import initial_checkpoint, interface_package
    require(sha256_file(package/"package.json") == a0["package_sha256"], "A0 package changed")
    index, data = interface_package.load(package)
    parent = initial_checkpoint(package, index)
    parent.verify()
    require(parent.manifest["id"] == a0["checkpoint"] and parent.manifest["clock_s"] == 0.
            and sha256_file(parent.directory/"manifest.json") == a0["checkpoint_sha256"]
            and tuple(parent.manifest["shape_zyx"]) == data["source"]["bulk_m3"].shape
            and data["grid"]["geohistory_input"]["specimen_sha256"] == fingerprint(experiment)
            and "ct_throat" in data, "A0 is not the frozen experiment parent")
    return assemble(package, a0, experiment["model"], binding, data, parent)


def assemble(package, a0, model, binding, data, parent):
    from transport_runtime.contract import LIMITS, ADVANCE_FRACTION
    from transport_runtime.adaptive import layout_for, timestep
    clock = 0.
    windows = []
    for stage in model["stages"]:
        name = stage["fluid"]
        duration = stage["duration_s"]
        end = clock + duration
        recipe = data["config"]["chemistry"]["fluids"][name]
        require(name in data["vectors"] and end-clock >= LIMITS["minimum_s"] and math.isfinite(end)
                and recipe["temperature_C"] == stage["temperature_C"]
                and recipe["prepared_solution_sha256"] == stage["prepared_solution_sha256"],
                "Unbound fluid, duration or temperature")
        windows.append(dict(fluid=name, start_s=clock, end_s=end, temperature_C=stage["temperature_C"]))
        clock = end
    require(windows, "No experiment stages")
    flow = model["boundary"]["inlet_flow_m3_s"]
    require(flow == data["target_inlet_m3_s"] and flow > 0., "Mismatched discharge")
    fraction = ADVANCE_FRACTION
    pore = a0["equilibrated_liquid_m3"]
    limit = max(2, math.ceil(LIMITS["maximum_s"]*flow/(fraction*pore))+1)
    start = dict(checkpoint=a0["checkpoint"], clock_s=0., checkpoint_sha256=a0["checkpoint_sha256"])
    data.update(continuation_origin=start, shared_body_capacity=True, native_mode_recovery=True,
                batched_transport_lu=True, implementation_source_sha256=binding["sources"],
                transport_deployment_sha256=fingerprint(binding),
                stage_windows=[dict(start_s=w["start_s"], end_s=w["end_s"]) for w in windows],
                start_layout=layout_for(data, data["materials"], data["parent"]["water_volume_m3"]))
    policy = timestep.acceptance(timestep.RESEARCH)
    plan = dict(schema="frreact.adaptive-interface-continuation/1", package=str(package),
        package_sha256=a0["package_sha256"], parent=start, schedule=windows, clock=LIMITS,
        acceptance_mode=policy["mode"], coupling_strategy="sequential_snia",
        transport_policy=policy["transport"] | dict(advance_fraction=fraction, maximum_substeps=limit),
        step_control=dict(policy["control"]), step_change_limits=timestep.CHANGE_LIMITS,
        temporal_error_limits=timestep.ERROR_LIMITS, independent_flow_case=dict(target_inlet_m3_s=flow,
            basis="prescribed Darcy total inlet at both pressure baths", source_package=str(package),
            initial_pore_m3=pore),
        stage_endpoints=dict(schema="frreact.adaptive-stage-endpoints/1", align_minimum_step=True,
                             reporting_origin_s=0.),
        reference_backend=None, requested_backend="PETSc", campaign_role="ct_experiment",
        task_id=binding["task_id"], transport_ksp=binding["transport"],
        implementation_source_sha256=binding["sources"], registration_sha256=fingerprint(binding))
    return data, parent, plan


def coordinate(world, root, binding, action, stage):
    from transport_runtime.adaptive import run, verify_checkpoint
    from geochemistry.v250.runtime_archive import CheckpointArchive
    from transport_runtime.slot import PAUSE, head
    folder = root/"run"
    initial = root/"initial"
    require(sha256_file(initial/"source.json") == binding["input_sha256"]
            and sources(checked_contract()) == binding["sources"]
            and sha256_file(initial/"a0.json") == os.environ["FRREACT_CT_PARENT_SHA"],
            "Changed CT experiment input, A0 or implementation")
    data, parent, plan = plan_for(initial/"package", read(initial/"a0.json"),
                                  read(initial/"source.json"), binding)
    world.transport_method = binding["transport"]
    world.component_groups = binding["resources"]["component_groups"]
    world.mobile_rows = data["source"]["bulk_m3"].size
    clock, current = head(folder)
    win = plan["schedule"][stage-1]
    identity = os.environ["FRREACT_LAUNCH_ID"]
    info = dict(launch_id=identity, action=action, stage=stage, start_clock_s=clock,
                input_sha256=binding["input_sha256"], parent=current or parent.manifest["id"],
                mpi_ranks=world.size, transport_method=world.transport_method,
                component_groups=world.component_groups, loaded_libraries=binding["libraries"],
                plan_sha256=fingerprint(plan), started_at=now())
    world.dispatch("begin_measurement")
    try:
        if action == "advance":
            require(win["start_s"] <= clock < win["end_s"], "Advance stage mismatch")
            run(data, parent, plan, folder, until_stage=stage,
                stop_requested=lambda: PAUSE.exists() or (root/"pause-after-commit").exists())
            require(world.records, "Missing PETSc equations")
        else:
            require(action == "verify" and read(folder/"adaptive-plan.json") == plan, "Changed plan")
            dest = folder/"milestones"
            marker = read(dest/f"stage-{stage}.json")
            point = CheckpointArchive(dest/"states").open(marker["checkpoint"])
            point.verify()
            require(marker["elapsed_s"] == win["end_s"] == point.manifest["clock_s"]
                    and point.manifest["metadata"]["fluid"] == win["fluid"]
                    and sha256_file(point.directory/"manifest.json") == marker["checkpoint_sha256"],
                    "Invalid endpoint")
            verify_checkpoint(data, point, folder, dest/f"stage-{stage}-reopened-native.json")
            info["verified_checkpoint"] = marker["checkpoint"]
        info.update(status="passed", end_clock_s=head(folder)[0])
    except BaseException as exc:
        info.update(status="failed", error=str(exc))
        raise
    finally:
        info.update(finished_at=now(), resources=world.dispatch("resources"), equations=world.records)
        _write_json(folder/f"{action}-{identity}.json", info)


def main():
    from mpi4py import MPI
    from geochemistry.v250.petsc_transport_condensed import CondensedTransportWorld
    action, number, path = sys.argv[1:]
    root = Path(path).resolve()
    path = root/"retry-binding.json"
    if not path.exists():
        path = root/"binding.json"
    binding = read(path)
    require(os.environ.get("FRREACT_LAUNCHER_HOLDS_SLOT") == "1"
            and os.environ.get("FRREACT_SLOT_TASK") == binding["task_id"]
            and sha256_file(path) == os.environ.get("FRREACT_CT_BINDING_SHA")
            and MPI.COMM_WORLD.size == binding["resources"]["mpi_ranks"], "Missing CT slot or binding")
    world = CondensedTransportWorld(MPI.COMM_WORLD)
    error = None
    try:
        libraries(binding["libraries"])
        require(world.petsc.Sys.hasExternalPackage("superlu_dist"), "Missing SuperLU_DIST")
    except Exception as exc:
        error = f"rank {world.rank}: {exc}"
    failures = list(filter(None, MPI.COMM_WORLD.allgather(error)))
    require(not failures, failures)
    with TemporaryDirectory(prefix="frreact-ct-rank-") as temp:
        previous = Path.cwd()
        os.chdir(temp)
        try:
            if world.rank:
                world.serve()
            else:
                try:
                    with world.activate():
                        coordinate(world, root, binding, action, int(number))
                finally:
                    world.dispatch("stop")
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
