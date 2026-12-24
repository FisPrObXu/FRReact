"""MPI coordinator for complete aqueous replacement and the two-generation store."""
from .exchange_model import validate_input
from .gem_ranks import runtime_identity, validate_reports
from .gem_system import GEMS, engine, fingerprint, require
from .runtime_checkpoint import RollingStore


def execute(world, record, root, *, resume=False, through=None):
    require(world.rank == 0 and world.fluid_backend == "PETSc", "Expected PETSc coordinator")
    model, spec = validate_input(record)
    n = len(model["initial_calcite_mol"])
    require(0 < world.size <= n, "Use at most one rank per logical cell")
    blocks = [list(range(n*i//world.size, n*(i+1)//world.size)) for i in range(world.size)]
    store = RollingStore(root)
    if resume:
        cp, damaged = store.recover()
        require(not damaged, "Damaged HEAD requires explicit review")
        old = cp.manifest["metadata"]
        require(old["model"]["input_sha256"] == record["sha256"] and cp.cells == n,
                "Different model, engine or grid")
        first = old["completed"]
        require(cp.manifest["clock_s"] == sum(s["duration_s"] for s in model["stages"][:first]),
                "Unexpected checkpoint clock")
        parent, rows = cp.manifest["id"], list(cp.read_cells())
    else:
        require(not store.root.exists(), "Choose a new directory or explicitly resume")
        first, parent, rows = 0, None, []
    end = len(model["stages"]) if through is None else through
    require(first < end <= len(model["stages"]), "No pending stage in the requested interval")
    world.dispatch("begin_measurement")
    try:
        reports = world.dispatch("exchange_open", record, blocks)
        common = runtime_identity(reports[0])
        required = {"engine_version","engine_sha256",
                    "bridge_sha256" if engine(spec) == GEMS else "patch_sha256"}
        require(set(record["input"]["libraries"]) == required, "Incomplete runtime binding")
        if engine(spec) == GEMS:
            validate_reports(spec["gem_system"],reports,world.size)
            require(common["phase_map_sha256"] == spec["resolved_phases"]["sha256"], "Wrong phase map")
        else:
            require(common["database_sha256"] == record["input"]["database_sha256"]
                    and common["chemistry_engine"] == engine(spec) and common["native_threads"] == 1
                    and len(common["engine_sha256"]) == 64, "Wrong native RM binding")
        require(all(r == dict(common, rank=i, communicator_size=world.size) for i,r in enumerate(reports)),
                "Native worker mismatch")
        identity = dict(schema="frreact.exchange-history/1", input_sha256=record["sha256"],
                        chemistry_engine=engine(spec), transport_backend=world.fluid_backend,
                        runtime=common, model_sha256=fingerprint(model))
        if resume:
            require(old["model"] == identity, "Native binding changed since checkpoint")
        events = []
        for i in range(first,end):
            parts = [[rows[j] for j in span] if i else [] for span in blocks]
            # All-rank errors unwind via finally. No worker state survives a rejected candidate.
            replies = world.dispatch("exchange_trial", i, parts)
            candidate = [r for rank in replies for r in rank]
            require([r["cell"] for r in candidate] == list(range(n)), "Incomplete worker coverage")
            clock = sum(s["duration_s"] for s in model["stages"][:i+1])
            cp = store.commit(shape=(1,1,n), clock_s=clock, cells=candidate, artifacts={},
                              metadata=dict(model=identity, completed=i+1, reports=reports,
                                            ownership=blocks, boundary=model["stages"][i]), parent=parent)
            cp.verify()
            events.append(dict(stage=i+1, clock_s=clock, parent=parent, id=cp.manifest["id"],
                               results=[row["result"] for row in candidate]))
            parent,rows = cp.manifest["id"], candidate
        return dict(model=identity, reports=reports, ownership=blocks, events=events,
                    resumed=resume, resources=world.dispatch("resources"))
    finally:
        world.dispatch("exchange_close")
