"""Load one verified TNode per physical rank over the existing CoupledWorld."""
from contextlib import contextmanager
from uuid import uuid4

from .gem_system import GEMS, engine, fingerprint, require, verified


def runtime_identity(report):
    """Version, axes and libraries persist when physical partitions change."""
    return {key: value for key, value in report.items() if key not in ("rank", "communicator_size")}


def validate_reports(binding, reports, size, expected=None):
    require(size > 0 and len(reports) == size, "GEMS3K 进程回执数不符")
    system = binding["system"]
    first = runtime_identity(reports[0])
    require(first["chemistry_engine"] == GEMS and first["native_threads"] == 1
            and first["mode"] == binding["mode"] and first["system_sha256"] == binding["sha256"]
            and all(first[k] == system[k] for k in ("components", "species", "phases", "DHB", "DK")),
            "GEMS3K 实载体系与修订不一致")
    require(first.get("engine_version") and all(
        len(first.get(key, "")) == 64 and set(first[key]) <= set("0123456789abcdef")
        for key in ("engine_sha256", "bridge_sha256")), "缺少原生库指纹")
    for rank, report in enumerate(reports):
        require(report == dict(first, rank=rank, communicator_size=size),
                f"rank {rank} 实载库、体系、组分、相序或进程身份不一致")
    digest = fingerprint(first)
    require(expected is None or expected == digest, "原生库或体系与冻结的执行身份不符")
    return dict(runtime=first, runtime_sha256=digest, mpi_ranks=size)


@contextmanager
def loaded_ranks(world, spec, *, expected=None):
    """Only the coordinator enters. All ranks gather before release on errors."""
    require(world.rank == 0 and engine(spec) == GEMS, "GEMS3K 需要主进程和显式化学引擎")
    require(spec.get("transport_backend") == world.fluid_backend == "PETSc", "输运后端不匹配")
    binding = spec["gem_system"]
    verified(binding)
    config = dict(chemistry_engine=GEMS, gem_system=binding)
    from .gem_mapping import mineral_names, resolve, validate
    if "resolved_phases" in spec:
        mapping = validate(binding, spec["resolved_phases"])
        if "minerals" in spec or "gem_phase_map" in spec:
            require(resolve(binding, mineral_names(spec), spec.get("gem_phase_map")) == mapping,
                    "矿物映射与模型修订不符")
    else:
        mapping = resolve(binding, mineral_names(spec), spec.get("gem_phase_map"))
    config["resolved_phases"] = mapping
    owner = uuid4().hex
    try:
        reports = world.dispatch("gem_open", (owner, config))
        evidence = validate_reports(binding, reports, world.size, expected)
        require(evidence["runtime"].get("phase_map_sha256") == mapping["sha256"], "工作进程矿物映射不一致")
        yield evidence | dict(owner=owner, reports=reports)
    finally:
        world.dispatch("gem_close", owner)
