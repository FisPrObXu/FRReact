"""Cold restart of a closed mobile/film pair with finite calcite and two daily updates."""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"frreact_core"))
from geochemistry.rc3.reaction import ReactionModule, Scaling
from geochemistry.rc3.runtime import candidate_runtime
from geochemistry.v250.implicit_transport import ImplicitTransport
from geochemistry.v250.interface_domains import Layout
from geochemistry.v250.runtime_checkpoint import RollingStore, json_bytes

DAY = 86400
DATABASE = "5b80d45c989cd1db7aab485e198321ba550d5902be8097c8be26d85ba03da278"
PATCH = "0f602cc4eea6e89fa5505997ef73bc4683d11a3ad23b937560ec8fcc5550b326"
UPSTREAM = "4d165c23c8e1c7223d7d74b82fd1a812431da4ab28ffbd6d4481cd868f9c8623"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def setup(runtime, database):
    raw = database.read_bytes()
    require(sha256(raw).hexdigest() == DATABASE, "Expected phreeqcrm 0.0.20 database/phreeqc.dat")
    # This source uses Windows-1252 for comments only. Keep every input token unchanged.
    require(all(line.split(b"#",1)[0].isascii() for line in raw.splitlines()), "Unexpected data encoding")
    database = Path.cwd()/"phreeqc.dat"
    database.write_bytes(raw.decode("cp1252").encode("utf-8"))
    require(candidate_runtime(ROOT, runtime_directory=runtime) == runtime, "Missing runtime manifest")
    build = json.loads((runtime/"runtime_manifest.json").read_bytes())
    require(build["upstream_sha256"] == UPSTREAM and build["patch_sha256"] == PATCH, "Unexpected build inputs")
    sys.path.insert(0, str(runtime))
    empty = np.empty(0, dtype=int)
    grid = SimpleNamespace(water_m3=np.array([1.e-6]), internal_from=empty, internal_to=empty,
        internal_q_m3_s=np.empty(0), boundary_cell=empty, boundary_face=np.empty(0, dtype=str),
        boundary_outward_q_m3_s=np.empty(0), diffusion_endpoints=np.empty((0,2), dtype=int),
        diffusion_m3_s=np.empty(0))
    layout = Layout.create(grid.water_m3, [3.e-7], [2.e-4], thickness_m=1.e-3,
        diffusivity_m2_s=1.e-11, distance_m=1.e-3, max_water_fraction=.25)
    water = layout.volume_m3
    scale = Scaling.create(2*water, water, 2.)
    recipes = [dict(recipe_id=name, database_id="phreeqc_dat", temperature_C=25.,
                    absolute_pressure_Pa=101325., pH=7., pe=4., charge_balance_component="Cl", solution_units="mol/L",
                    analytical_component_totals=dict(Ca=1.e-6, C=1.e-6, Na=salt, Cl=salt))
               for name,salt in (("mobile",.002),("film",.0002))]
    stock = np.array([[0.],[2.e-7]])
    engine = ReactionModule("phreeqc_dat", recipes, ["mobile","film"], scale,
        ["Calcite"], stock, np.zeros_like(stock), [{},{"Calcite":dict(reaction_mode="equilibrium")}],
        stock_units=0, component_h2o=True, database_override=(database,sha256(database.read_bytes()).hexdigest()))
    require(engine.engine_sha256 == build["files"][build["extension"]], "Loaded a different extension")
    transport = ImplicitTransport(layout.graph(grid), {"unused":engine.concentration()[0]}, {},
                                  2*DAY, substeps=8, correct_component_roundoff=False)
    return engine, transport


def totals(engine, concentration, calcite):
    # One mole of calcite contains one mole each of calcium and carbon.
    aq = engine.scaling.water_L @ concentration
    return {k:float(aq[engine.components.index(k)] + (calcite if k in ("Ca","C") else 0.))
            for k in ("Ca","C","Na","Cl","Charge")}


def snapshot(state):
    return [dict(cell=i, concentration_mol_L=c.tolist(), pH=float(state["pH"][i]),
                 calcite_mol=float(state["stock_mol"][i,0])) for i,c in enumerate(state["c"])]


def balance(engine, state, model):
    after = totals(engine,state["c"],state["stock_mol"].sum())
    for key, before in model["initial_mol_or_eq"].items():
        # Regression checks for this closed numerical fixture only.
        np.testing.assert_allclose(after[key],before,rtol=1.e-10,atol=1.e-17)
    require(state["stock_mol"][0,0] == 0. and state["stock_mol"][1,0] >= 0., "Invalid stock")


def save(store, model, engine, state, parent=None):
    balance(engine,state,model)
    with TemporaryDirectory() as scratch:
        directory = Path(scratch)/"native"
        engine.checkpoint(directory)
        data = {f.name:f.read_bytes() for f in directory.iterdir()}
    point = store.commit(shape=(1,1,2), clock_s=engine.time, metadata=dict(model=model),
                         cells=snapshot(state), artifacts=data, parent=parent)
    point.verify()
    return point.manifest["id"]


def reopen(store, model, engine, day):
    point, errors = store.recover()
    require(not errors and point.manifest["metadata"]["model"] == model
            and point.manifest["clock_s"] == day*DAY, "Damaged, incompatible or unexpected parent")
    with TemporaryDirectory() as scratch:
        for name in ("engine.raw","checkpoint.json"):
            (Path(scratch)/name).write_bytes(point.read_artifact(name))
        engine.restore(scratch)
        raw = engine.dump_native(Path(scratch)/"reopened.raw").decode()
    # The only pure phase is in reactor 1. Read the restored native values
    # directly, without introducing a further reaction step.
    ph = [float(x) for x in re.findall(r"(?m)^\s*-pH\s+(\S+)", raw)]
    stock, = re.findall(r"(?m)^\s*-moles\s+(\S+)", raw)
    require(re.findall(r"(?m)^\s*-component\s+(\S+)", raw) == ["Calcite"]
            and re.findall(r"(?m)^\s*EQUILIBRIUM_PHASES_RAW\s+(\d+)", raw) == ["1"],
            "Unexpected mineral location")
    require(engine.time == day*DAY, "Native time differs")
    rows = list(point.read_cells())
    np.testing.assert_allclose(ph,[r["pH"] for r in rows],rtol=1.e-12,atol=0.)
    np.testing.assert_allclose([0.,float(stock)/engine.scaling.factor[1]],
                               [r["calcite_mol"] for r in rows],rtol=1.e-12,atol=0.)
    np.testing.assert_allclose(engine.concentration(),[r["concentration_mol_L"] for r in rows],
                               rtol=1.e-8, atol=1.e-25)
    return point.manifest["id"], rows


def run(args, world):
    engine, transport = setup(args.runtime, args.database)
    try:
        initial = totals(engine,engine.concentration(),engine.initial_stock.sum())
        code = {"example":sha256(Path(__file__).read_bytes()).hexdigest()}
        for name, module in tuple(sys.modules.items()):
            if name.startswith("geochemistry.") or name == "solver_build_identity":
                path = getattr(module,"__file__",None)
                if path:
                    path = Path(path).resolve()
                    require(path.is_relative_to(ROOT/"frreact_core"), "External FRReact module")
                    code[name] = sha256(path.read_bytes()).hexdigest()
        model = dict(**engine.identity(), initial_mol_or_eq=initial, source_database_sha256=DATABASE,
                     engine_sha256=engine.engine_sha256, implementation_sha256=sha256(json_bytes(code)).hexdigest(),
                     numpy=np.__version__, scipy=scipy.__version__, backend="PETSc" if world else "SciPy",
                     petsc=world.petsc.Sys.getVersion() if world else None, ranks=world.size if world else 1)
        model = json.loads(json_bytes(model))
        store = RollingStore(args.output)
        if args.action in ("start","continuous"):
            args.output.mkdir()
            state = engine.run(engine.concentration(), 0., 0.)
            parent = save(store,model,engine,state)
        else:
            parent, rows = reopen(store,model,engine,1 if args.action=="resume" else 2)
        target = DAY if args.action=="start" else 2*DAY
        while engine.time < target:
            before = engine.concentration()
            mixed, imported, exported = transport.step(before, engine.time, DAY)
            np.testing.assert_array_equal(imported, np.zeros_like(imported))
            np.testing.assert_array_equal(exported, np.zeros_like(exported))
            state = engine.run(mixed, engine.time+DAY, DAY)
            parent = save(store,model,engine,state,parent)
            rows = snapshot(state)
        if world and args.action != "verify":
            require(world.records and all(r["ranks"] == world.size for r in world.records), "No PETSc solve")
        final = totals(engine,engine.concentration(),sum(row["calcite_mol"] for row in rows))
        return dict(initial=initial, final=final, action=args.action, clock_s=engine.time, model=model, cells=rows,
                    head=parent, equations=world.records if world else [])
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start","resume","verify","continuous"])
    for name in ("database","runtime","output"):
        parser.add_argument("--"+name, type=lambda p:Path(p).resolve(), required=True)
    parser.add_argument("--petsc",action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as work, chdir(work):
        if args.petsc:
            from mpi4py import MPI
            from geochemistry.v250.petsc_coupling import CoupledWorld
            world = CoupledWorld(MPI.COMM_WORLD)
            require(world.size == 2 and world.petsc.Sys.hasExternalPackage("superlu_dist"),
                    "Use two MPI ranks and PETSc with SuperLU_DIST")
            world.transport_method = "superlu-dist-local"
            if world.rank:
                world.serve()
                return
            try:
                with world.activate():
                    result = run(args,world)
            finally:
                world.dispatch("stop")
        else:
            result = run(args,None)
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
