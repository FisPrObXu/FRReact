"""Freeze or execute an isolated finite-inventory batch through FRReact workers."""
import argparse
import json
from pathlib import Path

from ..core.chemistry import review, check_review
from geochemistry.v250.exchange_model import validate_input, validate_model, library_binding
from geochemistry.v250.gem_system import GEMS, PHREEQC, register, fingerprint, require


def freeze(model, selection):
    validate_model(model)
    spec = dict(model, minerals=[dict(name="Calcite")])
    spec["stages"] = [dict(stage, temperature_C=model["temperature_C"], pressure_Pa=model["pressure_Pa"])
                      for stage in model["stages"]]
    if isinstance(selection, str):
        spec.update(chemistry_engine=PHREEQC, database_id=selection)
        from geochemistry.v250.exchange_model import phreeqc_digest
        database_sha = phreeqc_digest(selection, model)
    else:
        database_sha = selection["sha256"]
        choice = dict(phase="Calcite",species="Cal",role="equilibrium",basis="CalcColumn pure CaCO3")
        spec.update(chemistry_engine=GEMS, gem_system=selection,
                    gem_phase_map=dict(system_sha256=database_sha,entries={"Calcite":choice}))
    binding = review(spec, revision=fingerprint(model))
    check_review(binding)
    data = dict(schema="frreact.exchange-input/1", model=model, review=binding,
                database_sha256=database_sha, libraries=library_binding(spec))
    record = dict(input=data, sha256=fingerprint(data))
    validate_input(record)
    return record


def save(path, obj):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(obj,stream,allow_nan=False,ensure_ascii=False,indent=2)
        stream.write("\n")


def batch_input(panel, database):
    """Use only the UI selection, never a specimen's A0 or current mineral inventory."""
    template = Path(__file__).resolve().parents[2]/"frreact_core/tests/fixtures/carbonate_exchange.json"
    model = json.loads(template.read_bytes())
    kind = panel.selector.currentText()
    require(kind in (GEMS,PHREEQC) and panel.transport.currentData() in (None,"PETSc"),
            "基准仅支持 PETSc 和明确的化学引擎")
    if kind == GEMS:
        require(panel.binding, "选择方解石温压表体系")
        database = dict(panel.binding, source=panel.source.text().strip(), mode=panel.mode.currentData())
    require(database, "请选择基准使用的数据库或体系")
    return freeze(model,database)


def export_batch(parent, panel, database):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    try:
        name, _ = QFileDialog.getSaveFileName(parent,"独立合成基准 · 仅导出，不替换样品",
                    panel.selector.currentText()+"-calcite.json","JSON (*.json)")
        if name:
            save(Path(name),batch_input(panel,database))
    except (ImportError,OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
        QMessageBox.warning(parent,"无法生成换液基准",str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    prepare = actions.add_parser("freeze")
    prepare.add_argument("model",type=Path)
    prepare.add_argument("output",type=Path)
    systems = prepare.add_mutually_exclusive_group(required=True)
    systems.add_argument("--database")
    systems.add_argument("--system", type=Path)
    prepare.add_argument("--source")
    prepare.add_argument("--mode", choices=["AIA","SIA"])
    run = actions.add_parser("run")
    run.add_argument("input",type=Path)
    run.add_argument("store",type=Path)
    run.add_argument("receipt",type=Path)
    run.add_argument("--through", type=int)
    run.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if args.action == "freeze":
        require(args.system or not (args.mode or args.source), "Unexpected GEMS settings")
        selection = args.database or register(args.system,args.source,args.mode or "AIA")
        save(args.output,freeze(json.loads(args.model.read_bytes()),selection))
        return
    from mpi4py import MPI
    from geochemistry.v250.petsc_coupling import CoupledWorld
    from geochemistry.v250.exchange_history import execute
    world = CoupledWorld(MPI.COMM_WORLD)
    if world.rank:
        world.serve()
        return
    with world.activate():
        try:
            require(not args.receipt.exists() and args.receipt.parent.is_dir(), "Choose a new receipt")
            record = json.loads(args.input.read_bytes())
            receipt = execute(world,record,args.store,resume=args.resume,through=args.through)
            save(args.receipt,receipt)
        finally:
            world.dispatch("stop")


if __name__ == "__main__":
    main()
