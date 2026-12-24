"""Publish spatial fields on demand from an accepted active or archived state."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from geochemistry.rc3.fluids import database
from geochemistry.rc3.phases import catalog
from project_results.locations import recorded_path
from . import g1_checkpoint, g1_gas_properties
from .g1_transport import MobileBasis
from .runtime_archive import CheckpointArchive, open_indexed_state
from .runtime_checkpoint import RollingStore, _fsync_dir, _write_bytes, json_bytes, verified_bytes
from .runtime_g1 import restore_partition


def _input(config, key, field):
    name = config[key]
    content = verified_bytes(recorded_path(name), config["data_sha256"][name])
    with np.load(BytesIO(content), allow_pickle=False) as arrays:
        return arrays[field]


def _piece(checkpoint, first, stop, bulk, inert, basis, solid_atoms, gas_atoms):
    rows, tags, tracer = restore_partition(checkpoint, first, stop)
    cells = [SimpleNamespace(**row) for row in rows]
    fields = g1_checkpoint.local_fields(cells, inert[first:stop], bulk[first:stop], basis,
                                        solid_atoms, gas_atoms, tags)
    if tracer is not None:
        fields.update({f"rock_sr_{key}_mol": tracer[key] for key in
                       ("dissolved", "remaining", "locked", "other")})
    return fields


def publish_fields(checkpoint, output):
    """Generate a complete, source-bound field set outside the accepted-state store."""
    config = json.loads(checkpoint.read_artifact("configuration.json"))
    model = checkpoint.manifest["metadata"]["model"]
    db = "thermoddem_v1_10"
    if database(db)[1] != model["database_sha256"]:
        raise ValueError("Result reader does not have the registered thermo database")
    bulk = _input(config, "grid_path", "bulk_m3")
    inert = _input(config, "access_path", "inert_stock_mol")
    shape = tuple(checkpoint.manifest["shape_zyx"])
    if bulk.shape != shape or inert.shape[0] != checkpoint.cells:
        raise ValueError("Runtime result fields do not match the checked geometry")
    basis = MobileBasis(tuple(config["components"][4:]))
    if list(basis.names) != config["components"]:
        raise ValueError("Runtime result fields do not match the native component basis")
    keys = ("H", "O", "charge_eq", *basis.elements)
    phases = config["equilibrium_phases"]
    gases = g1_gas_properties.GASES
    phases_db = catalog(db)
    solid_atoms = np.array([[phases_db[p]["elements"].get(key, 0.) for key in keys] for p in phases])
    gas_atoms = np.array([[phases_db[g]["elements"].get(key, 0.) for key in keys] for g in gases])
    with np.load(BytesIO(checkpoint.read_artifact("initial_minerals.npz")), allow_pickle=False) as arrays:
        initial = arrays["minerals_mol"]
    pieces = [_piece(checkpoint, block["first"], block["stop"], bulk.ravel(), inert,
                     basis, solid_atoms, gas_atoms) for block in checkpoint.manifest["blocks"]]
    state = checkpoint.manifest["metadata"]["acceptance"]
    output = Path(output).resolve()
    if output.is_relative_to(checkpoint.directory.parent.resolve()) or output.exists():
        raise ValueError("Publish into a new directory outside the checkpoint store")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fields-", dir=output.parent) as tmp:
        pending = Path(tmp) / "result"
        pending.mkdir()
        fields_path = pending / "fields.npz"
        receipt = g1_checkpoint.write_fields(fields_path, pieces, shape, state["temperature_C"],
                                             phases, gases, keys, initial)
        with fields_path.open("r+b") as f:
            os.fsync(f.fileno())
        receipt["field_path"] = "fields.npz"
        faces = checkpoint.read_artifact("applied_faces.npz")
        _write_bytes(pending / "applied_faces.npz", faces)
        document = {"schema": "frreact.runtime-spatial-result/1",
                    "checkpoint": checkpoint.manifest["id"],
                    "checkpoint_sha256": sha256(json_bytes(checkpoint.manifest)).hexdigest(),
                    "shape_zyx": list(shape), "clock_s": checkpoint.manifest["clock_s"],
                    "transport_interval": state["geologic_clock"],
                    "faces_sha256": sha256(faces).hexdigest(), **receipt}
        _write_bytes(pending / "result.json", json_bytes(document))
        _fsync_dir(pending)
        pending.rename(output)
        _fsync_dir(output.parent)
    return document


def publish_interface_package(package, output, *, clock_s=None, archive_index=None):
    """Read the accepted dual-water state without opening a native solver."""
    from . import interface_checkpoint, interface_package

    package, output = Path(package).resolve(), Path(output).resolve()
    if output.is_relative_to(package) or output.exists():
        raise ValueError("Publish into a new directory outside the interface package")
    index, data = interface_package.load(package)
    if clock_s is None:
        clock_s = index["stages"][-1]["clock_s"]
    checkpoint = (interface_package.open_state(package,index,clock_s) if archive_index is None
                  else open_indexed_state(archive_index,clock_s=clock_s,model=index["model"]))
    clock_s = checkpoint.manifest["clock_s"]
    model = index["model"]
    state = interface_checkpoint.read(checkpoint, model)
    interface_checkpoint.applied_faces(checkpoint)
    header = checkpoint.manifest["metadata"]
    shape = tuple(checkpoint.manifest["shape_zyx"])
    bulk = data["source"]["bulk_m3"]
    if bulk.shape != shape or not np.all(np.isfinite(bulk) & (bulk > 0.)):
        raise ValueError("Portable spatial fields do not match the accepted coarse grid")
    layout = state.layout
    fine = state.fine_layout()
    volume = fine.aggregate(fine.volume_m3).reshape(shape)
    concentration = state.concentration_mol_L
    domains = layout.snapshot()
    if state.mobile_routing is not None:
        concentration = state.mobile_routing.expand(layout,concentration)
        domains.update(pressure_to_mobile_owner=state.mobile_routing.owners.reshape(shape),
                       interface_fine_cell_ids=layout.film_ids)
    if state.throat_stock_mol is not None:
        domains.update(throat_mineral_mol=state.throat_stock_mol.reshape(*shape,-1),
                       throat_capacity_m3=state.throat_capacity_m3.reshape(shape),
                       throat_mineral_names=model['ct_throat']['phases'])
    components = concentration * (1e3 * fine.volume_m3[:, None])
    minerals = state.class_stock_mol.sum(axis=1)
    initial = data["materials"].stock.sum(axis=1)

    coordinates = data["grid"]["native_coordinates"]
    spacing = np.asarray(coordinates["spacing"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fields-", dir=output.parent) as tmp:
        pending = Path(tmp) / "result"
        pending.mkdir()
        with (pending / "fields.npz").open("x+b") as stream:
            np.savez_compressed(stream, **domains, axis_order="ZYX",
                shape_zyx=shape, origin_xyz_m=coordinates["origin"],
                low_corner_xyz_m=np.asarray(coordinates["origin"])-.5*spacing,
                spacing_xyz_m=spacing*data["grid"]["factor"], direction_xyz=coordinates["direction"],
                component_names=model["components"], class_ids=model["classes"], mineral_names=model["phases"],
                domain_concentration_mol_L=state.concentration_mol_L, domain_solvent_kg=state.solvent_kg,
                aqueous_component_mol=fine.aggregate(components).reshape(*shape, -1),
                liquid_volume_m3=volume, porosity=volume/bulk, pressure_Pa=state.pressure_Pa.reshape(shape),
                class_K_m2=state.class_permeability_m2.reshape(*shape, -1),
                class_pore_m3=state.class_pore_m3.reshape(*shape, -1),
                mineral_mol=minerals.reshape(*shape, -1), mineral_change_from_import_mol=(minerals-initial).reshape(*shape, -1))
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            field_hash = file_digest(stream, "sha256").hexdigest()
        faces = checkpoint.read_artifact("applied-faces.npz")
        _write_bytes(pending / "applied_faces.npz", faces)
        document = dict(schema="frreact.runtime-spatial-result/1", model_scope=header["scope"],
            checkpoint=checkpoint.manifest["id"], checkpoint_sha256=sha256(json_bytes(checkpoint.manifest)).hexdigest(),
            shape_zyx=list(shape), clock_s=clock_s, view_direction="-x toward +x", field_path="fields.npz",
            coordinate_evidence=coordinates["evidence"],
            field_sha256=field_hash, faces_sha256=sha256(faces).hexdigest(),
            transport_interval=dict(end_s=clock_s, duration_s=header["checks"]["physical_interval_s"],
                                    fluid=header["fluid"], substeps=model["transport_substeps"]),
            face_scope="Actual faces used by the last accepted transport interval",
            interface_count=len(layout.cells),mobile_reservoir_count=layout.n_mobile)
        _write_bytes(pending / "result.json", json_bytes(document))
        _fsync_dir(pending)
        pending.rename(output)
        _fsync_dir(output.parent)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("output", type=Path)
    reader = parser.add_mutually_exclusive_group()
    reader.add_argument("--archived-id", help="Read an immutable G1 archived state by ID")
    reader.add_argument("--interface-package", action="store_true", help="Read a portable dual-water model package")
    parser.add_argument("--clock-s", type=float, help="Select a packaged interface checkpoint by physical clock")
    parser.add_argument("--archive-index",type=Path,
                        help="Read a verified archived interface state with the packaged static model")
    args = parser.parse_args()
    if args.interface_package:
        result = publish_interface_package(args.store,args.output,clock_s=args.clock_s,archive_index=args.archive_index)
        print(json.dumps(result, ensure_ascii=False))
        return
    if args.clock_s is not None or args.archive_index is not None:
        parser.error("--clock-s and --archive-index require --interface-package")
    if args.archived_id:
        checkpoint = CheckpointArchive(args.store).open(args.archived_id)
    else:
        checkpoint, _ = RollingStore(args.store).recover(verify=False)
    print(json.dumps(publish_fields(checkpoint, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
