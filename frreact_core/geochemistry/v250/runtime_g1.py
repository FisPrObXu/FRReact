"""Read a registered native G1 checkpoint into the rank-independent runtime store."""

from hashlib import sha256
from io import BytesIO
import argparse
from contextlib import ExitStack
import gzip
import json
import math
from pathlib import Path
import re

import numpy as np

from project_results.locations import recorded_path
from project_results.workflow import local_file
from . import charge_policy, g1_checkpoint, inlet_sources
from .runtime_checkpoint import RollingStore, json_bytes, verified_bytes, write_block


_SR_FIELDS = ("dissolved", "remaining", "locked", "other", "ratio")
_VOLUME_LIMIT_V1 = 5e-8  # The original G1 native restart gate.


def _registered(run, relative, files, declared=None):
    digest = files[relative]
    if declared is not None and digest != declared:
        raise ValueError(f"Native state and result registry disagree about {relative}")
    return local_file(run, relative), digest


def _load_npz(member):
    path, digest = member
    with np.load(BytesIO(verified_bytes(path, digest)), allow_pickle=False) as packed:
        return {key: packed[key] for key in packed.files}


def _records(run, state, files, metadata):
    n = state["cells"]
    cursor = 0
    inlet_total = np.zeros(len(inlet_sources.LABELS))
    tracer_total = np.zeros(len(_SR_FIELDS))
    tracer_out = metadata["legacy_sr_out_by_span"]
    for shard in state["shards"]:
        start, stop = shard["span"]
        if start != cursor or not start < stop <= n:
            raise ValueError("Native shard ownership does not cover the original grid")
        lookup = lambda spec: _registered(run, "fields/g1_native/" + spec["archive"],
                                          files, spec["sha256"])
        inlet = _load_npz(lookup(shard["inlet_sources"])) if metadata["has_inlet_labels"] else None
        sr = _load_npz(lookup(shard["rock_sr_tracer"])) if metadata["has_passive_sr"] else None
        if inlet is not None:
            kg = inlet["kg"]
            if (tuple(inlet["labels"]) != inlet_sources.LABELS
                    or kg.shape != (stop - start, len(inlet_sources.LABELS))
                    or np.any(~np.isfinite(kg) | (kg < -1e-25))):
                raise ValueError("Invalid native inlet-label stock or basis")
            inlet_total += kg.sum(axis=0)
        if sr is not None:
            out = float(sr["cumulative_out"])
            if not math.isfinite(out) or out < 0.:
                raise ValueError("Invalid native cumulative Sr outflow")
            tracer_out.append({"span": [start, stop], "mol": out})
            for col, key in enumerate(_SR_FIELDS):
                datum = sr[key]
                if datum.shape != (stop - start,) or np.any(~np.isfinite(datum) | (datum < 0.)):
                    raise ValueError(f"Invalid native Sr {key} data")
                tracer_total[col] += datum.sum()
        path, digest = lookup(shard)
        packed = verified_bytes(path, digest)
        rows = gzip.decompress(packed).splitlines()
        if len(rows) != stop - start:
            raise ValueError("Native chemistry archive has incomplete coverage")
        for offset, line in enumerate(rows):
            native = json.loads(line)
            cell = start + offset
            if type(native.get("cell")) is not int or native["cell"] != cell:
                raise ValueError("Native G1 cell order differs from its documented range")
            pore, liquid, gas = (native[key] for key in ("pore", "liquid", "gas_volume"))
            if (not all(math.isfinite(v) for v in (pore, liquid, gas))
                    or pore <= 0. or liquid <= 0. or gas < 0.
                    or abs((liquid + gas) / pore - 1.) > _VOLUME_LIMIT_V1):
                raise ValueError(f"Legacy pore closure failed for cell {cell}")
            if (not native["raw"] or not math.isfinite(native["pressure"]) or native["pressure"] <= 0.
                    or not all(math.isfinite(v) and v >= 0. for v in (*native["mineral"], *native["gas"]))):
                raise ValueError(f"Invalid legacy chemistry state in cell {cell}")
            if inlet is not None:
                native["inlet_kg"] = inlet["kg"][offset].tolist()
            if sr is not None:
                native["rock_sr"] = {key: float(sr[key][offset]) for key in _SR_FIELDS}
            yield native
        cursor = stop
    if cursor != n:
        raise ValueError("Incomplete coverage of native chemistry cells")
    if metadata["has_inlet_labels"]:
        np.testing.assert_allclose(inlet_total, state["framework_checkpoint"]["budget"]["inlet_label_stock_kg"],
                                   rtol=2e-9, atol=1e-19)
    if metadata["has_passive_sr"]:
        ledger = state["connected"]["passive_rock_sr"]
        actual = [*tracer_total[:4], math.fsum(row["mol"] for row in tracer_out)]
        expected = [ledger[k] for k in ("dissolved_mol", "remaining_active_host_mol",
                    "inaccessible_feldspar_mol", "retained_other_mol", "cumulative_out_mol")]
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=1e-21)
        total = ledger["initial_rock_sr_mol"]
        if abs(math.fsum(actual) - total) > 2e-9 * total + 1e-19:
            raise ValueError("Legacy passive Sr does not close its initial inventory")


def model_identity(cfg):
    model = {k: cfg[k] for k in ("geometry", "database_sha256", "engine_sha256",
                                 "numerical_policy", "components", "equilibrium_phases")}
    model.update({k: cfg["data_sha256"][cfg[k]] for k in ("grid_path", "access_path")})
    return model


def import_accepted(run, store, *, stage=None, parent=None, block_cells=1024):
    """Retain the selected committed G1 state with its original scientific provenance."""
    run = Path(run).resolve()
    manifest = json.loads(local_file(run, "run_manifest.json").read_bytes())
    if manifest["scientific_validation"] != g1_checkpoint.ACCEPTED or manifest["status"] != "COMPLETED":
        raise ValueError("The source run has no registered G1 native acceptance")
    files = {row["path"]: row["sha256"] for row in manifest["artifacts"]}
    cfg_path, cfg_sha = _registered(run, "fields/g1_native/configuration.json", files)
    result_path, result_sha = _registered(run, "fields/g1_native/result.json", files)
    cfg = json.loads(verified_bytes(cfg_path, cfg_sha))
    result = json.loads(verified_bytes(result_path, result_sha))
    states = g1_checkpoint.stages(result)
    selected = next((s for s in states if s["stage"] == stage), None) if stage else states[-1]
    if cfg["checkpoint_mode"] != g1_checkpoint.MODE or selected is None:
        raise ValueError("Requested stage is outside the registered native prefix")
    state = next(s for s in result["stages"] if s["stage"] == selected["stage"])
    shape = tuple(cfg["transport_shape"])
    if state["cells"] != math.prod(shape) or len(state["shards"]) != cfg["MPI_ranks"]:
        raise ValueError("Checkpoint grid or native partition count is inconsistent")
    charge_policy.check_water(selected["budget"]["water_residual_kg"])
    charge = state.get("cumulative_charge")
    if cfg["numerical_policy"] and (not charge or not 0. <= charge["threshold_fraction"] <= 1.):
        raise ValueError("Missing or out-of-bound cumulative charge decision")
    fields = selected["element_limits_mol"]
    for key, residual in state["element_residual_mol"].items():
        if not math.isfinite(residual) or abs(residual) > fields[key]:
            raise ValueError(f"Legacy element residual exceeds its recorded bound: {key}")
    reference = selected["initial_minerals"]
    artifacts = {"configuration.json": (cfg_path, cfg_sha),
                 "initial_minerals.npz": (recorded_path(reference["path"]), reference["sha256"])}
    if face := state["boundary_transport"].get("faces"):
        artifacts["applied_faces.npz"] = _registered(run, "fields/g1_native/" + face["archive"],
                                                      files, face["sha256"])
    metadata = {"model": model_identity(cfg), "legacy": {"run": str(run), "stage": state["stage"],
                "configuration_sha256": cfg_sha, "result_sha256": result_sha,
                "manifest_sha256": sha256((run / "run_manifest.json").read_bytes()).hexdigest()},
                "acceptance": state, "has_inlet_labels": "inlet_sources" in state["shards"][0],
                "has_passive_sr": "passive_rock_sr" in state["connected"],
                "legacy_sr_out_by_span": []}
    return store.commit(shape=shape, clock_s=selected["end_s"], metadata=metadata,
                        cells=_records(run, state, files, metadata), artifacts=artifacts,
                        parent=parent, block_cells=block_cells)


def restore_partition(checkpoint, first, stop):
    """Return native chemistry and tracer state in the caller's cell partition."""
    records = list(checkpoint.read_cells(first, stop))
    if len(records) != stop - first:
        raise ValueError("Runtime restart has incomplete cell coverage")
    metadata = checkpoint.manifest["metadata"]
    labels = ({"kg": np.array([row.pop("inlet_kg") for row in records])}
              if metadata["has_inlet_labels"] else None)
    tracer = None
    if metadata["has_passive_sr"]:
        amounts = [row.pop("rock_sr") for row in records]
        tracer = {key: np.array([row[key] for row in amounts]) for key in _SR_FIELDS}
        # A scalar retirement ledger is not a cell field. Carry each historical
        # subtotal once, on the new rank owning that subtotal's first cell.
        subtotals = metadata.get("sr_out_by_span", metadata.get("legacy_sr_out_by_span", ()))
        tracer["cumulative_out"] = math.fsum(row["mol"] for row in subtotals
                                            if first <= row["span"][0] < stop)
    for row in records:
        del row["cell"]
    return records, labels, tracer


def _resident_rows(start, cells, tags, sr):
    rows = []
    for offset, cell in enumerate(cells):
        row = cell.checkpoint_fields() | {"cell": start + offset}
        if tags is not None:
            row["inlet_kg"] = tags["kg"][offset].tolist()
        if sr is not None:
            row["rock_sr"] = {key: float(sr[key][offset]) for key in _SR_FIELDS}
        rows.append(row)
    return rows


def commit_resident(comm, store, *, shape, clock_s, parent, start, cells, tags, tracer,
                    record, config_path, baseline_path):
    """Each rank writes its own accepted rows. Rank zero commits only a complete set."""
    with ExitStack() as scope:
        opening = None
        if comm.rank == 0:
            try:
                transaction = scope.enter_context(store.transaction(shape=shape, clock_s=clock_s, parent=parent))
                opening = {"path": str(transaction.staging)}
            except (OSError, ValueError, KeyError, TypeError) as error:
                opening = {"error": str(error)}
        opening = comm.bcast(opening, root=0)
        if "error" in opening:
            raise ValueError(f"Cannot open runtime checkpoint transaction: {opening['error']}")
        try:
            block = write_block(opening["path"], start, _resident_rows(start, cells, tags, tracer))
            result = {"block": block}
            if tracer is not None:
                result["sr"] = {"span": [start, start + len(cells)], "mol": float(tracer["cumulative_out"])}
        except (OSError, ValueError, KeyError, TypeError) as error:
            result = {"error": str(error)}
        partitions = comm.gather(result, root=0)
        published = None
        if comm.rank == 0:
            try:
                failed = [part["error"] for part in partitions if "error" in part]
                if failed:
                    raise ValueError(f"Incomplete runtime checkpoint workers: {failed}")
                config = config_path.read_bytes()
                baseline = record["framework_checkpoint"]["initial_minerals"]
                artifacts = {"configuration.json": config,
                             "initial_minerals.npz": (baseline_path, baseline["sha256"])}
                faces = tags["faces"]
                packed = BytesIO()
                axes = ("qz", "qy", "qx")
                np.savez_compressed(packed, **{prefix + key: field
                    for prefix, bank in zip(("", "positive_", "negative_"), faces, strict=True)
                    for key, field in zip(axes, bank, strict=True)})
                content = packed.getvalue()
                artifacts["applied_faces.npz"] = content
                signed = inlet_sources.signed_digest(faces[0])
                record["boundary_transport"]["faces"] = {
                    "archive": "applied_faces.npz", "sha256": sha256(content).hexdigest(),
                    "signed_face_sha256": signed,
                }
                metadata = {
                    "model": model_identity(json.loads(config)),
                    "source": {"run": str(config_path.parents[2]), "stage": record["stage"],
                               "configuration_sha256": sha256(config).hexdigest(),
                               "result_sha256": sha256(json_bytes(record)).hexdigest()},
                    "acceptance": record,
                    "has_inlet_labels": tags is not None, "has_passive_sr": tracer is not None,
                    "sr_out_by_span": [part["sr"] for part in partitions if "sr" in part],
                }
                state = transaction.publish(blocks=[p["block"] for p in partitions],
                                            metadata=metadata, artifacts=artifacts)
                published = {"id": state.manifest["id"], "path": str(state.directory)}
            except (OSError, ValueError, KeyError, TypeError) as error:
                published = {"error": str(error)}
        published = comm.bcast(published, root=0)
        if "error" in published:
            raise ValueError(f"Runtime checkpoint not published: {published['error']}")
        return published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Registered native G1 run directory")
    parser.add_argument("runtime_id", help="New runtime identity under ctpro_projects/runtime")
    parser.add_argument("--stage", help="Accepted stage name. Default is the latest accepted state.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.runtime_id):
        parser.error("Invalid runtime identity")
    root = Path(__file__).resolve().parents[3] / "ctpro_projects/runtime"
    store = RollingStore(root / args.runtime_id)
    if not store.root.is_relative_to(root):
        parser.error("Runtime store must remain under the local project runtime root")
    checkpoint = import_accepted(args.run, store, stage=args.stage)
    print(json.dumps({"checkpoint": str(checkpoint.directory), "cells": checkpoint.cells,
                      "accepted_s": checkpoint.manifest["clock_s"]}))


if __name__ == "__main__":
    main()
