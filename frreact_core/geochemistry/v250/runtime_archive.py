"""Verified archival of immutable runtime checkpoints, outside the solve loop."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .runtime_checkpoint import RollingStore, _artifact_name, _copy_artifact, _fsync_dir, _write_bytes, json_bytes, verified_bytes


NATIVE_REOPEN_SCHEMA = "frreact.runtime-archive-native-reopen/1"


class CheckpointArchive:
    """Address a retained scientific/restart state by its accepted identifier."""

    def __init__(self, root):
        self.store = RollingStore(root)

    def open(self, identifier):
        directory = self.store._directory({"id": identifier})
        with (directory / "archive.json").open("rb") as stream:
            ref = json.load(stream)
        if ref.get("id") != identifier or ref.get("schema") != "frreact.runtime-archive/1":
            raise ValueError("Invalid runtime archive receipt")
        return self.store._open(ref)

    def preserve(self, checkpoint):
        """Copy once, validate target cells and copied hashes, then atomically index."""
        digest = sha256(json_bytes(checkpoint.manifest)).hexdigest()
        identifier = checkpoint.manifest["id"]
        directory = self.store._directory({"id": identifier})
        if directory.resolve() == checkpoint.directory.resolve():
            raise ValueError("An archive must be a separate copy")
        with self.store._writer():
            if directory.exists():
                state = self.open(identifier)
                if checkpoint.manifest != state.manifest:
                    raise ValueError("Archive ID already belongs to another state")
                state.verify()
                return state
            with TemporaryDirectory(prefix=".archive-", dir=self.store.root) as pending:
                staging = Path(pending) / identifier
                staging.mkdir()
                files = {block["name"]: block["sha256"] for block in checkpoint.manifest["blocks"]}
                files.update({_artifact_name(name): value
                              for name, value in checkpoint.manifest["artifacts"].items()})
                files["manifest.json"] = digest
                for name, expected in files.items():
                    _copy_artifact(staging / name, checkpoint.directory / name, expected)
                restored = RollingStore(staging.parent)._open({"id": identifier, "sha256": digest})
                restored.verify()
                _write_bytes(staging / "archive.json", json_bytes({
                    "schema": "frreact.runtime-archive/1", "id": identifier, "sha256": digest,
                    "clock_s": checkpoint.manifest["clock_s"], "cells": restored.cells,
                }))
                _fsync_dir(staging)
                staging.rename(directory)
                _fsync_dir(self.store.root)
        return self.open(identifier)

    def preserve_lineage(self, active, *, clocks_s=()):
        """Archive selected accepted clocks, or the complete accepted chain."""
        clocks_s = tuple(clocks_s)
        if not all(map(math.isfinite,clocks_s)) or len(set(clocks_s))!=len(clocks_s):
            raise ValueError("Archive selection requires distinct finite clocks")
        retained = active.retained()
        if not retained:
            raise ValueError("The active run has no accepted checkpoint to archive")
        indexed = {state.manifest["id"]: state for state in retained}
        current = retained[0]
        pending, saved_states, matched = [], [], set()
        while True:
            identifier = current.manifest["id"]
            clock = current.manifest["clock_s"]
            selected = {time for time in clocks_s if abs(time-clock)<=max(math.ulp(time),math.ulp(clock))}
            if len(selected)>1 or selected & matched:
                raise ValueError("An archive selection does not resolve to unique accepted clocks")
            matched.update(selected)
            if not clocks_s or selected:
                if self.store._directory({"id": identifier}).exists():
                    saved = self.open(identifier)
                    if saved.manifest != current.manifest:
                        raise ValueError("Archived lineage diverges from the active checkpoint")
                    saved.verify()
                    saved_states.append(saved)
                else:
                    pending.append(current)
            if clocks_s and len(matched)==len(clocks_s):
                break
            parent = current.manifest["parent"]
            if parent is None:
                break
            ancestor = indexed.get(parent)
            if ancestor is None:
                directory = active._directory({"id": parent})
                if directory.is_dir():
                    content = (directory / "manifest.json").read_bytes()
                    ancestor = active._open({"id": parent, "sha256": sha256(content).hexdigest()})
                else:
                    ancestor = self.open(parent)
            if (ancestor.manifest["clock_s"] >= current.manifest["clock_s"]
                    or ancestor.manifest["shape_zyx"] != current.manifest["shape_zyx"]
                    or ancestor.manifest["metadata"]["model"] != current.manifest["metadata"]["model"]):
                raise ValueError("Accepted lineage changed its clock, grid or model")
            current = ancestor
        if len(matched)!=len(clocks_s):
            raise ValueError("A requested clock is absent from the accepted lineage")
        saved_states.extend(self.preserve(state) for state in reversed(pending))
        return sorted(saved_states,key=lambda state:state.manifest["clock_s"])

    def retire_reopened(self, active, receipt):
        """Release the single local duplicate identified by a native archive readback."""
        if receipt.get("schema") != NATIVE_REOPEN_SCHEMA:
            raise ValueError("Expected a native readback receipt for an archived checkpoint")
        locator = Path(receipt["archive_index"])
        index = json.loads(locator.read_bytes())
        if (index.get("schema") != "frreact.runtime-archive-index/1"
                or Path(index["active_store"]).resolve() != active.root
                or Path(index["archive_root"]).resolve() != self.store.root):
            raise ValueError("The native readback references a different active or archive store")
        identifier = receipt["checkpoint"]
        saved = self.open(identifier)
        digest = sha256(json_bytes(saved.manifest)).hexdigest()
        ref = {"id": identifier, "clock_s": saved.manifest["clock_s"], "sha256": digest}
        if ([item for item in index["checkpoints"] if item["id"] == identifier] != [ref]
                or receipt["clock_s"] != ref["clock_s"] or receipt["checkpoint_sha256"] != digest
                or type(receipt["rank_count"]) is not int or receipt["rank_count"] < 1
                or receipt["coarse_cells"] != saved.cells):
            raise ValueError("The native readback does not match the indexed checkpoint")
        saved.verify()
        with active._writer():
            retained = active.retained()
            if len(retained) != 2 or any(state.manifest["id"] == identifier for state in retained):
                raise ValueError("Keep the current and previous active recovery points")
            oldest = retained[-1].manifest
            if (saved.manifest["clock_s"] >= oldest["clock_s"]
                    or saved.manifest["metadata"]["model"] != oldest["metadata"]["model"]):
                raise ValueError("Retirement requires a superseded checkpoint for the active model")
            directory = active._directory({"id": identifier})
            retiring = active.root / f".retiring-{identifier}"
            if any(path.is_symlink() or saved.directory.resolve().is_relative_to(path.resolve())
                   for path in (directory, retiring)):
                raise ValueError("Archive must survive release of the active object")
            members = {"manifest.json", *saved.manifest["artifacts"],
                       *(b["name"] for b in saved.manifest["blocks"])}
            if directory.exists():
                verified_bytes(directory / "manifest.json", digest)
                if retiring.exists() or {entry.name for entry in directory.iterdir()} != members:
                    raise ValueError("Active generation contains unregistered files or duplicate retirement state")
                directory.rename(retiring)
                _fsync_dir(active.root)
            if retiring.exists():
                if any(entry.name not in members or not entry.is_file() or entry.is_symlink()
                       for entry in retiring.iterdir()):
                    raise ValueError("Retiring generation contains unregistered files")
                shutil.rmtree(retiring)
                _fsync_dir(active.root)
        return saved


def open_indexed_state(locator, *, clock_s=None, identifier=None, model):
    """Resolve an accepted ID or clock using a verified archive locator."""
    if (identifier is None)==(clock_s is None):
        raise ValueError("Select one archived checkpoint ID or clock")
    index = json.loads(Path(locator).read_bytes())
    if index.get("schema") != "frreact.runtime-archive-index/1":
        raise ValueError("Unknown runtime archive locator")
    if identifier is not None:
        matches = [item for item in index["checkpoints"] if item["id"]==identifier]
    else:
        if not math.isfinite(clock_s):
            raise ValueError("Archived physical clock must be finite")
        matches = [item for item in index["checkpoints"]
                   if abs(item["clock_s"]-clock_s)<=max(math.ulp(item["clock_s"]),math.ulp(clock_s))]
    if len(matches)!=1:
        raise ValueError("The locator does not identify a unique accepted checkpoint")
    ref = matches[0]
    state = CheckpointArchive(Path(index["archive_root"])).open(ref["id"])
    if (state.manifest["metadata"]["model"]!=model or state.manifest["clock_s"]!=ref["clock_s"]
            or sha256(json_bytes(state.manifest)).hexdigest()!=ref["sha256"]):
        raise ValueError("The archive locator and packaged model disagree on the accepted state")
    state.verify()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active", type=Path, help="Local active runtime store")
    parser.add_argument("archive", type=Path, help="Separate archive root")
    parser.add_argument("--lineage", action="store_true", help="Archive the accepted chain beyond the two retained heads")
    parser.add_argument("--clock-s", type=float, action="append", default=[],
                        help="Archive this accepted clock, including outside the rolling head; repeat for multiple clocks")
    parser.add_argument("--receipt", type=Path, help="Write a verified archive locator in the active workspace")
    parser.add_argument("--retire-reopened", type=Path,
                        help="Release a superseded local duplicate using its archived native readback receipt")
    args = parser.parse_args()
    active = RollingStore(args.active)
    archive = CheckpointArchive(args.archive)
    if active.root == archive.store.root:
        parser.error("Active and archive stores must be distinct")
    if args.retire_reopened is not None:
        if args.lineage or args.clock_s or args.receipt is not None:
            parser.error("Local retirement is separate from archiving")
        saved = archive.retire_reopened(active, json.loads(args.retire_reopened.read_bytes()))
        print(f"Released local copy of {saved.manifest['id']}; archived state remains at {saved.directory}")
        return
    receipt = None if args.receipt is None else args.receipt.resolve()
    if receipt is not None and (receipt.is_relative_to(active.root) or receipt.is_relative_to(archive.store.root)):
        parser.error("The archive locator belongs outside the two checkpoint stores")
    states = archive.preserve_lineage(active,clocks_s=args.clock_s) if args.lineage or args.clock_s else [
        archive.preserve(state) for state in reversed(active.retained())]
    if receipt is not None:
        document = {"schema": "frreact.runtime-archive-index/1", "archive_root": str(archive.store.root),
                    "active_store": str(active.root), "checkpoints": [
            {"id": state.manifest["id"], "clock_s": state.manifest["clock_s"],
             "sha256": sha256(json_bytes(state.manifest)).hexdigest()} for state in states]}
        with archive.store._writer():
            if args.clock_s and receipt.exists():
                previous = json.loads(receipt.read_bytes())
                if any(previous.get(key)!=document[key] for key in ("schema","archive_root","active_store")):
                    parser.error("Cannot add anchors to the locator of another checkpoint store")
                indexed = {entry["id"]:entry for entry in previous["checkpoints"]}
                for entry in document["checkpoints"]:
                    if indexed.get(entry["id"],entry)!=entry:
                        parser.error("The archive locator already records a different identity for this anchor")
                    indexed[entry["id"]] = entry
                document["checkpoints"] = sorted(indexed.values(),key=lambda row:row["clock_s"])
            receipt.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(prefix=".archive-index-",dir=receipt.parent) as folder:
                pending = Path(folder) / receipt.name
                _write_bytes(pending,json_bytes(document))
                pending.replace(receipt)
                _fsync_dir(receipt.parent)
    for saved in states:
        print(f"{saved.manifest['id']} {saved.manifest['clock_s']} {saved.directory}")


if __name__ == "__main__":
    main()
