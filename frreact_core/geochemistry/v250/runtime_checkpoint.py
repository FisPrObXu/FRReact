"""Transactional checkpoints indexed by global cells, independent of MPI ranks."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4


SCHEMA = "frreact.runtime-checkpoint/1"
_ID = re.compile(r"[a-f0-9]{32}")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_DAMAGED = (OSError, ValueError, EOFError, KeyError, TypeError)


def json_bytes(document):
    return json.dumps(document, allow_nan=False, separators=(",", ":"),
                      ensure_ascii=False, sort_keys=True).encode("utf-8")


def verified_bytes(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Checkpoint checksum differs for {path.name}")
    return data


def _fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_bytes(path, content):
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _artifact_name(name):
    if not _NAME.fullmatch(name) or name == "manifest.json" or name.startswith("cells-"):
        raise ValueError(f"Invalid checkpoint artifact name {name!r}")
    return name


class _HashedWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()

    def write(self, content):
        self.stream.write(content)
        self.digest.update(content)
        return len(content)


def write_block(staging, first, records):
    """Close a worker's global cell span and return its durable manifest entry."""
    path = Path(staging) / f"cells-{first:09d}.jsonl.gz"
    with path.open("xb") as stream:
        writer = _HashedWriter(stream)
        with gzip.GzipFile(filename="", mode="wb", fileobj=writer,
                           compresslevel=3, mtime=0) as packed:
            for cell, record in enumerate(records, first):
                if type(record.get("cell")) is not int or record["cell"] != cell:
                    raise ValueError(f"Expected global cell {cell} in checkpoint")
                packed.write(json_bytes(record) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    return {"name": path.name, "first": first, "stop": first + len(records),
            "sha256": writer.digest.hexdigest()}


def _copy_artifact(path, source, expected):
    with source.open("rb") as original, path.open("xb") as stream:
        writer = _HashedWriter(stream)
        shutil.copyfileobj(original, writer)
        stream.flush()
        os.fsync(stream.fileno())
    digest = writer.digest.hexdigest()
    if digest != expected:
        raise ValueError(f"Original artifact changed: {source}")
    return digest


def _check_blocks(blocks, cells, directory):
    cursor = 0
    for block in blocks:
        if (block["name"] != f"cells-{cursor:09d}.jsonl.gz" or block["first"] != cursor
                or not cursor < block["stop"] <= cells
                or not _SHA256.fullmatch(block["sha256"])
                or not (directory / block["name"]).is_file()):
            raise ValueError("Invalid logical block coverage")
        cursor = block["stop"]
    if cursor != cells:
        raise ValueError("Runtime checkpoint does not cover the grid")


@dataclass(frozen=True)
class Checkpoint:
    directory: Path
    manifest: dict

    @property
    def cells(self):
        return math.prod(self.manifest["shape_zyx"])

    def read_cells(self, start=0, stop=None):
        """Read any contiguous span in natural z,y,x order (x varies fastest)."""
        stop = self.cells if stop is None else stop
        if not (type(start) is int and type(stop) is int and 0 <= start <= stop <= self.cells):
            raise ValueError("Requested cell span is outside the grid")
        rows = None
        layout = self.manifest['metadata'].get('cell_storage')
        if layout is not None:
            if layout != "ct-trial-arrays/1":
                raise ValueError("Unsupported cell storage layout")
            from io import BytesIO
            from zipfile import BadZipFile
            import numpy as np
            from .ct_verification_store import physical_rows
            try:
                with np.load(BytesIO(self.read_artifact('trial.npz')), allow_pickle=False) as arrays:
                    data = dict(arrays)
                if data['pressure_Pa'].shape != (self.cells,):
                    raise ValueError("Wrong CT array length")
                rows = physical_rows(data, start, stop)
            except (KeyError, BadZipFile) as exc:
                raise ValueError("Invalid CT array archive") from exc
        for block in self.manifest["blocks"]:
            lo, hi = block["first"], block["stop"]
            if hi <= start or lo >= stop:
                continue
            payload = verified_bytes(self.directory / block["name"], block["sha256"])
            records = gzip.decompress(payload).splitlines()
            if len(records) != hi - lo:
                raise ValueError("Checkpoint block does not cover its declared cell range")
            for expected, line in enumerate(records, lo):
                record = json.loads(line)
                if type(record.get("cell")) is not int or record["cell"] != expected:
                    raise ValueError("Checkpoint cell order differs from its manifest")
                if start <= expected < stop:
                    if rows is not None:
                        if record != {"cell":expected}:
                            raise ValueError("Noncanonical CT cell index")
                        try:
                            record = next(rows)
                        except (IndexError, StopIteration, KeyError) as exc:
                            raise ValueError("Incomplete CT array state") from exc
                    yield record

    def read_artifact(self, name):
        name = _artifact_name(name)
        return verified_bytes(self.directory / name, self.manifest["artifacts"][name])

    def verify(self):
        for _ in self.read_cells():
            pass
        for name in self.manifest["artifacts"]:
            self.read_artifact(name)


@dataclass(frozen=True)
class _Commit:
    staging: Path
    shape: tuple
    clock_s: float
    history: list
    current: Checkpoint | None
    damaged: dict | None
    space_left: int | None

    def publish(self, *, blocks, metadata, artifacts):
        """Attach gathered durable block receipts and release one accepted head."""
        if "model" not in metadata:
            raise ValueError("Runtime checkpoint requires an immutable model identity")
        if self.current and self.current.manifest["metadata"]["model"] != metadata["model"]:
            raise ValueError("Checkpoint changes the model")
        blocks = sorted(blocks, key=lambda b: b["first"])
        _check_blocks(blocks, math.prod(self.shape), self.staging)
        copied = {}
        for name, payload in artifacts.items():
            path = self.staging / _artifact_name(name)
            if isinstance(payload, bytes):
                _write_bytes(path, payload)
                copied[name] = sha256(payload).hexdigest()
            else:
                source, expected = payload
                copied[name] = _copy_artifact(path, source, expected)
        identifier = uuid4().hex
        manifest = {
            "schema": SCHEMA, "id": identifier,
            "parent": self.history[0]["id"] if self.history else None,
            "shape_zyx": list(self.shape), "clock_s": self.clock_s, "metadata": metadata,
            "blocks": blocks, "artifacts": copied,
        }
        if self.damaged:
            manifest["discarded_head"] = self.damaged
        body = json_bytes(manifest)
        if self.space_left is not None:
            staged_bytes = len(body) + sum(p.stat().st_size for p in self.staging.iterdir())
            if staged_bytes > self.space_left:
                raise ValueError("Runtime checkpoint budget exhausted. The previous accepted head is intact")
        _write_bytes(self.staging / "manifest.json", body)
        _fsync_dir(self.staging)
        pending = self.staging.parent
        root = pending.parent
        directory = root / identifier
        self.staging.rename(directory)
        _fsync_dir(root)
        reference = {"id": identifier, "sha256": sha256(body).hexdigest()}
        _write_bytes(pending / "HEAD.json", json_bytes([reference, *self.history[:1]]))
        (pending / "HEAD.json").replace(root / "HEAD.json")
        _fsync_dir(root)
        return Checkpoint(directory, manifest)


class RollingStore:
    """One writer and two atomically indexed generations per runtime run."""

    def __init__(self, root, *, maximum_bytes=None):
        if maximum_bytes is not None and (type(maximum_bytes) is not int or maximum_bytes <= 0):
            raise ValueError("Runtime checkpoint budget must be a positive byte count")
        self.root = Path(root).resolve()
        self.head = self.root / "HEAD.json"
        self.maximum_bytes = maximum_bytes

    def retained(self):
        """Open newest and previous accepted references, without reading all cell blocks."""
        return tuple(self._open(reference) for reference in self._history())

    def _stored_bytes(self):
        used = 0
        for path in self.root.iterdir():
            if path.is_symlink() or not path.is_dir():
                continue
            if _ID.fullmatch(path.name):
                used += sum(file.stat().st_size for file in path.iterdir() if file.is_file())
            elif path.name.startswith(".pending-"):
                stage = path / "state"
                if stage.is_dir() and not stage.is_symlink():
                    used += sum(file.stat().st_size for file in stage.iterdir() if file.is_file())
        return used

    def _history(self):
        try:
            refs = json.loads(self.head.read_bytes())
        except FileNotFoundError:
            return []
        if not isinstance(refs, list) or not 1 <= len(refs) <= 2:
            raise ValueError("Invalid runtime checkpoint head")
        if (any(not isinstance(ref, dict)
                or not _ID.fullmatch(str(ref.get("id"))) or not _SHA256.fullmatch(str(ref.get("sha256")))
                for ref in refs) or len({ref["id"] for ref in refs}) != len(refs)):
            raise ValueError("Invalid or repeated runtime checkpoint reference")
        return refs

    def _directory(self, reference):
        identifier = reference["id"]
        if not _ID.fullmatch(identifier):
            raise ValueError("Invalid runtime checkpoint identifier")
        return self.root / identifier

    def _open(self, reference):
        directory = self._directory(reference)
        manifest = json.loads(verified_bytes(directory / "manifest.json", reference["sha256"]))
        if manifest["schema"] != SCHEMA or manifest["id"] != reference["id"]:
            raise ValueError("Runtime checkpoint identity differs")
        checkpoint = Checkpoint(directory, manifest)
        _check_blocks(manifest["blocks"], checkpoint.cells, directory)
        return checkpoint

    def recover(self, *, verify=True):
        """Choose the most recent intact generation. Report failed generations."""
        failures = []
        for reference in self._history():
            try:
                state = self._open(reference)
                if verify:
                    state.verify()
                return state, failures
            except _DAMAGED as error:
                failures.append((reference["id"], str(error)))
        raise ValueError(f"No intact accepted runtime checkpoint: {failures}")

    @contextmanager
    def _writer(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".writer.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _checked_parent(self, history, parent):
        if not history and parent is None:
            return None, history, None
        if history and history[0]["id"] == parent:
            return self._open(history[0]), history, None
        if len(history) == 2 and history[1]["id"] == parent:
            try:
                self._open(history[0]).verify()
            except _DAMAGED as error:
                previous = self._open(history[1])
                previous.verify()
                return previous, history[1:], {"id": history[0]["id"], "error": str(error)}
        raise ValueError("Runtime checkpoint writer has a stale accepted parent")

    @contextmanager
    def transaction(self, *, shape, clock_s, parent=None):
        """Make private staging available to workers after the parent compare-and-set."""
        if (len(shape) != 3 or any(type(x) is not int or x <= 0 for x in shape)
                or not math.isfinite(clock_s) or clock_s < 0):
            raise ValueError("Invalid checkpoint grid or clock")
        with self._writer():
            history = self._history()
            current, history, damaged = self._checked_parent(history, parent)
            if current and (tuple(current.manifest["shape_zyx"]) != tuple(shape)
                            or current.manifest["clock_s"] >= clock_s):
                raise ValueError("Checkpoint changes the grid or accepted clock")
            space_left = None
            if self.maximum_bytes is not None:
                space_left = self.maximum_bytes - self._stored_bytes()
                if space_left <= 0:
                    raise ValueError("Runtime checkpoint budget exhausted. The previous accepted head is intact")
            with TemporaryDirectory(prefix=".pending-", dir=self.root) as pending:
                staging = Path(pending) / "state"
                staging.mkdir()
                yield _Commit(staging, tuple(shape), clock_s, history, current, damaged, space_left)

    def commit(self, *, shape, clock_s, metadata, cells, artifacts, parent=None, block_cells=1024):
        """Commit a stream of rows with a single writer, such as a historical import."""
        if type(block_cells) is not int or block_cells <= 0:
            raise ValueError("Invalid logical block size")
        with self.transaction(shape=shape, clock_s=clock_s, parent=parent) as transaction:
            total = math.prod(shape)
            block_entries = []
            records = iter(cells)
            for first in range(0, total, block_cells):
                count = min(block_cells, total - first)
                block = list(islice(records, count))
                if len(block) != count:
                    raise ValueError("Incomplete cell coverage in checkpoint")
                block_entries.append(write_block(transaction.staging, first, block))
            end = object()
            if next(records, end) is not end:
                raise ValueError("Checkpoint has extra cell records")
            return transaction.publish(blocks=block_entries, metadata=metadata, artifacts=artifacts)
