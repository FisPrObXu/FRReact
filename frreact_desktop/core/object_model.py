"""Scientific object model shared by the catalog, workflow engine and the GUI.

The model deliberately separates *scientific identity* (what makes a run
reproducible) from *presentation* (titles, colours, favourites).  Every object
carries a stable id and a JSON ``meta`` payload so that the SQLite catalog can
store new attributes without schema migrations.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable


COMPARISON_PROJECT = "frreact-solver-comparisons"
TEMPORARY_PROJECT = "frreact-unassigned-runs"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_id(prefix: str, *parts: str) -> str:
    """Deterministic, readable id: ``prefix_<12 hex>``."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def slugify(text: str, fallback: str = "item") -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = re.sub(r"[^\w\-.]+", "-", text, flags=re.UNICODE).strip("-")
    return text or fallback


def canonical_json(payload: Any) -> str:
    """Canonical JSON used for scientific identity hashes."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def scientific_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def sha256_file(path: str | Any, chunk: int = 1 << 20) -> str:
    import pathlib

    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


class RunStatus(str, Enum):
    DRAFT = "DRAFT"
    PREFLIGHT = "PREFLIGHT"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    ARCHIVED = "ARCHIVED"
    SUPERSEDED = "SUPERSEDED"

    @property
    def terminal(self) -> bool:
        return self in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.REJECTED,
                        RunStatus.ARCHIVED, RunStatus.SUPERSEDED, RunStatus.CANCELLED}

    @property
    def reusable(self) -> bool:
        return self is RunStatus.COMPLETED


#: Allowed state transitions for desktop-managed runs.  Imported runs are
#: read-only; the catalog overlays labels/archival flags instead of rewriting
#: their manifests.
RUN_TRANSITIONS: dict[RunStatus, set[RunStatus]] = {
    RunStatus.DRAFT: {RunStatus.PREFLIGHT, RunStatus.REJECTED, RunStatus.QUEUED},
    RunStatus.PREFLIGHT: {RunStatus.QUEUED, RunStatus.REJECTED, RunStatus.DRAFT},
    RunStatus.QUEUED: {RunStatus.RUNNING, RunStatus.REJECTED, RunStatus.PAUSED},
    RunStatus.RUNNING: {RunStatus.PAUSED, RunStatus.COMPLETED, RunStatus.FAILED},
    RunStatus.PAUSED: {RunStatus.RUNNING, RunStatus.ARCHIVED, RunStatus.FAILED, RunStatus.CANCELLED},
    RunStatus.CANCELLED: set(),
    RunStatus.COMPLETED: {RunStatus.ARCHIVED, RunStatus.SUPERSEDED},
    RunStatus.FAILED: {RunStatus.ARCHIVED, RunStatus.QUEUED},
    RunStatus.REJECTED: {RunStatus.ARCHIVED, RunStatus.DRAFT},
    RunStatus.ARCHIVED: {RunStatus.SUPERSEDED},
    RunStatus.SUPERSEDED: set(),
}


def can_transition(current: RunStatus | str, target: RunStatus | str) -> bool:
    try:
        cur = current if isinstance(current, RunStatus) else RunStatus(str(current))
        dst = target if isinstance(target, RunStatus) else RunStatus(str(target))
    except ValueError:
        return False
    return dst in RUN_TRANSITIONS.get(cur, set())


class RunKind(str, Enum):
    PRODUCTION = "production"      # formal scientific result
    CANDIDATE = "candidate"        # sensitivity / candidate experiment
    DIAGNOSTIC = "diagnostic"      # debugging or qualification
    SYNTHETIC = "synthetic"        # desktop sandbox, never science


@dataclass
class ObjectBase:
    id: str
    name: str
    title: str = ""
    created: str = field(default_factory=utc_now)
    updated: str = field(default_factory=utc_now)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def display(self) -> str:
        return self.title or self.name


@dataclass
class Project(ObjectBase):
    kind: str = "research"            # research | synthetic | sandbox
    store_path: str = ""
    description: str = ""


@dataclass
class Sample(ObjectBase):
    project_id: str = ""
    source_path: str = ""
    shape_xyz: tuple[int, int, int] | None = None
    spacing_m: tuple[float, float, float] | None = None
    origin_m: tuple[float, float, float] | None = None


@dataclass
class Model(ObjectBase):
    project_id: str = ""
    sample_id: str = ""
    kind: str = "reactive-transport"   # reactive-transport | geochemical | rock


@dataclass
class ModelRevision(ObjectBase):
    model_id: str = ""
    revision: int = 1
    content_hash: str = ""
    spec: dict[str, Any] = field(default_factory=dict)
    note: str = ""


@dataclass
class DatabaseRef(ObjectBase):
    filename: str = ""
    sha256: str = ""
    version: str = ""
    engine: str = "phreeqc"
    source_path: str = ""
    elements: list[str] = field(default_factory=list)
    minerals: list[str] = field(default_factory=list)
    species: list[str] = field(default_factory=list)
    registered: bool = False


@dataclass
class Scenario(ObjectBase):
    experiment_id: str = ""
    branch: str = ""
    spec: dict[str, Any] = field(default_factory=dict)


@dataclass
class Experiment(ObjectBase):
    project_id: str = ""
    campaign_path: str = ""
    spec: dict[str, Any] = field(default_factory=dict)


@dataclass
class Run(ObjectBase):
    project_id: str = ""
    sample_id: str = ""
    model_revision_id: str = ""
    scenario_id: str = ""
    experiment_id: str = ""
    kind: str = RunKind.PRODUCTION.value
    status: str = RunStatus.DRAFT.value
    purpose: str = ""
    solver: str = ""
    software_version: str = ""
    database_id: str = ""
    database_sha256: str = ""
    grid: str = ""
    output_dir: str = ""
    source: str = "desktop"            # desktop | imported
    identity_hash: str = ""
    parent_run_id: str = ""
    parent_checkpoint: str = ""
    accepted_s: float | None = None
    error: str = ""
    started_at: str = ""
    finished_at: str = ""
    manifest_path: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Checkpoint(ObjectBase):
    run_id: str = ""
    path: str = ""
    time_s: float | None = None
    kind: str = "native"
    sha256: str = ""


@dataclass
class Artifact(ObjectBase):
    run_id: str = ""
    path: str = ""
    kind: str = "file"
    sha256: str = ""
    size_bytes: int = 0
    role: str = ""


@dataclass
class FieldSet(ObjectBase):
    run_id: str = ""
    path: str = ""
    format: str = ""
    stage: str = ""
    time_s: float | None = None
    shape: tuple[int, ...] | None = None
    origin: tuple[float, float, float] | None = None
    spacing: tuple[float, float, float] | None = None
    variables: list[str] = field(default_factory=list)


@dataclass
class VariableDescriptor:
    key: str
    label: str
    unit: str = ""
    domain: str = "other"
    dtype: str = "float64"
    shape: tuple[int, ...] | None = None
    ncomp: int = 1
    components: list[str] = field(default_factory=list)
    native: bool = True
    comparable: bool = True
    field_set_id: str = ""
    source: str = ""
    description: str = ""
    color_hint: str = ""

    @property
    def display(self) -> str:
        return f"{self.label} [{self.unit}]" if self.unit else self.label


@dataclass
class AnalysisPlan(ObjectBase):
    project_id: str = ""
    spec: dict[str, Any] = field(default_factory=dict)


def run_identity_payload(
    *,
    model_revision_hash: str,
    database_sha256: str,
    scenario_spec: dict[str, Any],
    grid: str,
    boundary: dict[str, Any],
    temperature: Any,
    stages: Iterable[dict[str, Any]],
    solver: str,
    software_version: str,
    parent_checkpoint: str = "",
    physics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Canonical payload that determines a run's scientific identity.

    Cosmetic fields (title, purpose, colour) are excluded on purpose: the same
    physics must map to the same identity and therefore must not trigger a
    second expensive calculation.
    """
    return {
        "model_revision": model_revision_hash,
        "database_sha256": database_sha256,
        "scenario": scenario_spec,
        "grid": grid,
        "boundary": boundary,
        "temperature": temperature,
        "stages": list(stages),
        "solver": solver,
        "software": software_version,
        "parent_checkpoint": parent_checkpoint,
        "physics": physics or {},
    }
