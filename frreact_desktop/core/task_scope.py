"""Separate formal task history from imported fields and comparison evidence."""
import json
from .object_model import COMPARISON_PROJECT

SETTING = "compute.formal-history.v1"


def formal_history(catalog):
    return catalog.scalar("SELECT value FROM settings WHERE key=?", (SETTING,)) == "1"


def archived_project(project, formal):
    return project["kind"] == "archive" or (
        formal and (project["kind"] == "comparison" or project["id"] == COMPARISON_PROJECT))


def tasks(catalog, registered=()):
    """Keep queued authoring accessible. A candidate becomes history only after registration."""
    if not formal_history(catalog):
        return catalog.list_runs(limit=-1)
    approved = {job["request_id"]:job["task"] for job in registered
                if job.get("request_id") and job.get("task")}
    projects = {p["id"] for p in catalog.list_projects(include_archive=True)
                if p["kind"]=="research" and not archived_project(p, True)}
    keep = []
    for row in catalog.list_runs(limit=-1):
        if row["project_id"] not in projects:
            continue
        meta = json.loads(row["meta_json"] or "{}")
        if meta.get("publication") or meta.get("imported_ct_package"):
            continue
        if row["kind"] == "production":
            keep.append(row)
        elif row["kind"] == "candidate" and row["source"] == "desktop":
            dispatch = json.loads(row["params_json"] or "{}").get("dispatch") or {}
            if row["status"] in ("QUEUED","RUNNING","PAUSED","CANCELLED") or (
                row["id"] in approved and dispatch.get("task")==approved[row["id"]]
                and dispatch.get("kind")=="native-ct"):
                keep.append(row)
    return keep
