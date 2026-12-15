"""Remove saved designs without withdrawing jobs or discarding their provenance."""
from dataclasses import dataclass
import json

from .object_model import utc_now
from .removal import _forget


@dataclass(frozen=True)
class Design:
    kind: str
    key: str
    title: str
    experiment: str
    scenarios: tuple[str, ...]
    permanent: bool
    last_branch: bool = False


def _referenced(cat, key, scenarios):
    if key and cat.scalar("SELECT 1 FROM runs WHERE experiment_id=? LIMIT 1", (key,)):
        return True
    for obj in filter(None, (key, *scenarios)):
        if (cat.scalar("SELECT 1 FROM runs WHERE scenario_id=? LIMIT 1", (obj,))
                or cat.scalar("SELECT 1 FROM analyses WHERE instr(spec_json,?) LIMIT 1", (obj,))
                or cat.scalar("SELECT 1 FROM templates WHERE instr(payload_json,?) LIMIT 1", (obj,))):
            return True
    return False


def inspect_design(cat, kind, key):
    if kind == "prepared_design":
        name = cat.scalar("SELECT name FROM model_revisions WHERE id=? AND NOT EXISTS "
                          "(SELECT 1 FROM desktop_removed WHERE kind='prepared_design' AND object_id=?)",
                          (key, key))
        if not name:
            raise ValueError("待登记计划已变化，请刷新。")
        return Design(kind, key, "待登记 · " + name, "", (), False)
    if kind not in ("experiment", "scenario"):
        raise ValueError("请选择实验计划或方案。")
    exp = key if kind == "experiment" else cat.scalar(
        "SELECT experiment_id FROM desktop_scenarios WHERE id=?", (key,))
    rows = cat.query("SELECT * FROM desktop_experiments WHERE id=?", (exp,))
    if not rows:
        raise ValueError("计划已变化，请刷新。")
    row = rows[0]
    children = cat.query("SELECT id, title, name FROM desktop_scenarios WHERE experiment_id=? "
                         "ORDER BY id", (exp,))
    spec = json.loads(row["spec_json"] or "{}")
    local = bool(not row["campaign_path"] and spec.get("revision_id")
                 and "variants" in spec and "factors" in spec)
    if kind == "scenario" and (len(children) > 1 or not local):
        child = next(c for c in children if c["id"] == key)
        return Design(kind, key, child["title"] or child["name"], exp, (key,),
                      local and not _referenced(cat, "", (key,)))
    # A local matrix with no remaining branches should not regenerate the removed row.
    ids = tuple(c["id"] for c in children)
    all_ids = tuple(r[0] for r in cat.query("SELECT id FROM scenarios WHERE experiment_id=? ORDER BY id",
                                            (exp,)))
    return Design("experiment", exp, row["title"] or row["name"], exp, ids,
                  local and ids == all_ids and not _referenced(cat, exp, ids), kind == "scenario")


def apply_designs(cat, items):
    if not items or len({item.key for item in items}) != len(items):
        raise ValueError("请选择不重复的实验计划。")
    with cat.transaction():
        cat.execute("DELETE FROM desktop_removed WHERE 0")
        for item in items:
            if inspect_design(cat, "scenario" if item.last_branch else item.kind,
                              item.scenarios[0] if item.last_branch else item.key) != item:
                raise ValueError("计划或引用已变化，请刷新后重试。")
            if not item.permanent:
                cat.execute("INSERT INTO desktop_removed VALUES (?,?,?,?)",
                            (item.kind, item.key, item.title, utc_now()))
                cat.audit("remove_from_workbench", item.kind, item.key)
                continue
            for child in item.scenarios:
                _forget(cat, "scenario", child)
                cat.execute("DELETE FROM scenarios WHERE id=? AND experiment_id=?", (child, item.experiment))
            if item.kind == "experiment":
                _forget(cat, "experiment", item.key)
                cat.execute("DELETE FROM experiments WHERE id=?", (item.key,))
            else:
                row = cat.query("SELECT * FROM experiments WHERE id=?", (item.experiment,))[0]
                spec = json.loads(row["spec_json"])
                spec["variants"] = [v for v in spec.get("variants", []) if v != item.title]
                spec["subset"] = True
                prefix = (spec.get("job") or {}).get("title") or "实验矩阵"
                title = f"{prefix} · {len(spec['variants'])} 方案"
                cat.execute("UPDATE experiments SET title=?, spec_json=?, updated=? WHERE id=?",
                            (title, json.dumps(spec, ensure_ascii=False), utc_now(), item.experiment))
            cat.audit("delete_" + item.kind, item.kind, item.key, {"branches": item.scenarios})
