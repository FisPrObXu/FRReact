"""CLI gate for modeling decisions and GEMS3K input specs.

Uses the same panel check and queue validation as save-for-dispatch, so all
surfaces reject the same broken selections and never fall back silently.
This command is offline and read-only: it never prepares, submits or writes.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def _document_spec(document):
    """Unwrap a checksummed workspace envelope or legacy spec wrapper."""
    if not isinstance(document, dict):
        raise ValueError("输入须为 JSON 对象")
    schema = document.get("schema")
    if isinstance(schema, str) and schema.startswith("frreact.modeling-project/"):
        payload = document.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("工作区项目信封缺少 payload")
        from ..core.modeling_workspace import canonical_checksum
        expected = document.get("checksum")
        actual = canonical_checksum(payload)
        if not expected or expected != actual:
            raise ValueError(f"项目校验和不一致: 记录 {expected} 实际 {actual}")
        spec = payload.get("spec")
        decisions = payload.get("decisions")
    elif isinstance(document.get("spec"), dict):
        spec = document["spec"]
        decisions = document.get("decisions")
    else:
        spec = document
        decisions = None
    if not isinstance(spec, dict):
        raise ValueError("缺少模型 spec 对象")
    if decisions is not None and not isinstance(decisions, dict):
        raise ValueError("项目 decisions 须为对象")
    return spec, decisions


def validate_document(document, *, phase_proposal=None, refine_by=None):
    from ..core import modeling_decisions as md
    from ..core import gem_queue as queue
    spec, decisions = _document_spec(document)
    issues = md.check_modeling_issues(spec, decisions=decisions)
    panel_errors = [str(x.get("message", x)) for x in issues.get("errors") or []]
    queue_ok = False
    queue_error = ""
    effective = None
    if issues.get("ok") and issues.get("dispatchable"):
        try:
            # Queue validation reads modeling_decisions embedded in the spec;
            # pass the same effective decisions used by the panel check.
            kernel = spec
            if decisions is not None:
                kernel = dict(spec)
                kernel["modeling_decisions"] = issues.get("effective") or decisions
            effective = queue.validate(kernel)
            queue_ok = True
        except (ValueError, KeyError, RuntimeError, OSError, TypeError) as exc:
            queue_error = str(exc)
    else:
        queue_error = "建模决策校验未通过，已阻止生成/提交"
    effective_decisions = issues.get("effective")
    if not isinstance(effective_decisions, dict):
        effective_decisions = (decisions if isinstance(decisions, dict)
                               else spec.get("modeling_decisions") or {})
    result = dict(
        schema="frreact.model-decision-check/1",
        panel_ok=bool(issues.get("ok")),
        dispatchable=bool(issues.get("dispatchable")),
        queue_ok=queue_ok,
        ok=bool(issues.get("ok") and issues.get("dispatchable") and queue_ok),
        panel_errors=panel_errors,
        panel_warnings=[str(x.get("message", x)) for x in issues.get("warnings") or []],
        queue_error=queue_error,
        native_valid=effective_decisions.get("native_valid"),
        revision_entry=issues.get("revision_entry"),
        modeling_issues={"ok": issues.get("ok"), "dispatchable": issues.get("dispatchable"),
                         "errors": issues.get("errors") or [], "warnings": issues.get("warnings") or []},
        writes_formal_a0=False,
        writes_files=False,
        prepared=False,
        submitted=False,
    )
    if effective is not None:
        plan = effective if isinstance(effective, dict) else {}
        model = plan.get("model") or {}
        decision_source = effective_decisions.get("data_source") or {}
        result["plan_model"] = dict(
            sample=model.get("sample"),
            steps=plan.get("steps"),
            systems=sorted((plan.get("systems") or {}).keys()),
            source_id=model.get("source_id"),
            source_branch=model.get("source_branch"),
            source_fingerprint=model.get("source_fingerprint"),
            system=model.get("system"),
            decision_source_id=decision_source.get("id"),
            decision_source_branch=decision_source.get("branch"),
            decision_source_fingerprint=decision_source.get("fingerprint"),
        )
        if phase_proposal is not None:
            from ..core.gem_phase_review import review
            result["phase_review"] = review(spec, plan, phase_proposal)
        if refine_by is not None:
            from ..core.gem_grid_review import review as review_grid
            result["grid_review"] = review_grid(spec, plan, refine_by)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="revision spec or workspace JSON to check")
    parser.add_argument("--phase-review", type=Path, metavar="CSV",
                        help="compare CT permissions with a proposal (exit 3 for differences or gaps)")
    parser.add_argument("--refine-by", type=int, metavar="N",
                        help="compare nested CT input supports only (exit 3 if wall or throat support changes)")
    args = parser.parse_args(argv)
    try:
        source = args.file.read_bytes()
        proposal = args.phase_review.read_bytes() if args.phase_review else None
        result = validate_document(json.loads(source), phase_proposal=proposal, refine_by=args.refine_by)
        for item in ("phase_review", "grid_review"):
            if item in result:
                result[item]["document_sha256"] = sha256(source).hexdigest()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if any(result.get(k, {}).get("needs_review") for k in ("phase_review", "grid_review")):
        return 3
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
