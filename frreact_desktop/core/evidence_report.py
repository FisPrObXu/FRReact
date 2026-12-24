"""Build internally consistent evidence reports from native closed-cell runs.

The first archived SUPCRTBL report exposed a summary-shape bug: the curating
code only looked at ``activity.native`` while the closed-cell bridge returned
native activity under ``summary.activity``.  This module extracts the native
model from either shape, cross-checks the requested model, the actual written
native input, the native readback, the parameter source, solve status and
compiler applicability window, and raises ``EvidenceError`` when a required
field is missing or inconsistent.  Archived inputs are read-only; callers
write the new report to a separate evidence directory.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "frreact.evidence-report/1"
_TOL = 1e-9
_PARAM_REL = 1e-6
_PARAM_ABS = 1e-9


class EvidenceError(ValueError):
    """Raised when required evidence fields are absent or disagree."""


def _number(value: Any, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise EvidenceError(f"{label}: missing or non-finite number")
    return float(value)


def _close(a: Any, b: Any, *, rel: float = _TOL, abs_: float = 1e-12) -> bool:
    if type(a) not in (int, float) or type(b) not in (int, float):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def _close_list(a: Any, b: Any, *, rel: float = _PARAM_REL, abs_: float = _PARAM_ABS) -> bool:
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)):
        return False
    if len(a) != len(b):
        return False
    return all(_close(x, y, rel=rel, abs_=abs_) for x, y in zip(a, b, strict=True))


def _smod_list(value: Any) -> list[str] | None:
    if isinstance(value, str):
        return [value] if value else None
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, str) and item for item in value):
            return list(value)
    return None


def extract_native_activity(summary: dict) -> dict:
    """Return the native aqueous activity model from either summary shape.

    Supported locations are ``activity.native`` (GEMBASE/MINES reports) and
    ``summary.activity`` (SUPCRTBL closed-cell reports).  A body missing
    ``code`` or ``sMod`` is never silently replaced with draft values.
    """
    if not isinstance(summary, dict):
        raise EvidenceError("summary: expected mapping")
    candidates: list[tuple[str, dict]] = []
    root_activity = summary.get("activity")
    if isinstance(root_activity, dict) and isinstance(root_activity.get("native"), dict):
        candidates.append(("activity.native", root_activity["native"]))
    nested = summary.get("summary")
    if isinstance(nested, dict) and isinstance(nested.get("activity"), dict):
        candidates.append(("summary.activity", nested["activity"]))

    found: list[tuple[str, dict]] = []
    missing: list[str] = []
    for location, body in candidates:
        code = body.get("code")
        smod = _smod_list(body.get("sMod"))
        if isinstance(code, str) and code and smod:
            normalized = deepcopy(body)
            normalized["code"] = code
            normalized["sMod"] = smod
            if not isinstance(normalized.get("raw_sMod"), str) or not normalized["raw_sMod"]:
                normalized["raw_sMod"] = smod[0] if len(smod) == 1 else "".join(smod)
            if not isinstance(normalized.get("params"), list):
                pmc = normalized.get("PMc")
                if isinstance(pmc, list):
                    normalized["params"] = list(pmc[:5]) if len(pmc) >= 5 else list(pmc)
            normalized["_extracted_from"] = location
            found.append((location, normalized))
        else:
            lacks = []
            if not isinstance(code, str) or not code:
                lacks.append("code")
            if not smod:
                lacks.append("sMod")
            missing.append(f"{location} lacks {', '.join(lacks)}")
    if not found:
        detail = "; ".join(missing) if missing else (
            "no activity.native or summary.activity mapping present")
        raise EvidenceError(f"native aqueous activity missing code/sMod: {detail}")

    if len(found) > 1:
        first = found[0][1]
        for location, other in found[1:]:
            for key in ("code", "sMod", "background", "native_key"):
                if first.get(key) != other.get(key):
                    raise EvidenceError(
                        f"native aqueous activity conflict between "
                        f"{found[0][0]} and {location} at {key}: "
                        f"{first.get(key)!r} != {other.get(key)!r}")
    return found[0][1]


def _capability_blocks(summary: dict) -> tuple[dict | None, dict | None]:
    source = summary.get("source")
    if not isinstance(source, dict):
        return None, None
    caps = source.get("capabilities")
    if not isinstance(caps, dict):
        return None, None
    inner = caps.get("capabilities") if isinstance(caps.get("capabilities"), dict) else caps
    closed = inner.get("closed_cell") if isinstance(inner.get("closed_cell"), dict) else None
    ct = inner.get("ct_projection") if isinstance(inner.get("ct_projection"), dict) else None
    return closed, ct


def _capability_entry(closed: dict | None, code: str) -> dict | None:
    if not isinstance(closed, dict):
        return None
    rows = closed.get("aqueous_models")
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, dict) and row.get("code") == code:
            return deepcopy(row)
    return None


def _activity_params(activity: dict, requested_len: int | None = None) -> tuple[list[float] | None, list[float] | None]:
    params = None
    parameters = activity.get("parameters")
    if isinstance(parameters, dict) and isinstance(parameters.get("params"), list):
        params = [float(x) for x in parameters["params"]]
    elif isinstance(activity.get("params"), list):
        params = [float(x) for x in activity["params"]]
    pmc = activity.get("PMc")
    pmc_list = [float(x) for x in pmc] if isinstance(pmc, list) else None
    if params is None:
        if pmc_list is None:
            return None, pmc_list
        if requested_len is not None:
            params = pmc_list[:requested_len]
        else:
            params = pmc_list
    return params, pmc_list


def _all_checks_true(checks: Any) -> bool:
    return isinstance(checks, dict) and bool(checks) and all(value is True for value in checks.values())


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_evidence_report(case_id: str, summary: dict, draft: dict, recipe: dict, *,
                          native_receipt: dict | None = None,
                          case_dir: str | Path | None = None,
                          manifest_check: dict | None = None,
                          strict: bool = True) -> dict:
    """Cross-check one closed-cell run and return a self-consistent report."""
    if not isinstance(summary, dict) or not isinstance(draft, dict) or not isinstance(recipe, dict):
        raise EvidenceError("case_id, summary, draft and recipe must be mappings")
    errors: list[str] = []
    checks: dict[str, bool | None] = {}

    def expect(condition: bool, name: str, message: str) -> bool:
        checks[name] = bool(condition)
        if not condition:
            errors.append(message)
        return bool(condition)

    activity = extract_native_activity(summary)
    activity_location = activity.pop("_extracted_from")
    code = activity["code"]
    sMod = activity["sMod"]

    readback = summary.get("readback")
    bcc = summary.get("bcc")
    if not isinstance(readback, dict) or not readback:
        raise EvidenceError("summary.readback: missing native readback")
    if not isinstance(bcc, dict) or not bcc:
        raise EvidenceError("summary.bcc: missing closed-cell bulk check")
    summary_checks = summary.get("checks")
    if not isinstance(summary_checks, dict) or not summary_checks:
        raise EvidenceError("summary.checks: missing native check flags")

    case_path = Path(case_dir) if case_dir is not None else None
    written_file = None
    if case_path is not None and (case_path / "native" / "input.json").is_file():
        written_file = case_path / "native" / "input.json"
        if native_receipt is None and (case_path / "native" / "receipt.json").is_file():
            native_receipt = _read_json(case_path / "native" / "receipt.json")
    if native_receipt is not None and not isinstance(native_receipt, dict):
        raise EvidenceError("native_receipt: expected mapping")

    # ---- requested fields ------------------------------------------------
    source_req = draft.get("source") if isinstance(draft.get("source"), dict) else {}
    source_sum = summary.get("source") if isinstance(summary.get("source"), dict) else {}
    requested = {
        "source": deepcopy(source_req),
        "temperature_C": _number(draft.get("temperature_C"), "draft.temperature_C"),
        "pressure_Pa": _number(draft.get("pressure_Pa"), "draft.pressure_Pa"),
        "elements": list(draft.get("elements") or []),
        "phase_classes": list(draft.get("phase_classes") or []),
        "minerals": list(draft.get("minerals") or []),
        "aqueous_model": draft.get("aqueous_model"),
        "aqueous_params": list(draft.get("aqueous_params") or []),
        "aqueous_background": draft.get("aqueous_background"),
        "aqueous_mode": draft.get("aqueous_mode"),
        "gas_eos": draft.get("gas_eos"),
        "gas_parameters": deepcopy(draft.get("gas_parameters")),
    }
    if not isinstance(requested["aqueous_model"], str) or not requested["aqueous_model"]:
        raise EvidenceError("draft.aqueous_model: missing requested model code")
    req_params_raw = requested["aqueous_params"]
    if any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in req_params_raw):
        raise EvidenceError("draft.aqueous_params: non-finite or missing parameter value")
    req_params = [float(x) for x in req_params_raw]

    recipe_t = _number(recipe.get("temperature_C"), "recipe.temperature_C")
    recipe_p = _number(recipe.get("pressure_Pa"), "recipe.pressure_Pa")
    expect(_close(recipe_t, requested["temperature_C"]),
           "thermal_request_matches_recipe",
           f"thermal: recipe {recipe_t} C != draft {requested['temperature_C']} C")
    expect(_close(recipe_p, requested["pressure_Pa"]),
           "pressure_request_matches_recipe",
           f"pressure: recipe {recipe_p} Pa != draft {requested['pressure_Pa']} Pa")

    # Source identity: draft source digest must match the bound template digest.
    bound_sha = source_sum.get("template_sha256") or source_sum.get("fingerprint")
    draft_sha = source_req.get("sha256")
    if draft_sha is not None or bound_sha is not None:
        expect(draft_sha is not None and bound_sha is not None and draft_sha == bound_sha,
               "source_digest_matches",
               f"source: draft sha {draft_sha!r} != bound template sha {bound_sha!r}")
    else:
        checks["source_digest_matches"] = None
    if source_req.get("id") and source_sum.get("source_id"):
        expect(source_req["id"] == source_sum["source_id"], "source_id_matches",
               f"source: draft id {source_req['id']!r} != bound {source_sum['source_id']!r}")

    # ---- written native input -------------------------------------------
    written_recipe_sha = summary.get("recipe_sha256")
    input_record = summary.get("input")
    if not isinstance(written_recipe_sha, str) or not written_recipe_sha:
        raise EvidenceError("summary.recipe_sha256: missing written recipe digest")
    if not isinstance(input_record, dict):
        raise EvidenceError("summary.input: missing written input record")
    written = {
        "recipe_sha256": written_recipe_sha,
        "input_record": deepcopy(input_record),
        "summary_inputs": deepcopy(summary.get("inputs")),
        "native_input_file": None,
    }
    expect(input_record.get("recipe_sha256") == written_recipe_sha,
           "written_recipe_digest_consistent",
           f"written: summary.input.recipe_sha256 {input_record.get('recipe_sha256')!r} != {written_recipe_sha!r}")
    if written_file is not None:
        file_sha = _sha256_file(written_file)
        written["native_input_file"] = {
            "path": str(written_file.relative_to(case_path).as_posix()),
            "sha256": file_sha,
            "expected_sha256": input_record.get("sha256"),
        }
        expect(file_sha == input_record.get("sha256"),
               "written_input_file_digest_matches",
               f"written input: {written['native_input_file']['path']} sha {file_sha} != {input_record.get('sha256')!r}")
        input_body = _read_json(written_file)
        written["activity"] = deepcopy(input_body.get("activity"))
        written["temperature_C"] = input_body.get("temperature_C")
        written["pressure_Pa"] = input_body.get("pressure_Pa")
        written["phases"] = deepcopy(input_body.get("phases"))
        written["totals"] = deepcopy(input_body.get("totals"))
        written["water_mol"] = input_body.get("water_mol")
        expect(input_body.get("recipe_sha256") == written_recipe_sha,
               "written_input_recipe_digest_matches",
               "written input: native/input.json recipe_sha256 differs from summary")
        wait = input_body.get("activity") if isinstance(input_body.get("activity"), dict) else {}
        expect(wait.get("code") == requested["aqueous_model"]
               and wait.get("background") == requested["aqueous_background"]
               and wait.get("gas") == (requested["gas_eos"] if requested["gas_eos"] is not None else "-")
               and _close_list(wait.get("params"), req_params),
               "written_activity_matches_requested",
               f"written activity {wait!r} != requested code/background/gas/params")
        expect(_close(input_body.get("temperature_C"), requested["temperature_C"])
               and _close(input_body.get("pressure_Pa"), requested["pressure_Pa"]),
               "written_thermal_matches_requested",
               "written input: temperature/pressure differ from requested draft")
        recipe_file = case_path / "native" / "recipe.json"
        if recipe_file.is_file() and isinstance(recipe, dict):
            try:
                archived_recipe = _read_json(recipe_file)
            except (OSError, ValueError) as exc:
                raise EvidenceError(f"native/recipe.json unreadable: {exc}") from exc
            expect(archived_recipe == recipe, "written_recipe_file_matches_requested",
                   "written native/recipe.json differs from curated recipe")
    else:
        checks["written_input_file_digest_matches"] = None
        checks["written_input_recipe_digest_matches"] = None
        checks["written_activity_matches_requested"] = None
        checks["written_thermal_matches_requested"] = None
        checks["written_recipe_file_matches_requested"] = None
    if isinstance(summary.get("inputs"), dict) and summary["inputs"].get("phases") is not None:
        expect(list(summary["inputs"]["phases"]) == list(recipe.get("phases") or requested["minerals"]),
               "written_summary_phases_match_recipe",
               "written summary.inputs.phases differs from recipe phases")
    else:
        checks["written_summary_phases_match_recipe"] = None

    # ---- native activity vs request / capability ------------------------
    native_params, pmc = _activity_params(activity, len(req_params))
    if native_params is None:
        raise EvidenceError("native aqueous activity missing effective parameters/PMc")
    param_checks = {
        "activity_code_matches_requested": code == requested["aqueous_model"],
        "activity_background_matches_requested": activity.get("background") == requested["aqueous_background"],
        "activity_params_match_requested": _close_list(native_params, req_params)
        and (pmc is None or len(pmc) < len(req_params)
             or _close_list(pmc[:len(req_params)], req_params)),
    }
    if requested["aqueous_mode"] and activity.get("mode"):
        param_checks["activity_mode_matches_requested"] = activity.get("mode") == requested["aqueous_mode"]
    for name, ok in param_checks.items():
        expect(ok, name, f"native activity mismatch ({name}): "
                         f"requested code/background/params="
                         f"{requested['aqueous_model']}/{requested['aqueous_background']}/{req_params!r} "
                         f"native={activity!r}")

    closed_caps, ct_caps = _capability_blocks(summary)
    capability_entry = _capability_entry(closed_caps, code)
    if closed_caps is not None:
        supported_codes = closed_caps.get("supported_aqueous_codes")
        if isinstance(supported_codes, list):
            expect(code in supported_codes, "activity_code_supported_by_source",
                   f"native activity code {code!r} not in source supported codes {supported_codes!r}")
        if capability_entry is not None:
            cap_smod = _smod_list(capability_entry.get("sMod"))
            expect(cap_smod == sMod, "activity_smod_matches_capability",
                   f"native sMod {sMod!r} != capability sMod {cap_smod!r}")
            expect(capability_entry.get("native_key") == activity.get("native_key"),
                   "activity_native_key_matches_capability",
                   f"native key {activity.get('native_key')!r} != capability {capability_entry.get('native_key')!r}")
            expect(capability_entry.get("background") == activity.get("background"),
                   "activity_background_matches_capability",
                   f"native background {activity.get('background')!r} != capability {capability_entry.get('background')!r}")
        else:
            checks["activity_smod_matches_capability"] = None
            checks["activity_native_key_matches_capability"] = None
            checks["activity_background_matches_capability"] = None
    else:
        checks["activity_code_supported_by_source"] = None
        checks["activity_smod_matches_capability"] = None
        checks["activity_native_key_matches_capability"] = None
        checks["activity_background_matches_capability"] = None

    # ---- activity contract (root report and/or native receipt) ----------
    contracts: list[tuple[str, dict]] = []
    root_activity = summary.get("activity")
    if isinstance(root_activity, dict) and isinstance(root_activity.get("contract"), dict):
        contracts.append(("summary.activity.contract", root_activity["contract"]))
    receipt_contract = None
    if isinstance(native_receipt, dict):
        receipt_activity = native_receipt.get("activity")
        if isinstance(receipt_activity, dict):
            if isinstance(receipt_activity.get("contract"), dict):
                receipt_contract = receipt_activity["contract"]
                contracts.append(("native_receipt.activity.contract", receipt_contract))
            receipt_native = receipt_activity.get("native")
            if isinstance(receipt_native, dict):
                for key in ("code", "sMod", "native_key", "background"):
                    left = activity.get(key)
                    right = receipt_native.get(key)
                    if key == "sMod":
                        right = _smod_list(receipt_native.get("sMod"))
                    expect(left == right, f"native_receipt_activity_{key}_matches",
                           f"native receipt activity {key} {right!r} != summary {left!r}")
                rp, _ = _activity_params(receipt_native, len(req_params))
                if rp is not None:
                    expect(_close_list(rp, native_params),
                           "native_receipt_activity_params_match",
                           f"native receipt params {rp!r} != summary {native_params!r}")
    contract_effective = None
    for location, contract in contracts:
        if contract.get("conflict") is True:
            expect(False, "activity_contract_no_conflict",
                   f"{location}: conflict is true")
        else:
            checks.setdefault("activity_contract_no_conflict", None)
        if contract.get("supported") is False:
            expect(False, "activity_contract_supported",
                   f"{location}: supported is false")
        else:
            checks.setdefault("activity_contract_supported", None)
        req = contract.get("requested") if isinstance(contract.get("requested"), dict) else {}
        eff = contract.get("effective") if isinstance(contract.get("effective"), dict) else {}
        if req:
            expect(req.get("code") == requested["aqueous_model"]
                   and req.get("background") == requested["aqueous_background"]
                   and (req.get("params") is None or _close_list(req.get("params"), req_params)),
                   "activity_contract_request_matches_draft",
                   f"{location}: requested {req!r} != draft code/background/params")
        if eff:
            contract_effective = eff
            eff_smod = _smod_list(eff.get("sMod"))
            eff_params = eff.get("params")
            expect(eff.get("code") == code
                   and eff_smod == sMod
                   and eff.get("background") == activity.get("background")
                   and (eff.get("native_key") is None or eff.get("native_key") == activity.get("native_key"))
                   and (eff_params is None or _close_list(eff_params, native_params)),
                   "activity_contract_effective_matches_native",
                   f"{location}: effective {eff!r} != native {code}/{sMod}/{native_params}")
    if not contracts:
        checks["activity_contract_no_conflict"] = None
        checks["activity_contract_supported"] = None
        checks["activity_contract_request_matches_draft"] = None
        checks["activity_contract_effective_matches_native"] = None
    if receipt_contract is not None and root_activity and isinstance(root_activity.get("contract"), dict):
        # Both copies must describe the same effective model.
        a = root_activity["contract"].get("effective") or {}
        b = receipt_contract.get("effective") or {}
        expect(a.get("code") == b.get("code")
               and _smod_list(a.get("sMod")) == _smod_list(b.get("sMod")),
               "activity_contract_copies_consistent",
               "root and receipt activity contracts disagree")
    else:
        checks["activity_contract_copies_consistent"] = None

    # Parameter source and provenance.
    default_params = None
    if capability_entry is not None:
        raw_default = capability_entry.get("default_params")
        if isinstance(raw_default, list) and all(type(x) in (int, float) for x in raw_default):
            default_params = [float(x) for x in raw_default]
    matches_default = _close_list(default_params, req_params) if default_params is not None else None
    if matches_default is False:
        origin = "user_modified_from_capability_default"
    elif matches_default is True:
        origin = "capability_default"
    else:
        origin = "native_contract_only"
    parameters_source = {
        "origin": origin,
        "capability_entry": capability_entry,
        "default_params": default_params,
        "requested_params": req_params,
        "native_params": native_params,
        "native_PMc": pmc,
        "matches_capability_default": matches_default,
        "editable_indices": (capability_entry.get("editable") if capability_entry else None),
        "family": activity.get("family"),
        "native_key": activity.get("native_key"),
        "native_name": activity.get("native_name"),
        "sMod": sMod,
        "raw_sMod": activity.get("raw_sMod"),
        "all_sMod": deepcopy(activity.get("all_sMod")),
        "LsMod": deepcopy(activity.get("LsMod")),
        "validity": deepcopy((contract_effective or {}).get("validity")),
        "warning": (contract_effective or {}).get("warning"),
        "parameter_warnings": deepcopy((contract_effective or {}).get("parameter_warnings")),
        "parameter_set_sha256": (summary.get("activity") or {}).get("parameter_set_sha256")
        if isinstance(summary.get("activity"), dict) else None,
        "native_warnings": deepcopy(activity.get("warnings")),
        "summary_source": {
            key: deepcopy(source_sum.get(key)) for key in (
                "source_id", "source_name", "path", "sha256", "template_sha256",
                "fingerprint", "temperature_window_C", "pressure_window_Pa")
            if key in source_sum
        },
    }

    # ---- readback, solve status, checks, closure ------------------------
    bcc_checks = bcc.get("checks")
    all_checks = dict(summary_checks)
    if isinstance(bcc_checks, dict):
        for key, value in bcc_checks.items():
            if key in all_checks and all_checks[key] != value:
                expect(False, "summary_and_bcc_checks_consistent",
                       f"checks: summary {key}={all_checks[key]!r} != bcc {value!r}")
            all_checks[key] = value
    else:
        checks["summary_and_bcc_checks_consistent"] = None
    expect(_all_checks_true(summary_checks), "summary_checks_all_true",
           f"summary checks not all true: {summary_checks}")
    if isinstance(bcc_checks, dict):
        expect(_all_checks_true(bcc_checks), "bcc_checks_all_true",
               f"bcc checks not all true: {bcc_checks}")
    else:
        checks["bcc_checks_all_true"] = None

    closure_ok = bcc.get("closure_ok")
    expect(closure_ok is True, "closure_ok", f"bcc.closure_ok is {closure_ok!r}")
    if "mass_and_charge_balance" in all_checks:
        expect(closure_ok is all_checks.get("mass_and_charge_balance") or closure_ok is True,
               "closure_matches_mass_charge_check",
               "bcc.closure_ok disagrees with mass_and_charge_balance check")

    statuses: dict[str, Any] = {"bcc.solve_status": bcc.get("solve_status")}
    if isinstance(readback.get("resolve"), dict):
        statuses["readback.resolve.status"] = readback["resolve"].get("status")
    if isinstance(readback.get("cold_solve"), dict):
        statuses["readback.cold_solve.status"] = readback["cold_solve"].get("status")
    if statuses["bcc.solve_status"] is None:
        raise EvidenceError("summary.bcc.solve_status: missing native solve status")
    if any(value is not None for value in statuses.values()):
        values = [value for value in statuses.values() if value is not None]
        expect(all(value == values[0] for value in values), "solve_status_consistent",
               f"solve statuses disagree: {statuses}")
    else:
        checks["solve_status_consistent"] = False
    solve_status = statuses["bcc.solve_status"]

    # Readback vs bcc scalar identity.
    for field in ("pH", "IS", "Eh", "Gs", "mass_balance_residual", "temperature_C", "pressure_Pa"):
        if field in readback and field in bcc:
            expect(_close(readback[field], bcc[field]), f"readback_matches_bcc_{field}",
                   f"readback.{field}={readback[field]!r} != bcc.{field}={bcc[field]!r}")
    # Readback activity / bcc model fields where the source supplies them.
    if readback.get("activity_code") is not None:
        expect(readback["activity_code"] == code, "readback_activity_code_matches",
               f"readback.activity_code {readback['activity_code']!r} != {code!r}")
    else:
        checks["readback_activity_code_matches"] = None
    if bcc.get("aqueous_model") is not None:
        expect(bcc["aqueous_model"] == code, "bcc_activity_code_matches",
               f"bcc.aqueous_model {bcc['aqueous_model']!r} != {code!r}")
    else:
        checks["bcc_activity_code_matches"] = None
    if bcc.get("aqueous_sMod") is not None:
        expect(_smod_list(bcc["aqueous_sMod"]) == sMod, "bcc_activity_smod_matches",
               f"bcc.aqueous_sMod {bcc['aqueous_sMod']!r} != {sMod!r}")
    else:
        checks["bcc_activity_smod_matches"] = None

    readback_t = _number(readback.get("temperature_C"), "readback.temperature_C")
    readback_p = _number(readback.get("pressure_Pa"), "readback.pressure_Pa")
    expect(_close(readback_t, requested["temperature_C"]), "readback_thermal_matches_requested",
           f"readback temperature {readback_t} != requested {requested['temperature_C']}")
    expect(_close(readback_p, requested["pressure_Pa"]), "readback_pressure_matches_requested",
           f"readback pressure {readback_p} != requested {requested['pressure_Pa']}")
    if "temperature_C" in bcc:
        expect(_close(bcc["temperature_C"], requested["temperature_C"]), "bcc_thermal_matches_requested",
               f"bcc temperature {bcc['temperature_C']} != requested {requested['temperature_C']}")
    if "pressure_Pa" in bcc:
        expect(_close(bcc["pressure_Pa"], requested["pressure_Pa"]), "bcc_pressure_matches_requested",
               f"bcc pressure {bcc['pressure_Pa']} != requested {requested['pressure_Pa']}")

    # Cold-load / cold-solve deltas if present in legacy SUPCRTBL readback.
    cold_load = readback.get("cold_load")
    if isinstance(cold_load, dict):
        tolerances = {"pH_diff": 1e-9, "IS_diff": 1e-12, "Gs_diff": 1e-6}
        ok = True
        for key, tol in tolerances.items():
            if key in cold_load:
                value = _number(cold_load[key], f"readback.cold_load.{key}")
                scale = max(1.0, abs(float(readback.get("Gs") or 0.0))) if key == "Gs_diff" else 1.0
                ok = ok and abs(value) <= tol * scale
        expect(ok, "cold_load_within_tolerance",
               f"readback.cold_load deltas exceed tolerance: {cold_load!r}")
    else:
        checks["cold_load_within_tolerance"] = None
    cold_solve = readback.get("cold_solve")
    if isinstance(cold_solve, dict):
        tolerances = {"pH_diff": 1e-4, "IS_diff": 1e-6, "Gs_diff": 1e-4}
        ok = True
        for key, tol in tolerances.items():
            if key in cold_solve:
                value = _number(cold_solve[key], f"readback.cold_solve.{key}")
                scale = max(1.0, abs(float(readback.get("Gs") or 0.0))) if key == "Gs_diff" else 1.0
                ok = ok and abs(value) <= tol * scale
        expect(ok, "cold_solve_within_tolerance",
               f"readback.cold_solve deltas exceed tolerance: {cold_solve!r}")
    else:
        checks["cold_solve_within_tolerance"] = None

    # Gas state agreement: disabled gas stays disabled; enabled gas carries code.
    gas_req = requested["gas_eos"] if requested["gas_eos"] is not None else "-"
    bcc_gas_code = bcc.get("gas_code")
    readback_gas_code = readback.get("gas_code")
    if gas_req == "-":
        if bcc_gas_code is not None:
            expect(bcc_gas_code == "-" and bcc.get("gas_enabled") is False,
                   "gas_disabled_state_matches_request",
                   f"requested gas disabled but bcc gas_code={bcc_gas_code!r} enabled={bcc.get('gas_enabled')!r}")
        elif "gas_disabled" in all_checks:
            expect(all_checks["gas_disabled"] is True, "gas_disabled_state_matches_request",
                   "gas_disabled check is not true")
        else:
            checks["gas_disabled_state_matches_request"] = None
        if readback_gas_code is not None:
            expect(readback_gas_code == "-", "readback_gas_code_matches_request",
                   f"requested gas disabled but readback gas_code={readback_gas_code!r}")
        else:
            checks["readback_gas_code_matches_request"] = None
    else:
        if bcc_gas_code is not None:
            expect(bcc_gas_code == gas_req and bcc.get("gas_enabled") is True,
                   "gas_enabled_state_matches_request",
                   f"requested gas {gas_req!r} but bcc gas_code={bcc_gas_code!r} enabled={bcc.get('gas_enabled')!r}")
        if readback_gas_code is not None:
            expect(readback_gas_code == gas_req, "readback_gas_code_matches_request",
                   f"requested gas {gas_req!r} but readback gas_code={readback_gas_code!r}")
    gas_summary = summary.get("gas")
    gas_report = None
    if isinstance(gas_summary, dict):
        gas_report = {
            "code": gas_summary.get("code"),
            "name": gas_summary.get("name"),
            "phase": gas_summary.get("phase"),
            "species": deepcopy(gas_summary.get("species")),
            "phase_amount_mol": gas_summary.get("phase_amount_mol"),
            "composition": deepcopy(gas_summary.get("composition")),
            "fugacity_bar": deepcopy(gas_summary.get("fugacity_bar")),
            "parameters_origin": gas_summary.get("parameters_origin"),
            "parameter_set_sha256": (gas_summary.get("parameter_set") or {}).get("sha256"),
            "write_check_status": (gas_summary.get("write_check") or {}).get("status"),
        }
        nr = gas_summary.get("native_readback") or {}
        gas_report["native_readback"] = {
            key: deepcopy(nr.get(key)) for key in (
                "x", "gamma_native", "gamma_eval", "pparc_native_bar",
                "fDQF_native", "fugacity_bar", "phi", "Z",
                "molar_volume_cm3", "warnings") if key in nr
        }
        if gas_req != "-":
            expect(gas_summary.get("code") == gas_req, "gas_report_code_matches_request",
                   f"summary.gas.code {gas_summary.get('code')!r} != requested {gas_req!r}")

    # Native receipt cross-checks.
    if isinstance(native_receipt, dict):
        if native_receipt.get("recipe_sha256") is not None:
            expect(native_receipt.get("recipe_sha256") == written_recipe_sha,
                   "native_receipt_recipe_digest_matches",
                   f"receipt recipe_sha256 {native_receipt.get('recipe_sha256')!r} != {written_recipe_sha!r}")
        if native_receipt.get("checks") is not None:
            expect(dict(native_receipt.get("checks") or {}) == dict(summary_checks),
                   "native_receipt_checks_match_summary",
                   "native receipt checks differ from summary checks")
        if native_receipt.get("temperature_C") is not None:
            expect(_close(native_receipt.get("temperature_C"), requested["temperature_C"]),
                   "native_receipt_thermal_matches_requested",
                   "native receipt temperature differs from draft")
        if native_receipt.get("pressure_Pa") is not None:
            expect(_close(native_receipt.get("pressure_Pa"), requested["pressure_Pa"]),
                   "native_receipt_pressure_matches_requested",
                   "native receipt pressure differs from draft")
        receipt_readback = native_receipt.get("readback")
        if isinstance(receipt_readback, dict):
            for field in ("pH", "IS", "Eh", "Gs", "mass_balance_residual"):
                if field in receipt_readback and field in readback:
                    expect(_close(receipt_readback[field], readback[field]),
                           f"native_receipt_readback_{field}_matches",
                           f"native receipt readback.{field} differs from summary")
    else:
        checks["native_receipt_recipe_digest_matches"] = None
        checks["native_receipt_checks_match_summary"] = None
        checks["native_receipt_thermal_matches_requested"] = None
        checks["native_receipt_pressure_matches_requested"] = None

    # Legacy summary path itself is required to have matched native receipt's
    # contract/native values above when a receipt exists; keep its location.

    # ---- applicability --------------------------------------------------
    T_now = requested["temperature_C"]
    P_now = requested["pressure_Pa"]
    t_window = closed_caps.get("temperature_window_C") if isinstance(closed_caps, dict) else None
    p_window = closed_caps.get("pressure_window_Pa") if isinstance(closed_caps, dict) else None
    if t_window is None and isinstance(ct_caps, dict):
        t_window = ct_caps.get("temperature_window_C")
    if p_window is None and isinstance(ct_caps, dict):
        p_window = ct_caps.get("pressure_window_Pa")
    within = None
    if isinstance(t_window, list) and len(t_window) == 2 and isinstance(p_window, list) and len(p_window) == 2:
        within = (float(t_window[0]) <= T_now <= float(t_window[1])
                  and float(p_window[0]) <= P_now <= float(p_window[1]))
        expect(within, "point_within_compiler_window",
               f"requested T/P ({T_now} C, {P_now} Pa) outside compiler window "
               f"({t_window}, {p_window})")
        if "point_in_window" in all_checks:
            expect(all_checks["point_in_window"] is within, "point_in_window_check_matches_window",
                   "checks.point_in_window disagrees with computed window")
    else:
        checks["point_within_compiler_window"] = None
        checks["point_in_window_check_matches_window"] = None
    if "point_in_window" in all_checks and within is None:
        expect(all_checks["point_in_window"] is True, "point_in_window_check_true",
               "checks.point_in_window is not true")

    ct = ct_caps if isinstance(ct_caps, dict) else {}
    closed = closed_caps if isinstance(closed_caps, dict) else {}
    applicability = {
        "temperature_C": T_now,
        "pressure_Pa": P_now,
        "temperature_window_C": deepcopy(t_window),
        "pressure_window_Pa": deepcopy(p_window),
        "within_compiler_window": within,
        "point_in_window_check": all_checks.get("point_in_window"),
        "capabilities_available": bool(closed or ct),
        "compiler": closed.get("compiler") or ct.get("compiler"),
        "scope": closed.get("scope") or ct.get("window_scope"),
        "compiler_note": closed.get("note"),
        "ct_projection_supported": ct.get("supported") if ct else None,
        "ct_projection_note": ct.get("note"),
        "gas_supported": (closed.get("gas") if closed else None),
        "gas_reason": ((closed.get("gas_eos") or {}).get("reason")
                       if isinstance(closed.get("gas_eos"), dict) else None),
        "ionic_strength_mol_kg": readback.get("IS"),
        "activity_validity": deepcopy((contract_effective or {}).get("validity")),
        "activity_warning": (contract_effective or {}).get("warning"),
        "bulk_note": bcc.get("note"),
        "thermal_coverage": deepcopy(ct.get("thermal_coverage")) if isinstance(ct.get("thermal_coverage"), dict) else None,
        "verification_boundary": (
            "编译器已验证温压窗口与闭合单格结果；不证明超出窗口、CT 投影、开放体系或地史适用性，"
            "不等同于数据库全局科学适用范围"),
    }

    report = {
        "schema": SCHEMA,
        "id": case_id,
        "source": {
            "draft": deepcopy(source_req),
            "bound": {key: deepcopy(source_sum.get(key)) for key in (
                "source_id", "source_name", "path", "sha256", "template_sha256",
                "fingerprint", "temperature_window_C", "pressure_window_Pa",
                "version", "database", "database_sha256") if key in source_sum},
            "capabilities": deepcopy(summary.get("source", {}).get("capabilities")),
        },
        "requested": requested,
        "written": written,
        "native_activity": {
            "extracted_from": activity_location,
            "code": code,
            "name": activity.get("name"),
            "native_key": activity.get("native_key"),
            "native_name": activity.get("native_name"),
            "family": activity.get("family"),
            "background": activity.get("background"),
            "mode": activity.get("mode"),
            "sMod": sMod,
            "raw_sMod": activity.get("raw_sMod"),
            "all_sMod": deepcopy(activity.get("all_sMod")),
            "LsMod": deepcopy(activity.get("LsMod")),
            "PMc": pmc,
            "params": native_params,
            "parameters": deepcopy(activity.get("parameters")),
            "warnings": deepcopy(activity.get("warnings")),
        },
        "parameters_source": parameters_source,
        "readback": deepcopy(readback),
        "actual": {
            "pH": readback.get("pH"),
            "IS": readback.get("IS"),
            "Eh": readback.get("Eh"),
            "Gs": readback.get("Gs"),
            "mass_balance_residual": readback.get("mass_balance_residual"),
            "phases": deepcopy(readback.get("phases")),
            "phase_amounts": deepcopy(bcc.get("phase_amounts")),
            "bulk_inputs": deepcopy(bcc.get("bulk_inputs")),
            "bulk_audit": deepcopy(summary.get("bulk_audit")),
            "water_mol": readback.get("water_mol"),
            "temperature_C": readback.get("temperature_C"),
            "pressure_Pa": readback.get("pressure_Pa"),
        },
        "solve": {
            "status": solve_status,
            "statuses": statuses,
            "closure_ok": closure_ok,
            "checks": deepcopy(all_checks),
            "checks_all_true": _all_checks_true(all_checks),
            "note": bcc.get("note"),
        },
        "gas": gas_report,
        "applicability": applicability,
        "runtime": deepcopy(summary.get("runtime")),
        "bundle": {
            "manifest_check": deepcopy(manifest_check),
            "design_bundle": deepcopy(summary.get("design_bundle")),
            "native_receipt_schema": (native_receipt or {}).get("schema")
            if isinstance(native_receipt, dict) else None,
            "native_export_entry": deepcopy(summary.get("entry")),
            "recipe_sha256": written_recipe_sha,
        },
        "consistency": {
            "ok": not errors,
            "checks": checks,
            "errors": errors,
        },
    }
    if strict and errors:
        raise EvidenceError("evidence consistency failed: " + "; ".join(errors))
    return report


def curate_archive_result(result_path: str | Path, *, case_dir: str | Path | None = None,
                          strict: bool = True) -> dict:
    """Read an archived result without modifying it and produce a new report."""
    path = Path(result_path)
    record = _read_json(path)
    if not isinstance(record, dict):
        raise EvidenceError(f"{path}: result JSON must be a mapping")
    for key in ("summary", "draft", "recipe"):
        if key not in record:
            raise EvidenceError(f"{path}: missing top-level {key}")
    if case_dir is None:
        candidate = path.parent.parent / "cases" / str(record.get("id") or path.stem)
        if candidate.is_dir():
            case_dir = candidate
    return build_evidence_report(
        record.get("id") or path.stem, record["summary"], record["draft"],
        record["recipe"], case_dir=case_dir, strict=strict)


def verify_evidence_report(report: dict, *, strict: bool = True) -> dict:
    """Re-check internal report invariants without needing the source JSON."""
    errors: list[str] = []
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise EvidenceError(f"report schema must be {SCHEMA}")
    req = report.get("requested") or {}
    native = report.get("native_activity") or {}
    written = report.get("written") or {}
    source = report.get("parameters_source") or {}
    readback = report.get("readback") or {}
    solve = report.get("solve") or {}
    consistency = report.get("consistency") or {}
    if not consistency.get("ok"):
        errors.append("consistency.ok is not true")
    if not native.get("code") or not native.get("sMod"):
        errors.append("native_activity missing code/sMod")
    if native.get("code") != req.get("aqueous_model"):
        errors.append("native_activity.code differs from requested.aqueous_model")
    if not _close_list(source.get("native_params"), source.get("requested_params")):
        errors.append("parameters_source native/requested params differ")
    if source.get("native_key") != native.get("native_key"):
        errors.append("parameters_source native_key differs from native_activity")
    if solve.get("status") is None:
        errors.append("solve.status missing")
    if solve.get("closure_ok") is not True:
        errors.append("solve.closure_ok is not true")
    if not solve.get("checks_all_true"):
        errors.append("solve.checks_all_true is not true")
    app = report.get("applicability") or {}
    if app.get("within_compiler_window") is False:
        errors.append("applicability window check failed")
    if not written.get("recipe_sha256"):
        errors.append("written.recipe_sha256 missing")
    if readback.get("temperature_C") is not None and req.get("temperature_C") is not None:
        if not _close(readback["temperature_C"], req["temperature_C"]):
            errors.append("readback temperature differs from requested")
    if readback.get("pressure_Pa") is not None and req.get("pressure_Pa") is not None:
        if not _close(readback["pressure_Pa"], req["pressure_Pa"]):
            errors.append("readback pressure differs from requested")
    if errors and strict:
        raise EvidenceError("report field consistency failed: " + "; ".join(errors))
    return {"ok": not errors, "errors": errors}
