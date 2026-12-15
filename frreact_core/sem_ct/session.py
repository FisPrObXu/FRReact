"""Project-owned SEM session state; no writes outside project results/input."""
from __future__ import annotations
import csv, json, shutil, time
from pathlib import Path
import numpy as np
from .io import read_sem_tiff, extract_docx_images, read_eds_raw, sha256_file
from .geometry import fit_similarity_2d, apply_2d, target_errors, matrix_to_params
from .ct import ct_slice, load_ct

SESSION_SCHEMA = "ctpro-sem-session/1.0"
SESSION_RUN_ID = "sem_registration"


def _json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def _write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _ensure_run(store, project_id, reset=False):
    run_id = SESSION_RUN_ID
    try:
        run = store.run_dir(project_id, run_id)
        manifest = store.read_manifest(project_id, run_id)
    except Exception:
        run = None
    if run is None:
        store.create_run(project_id, scenario_id="SEM_CT", title="SEM–CT 配准与反应结构",
                         run_type="sem_registration", run_id=run_id,
                         status="SEM_SESSION",
                         parameters={"scope": "SEM internal organisation; 2D section registration; no 3D extrapolation"})
    return store.run_dir(project_id, run_id)


def create_or_load(store, project_id, *, sem_tiff=None, docx=None, audit=None,
                   eds_raw=None, rpl=None, reset=False):
    project = store.project_dir(project_id)
    run = _ensure_run(store, project_id)
    sdir = run / "sem_registration"
    session_path = sdir / "session.json"
    if session_path.is_file() and not reset:
        return load(store, project_id)
    sdir.mkdir(parents=True, exist_ok=True)
    (project / "input" / "SEM").mkdir(parents=True, exist_ok=True)
    inputs = {}
    if sem_tiff:
        src = Path(sem_tiff)
        dest = project / "input" / "SEM" / src.name
        if not dest.is_file() or sha256_file(dest) != sha256_file(src):
            shutil.copyfile(src, dest)
        inputs["sem_tiff"] = {"source": str(src), "project_path": str(dest.relative_to(project)),
                              "sha256": sha256_file(dest), "bytes": dest.stat().st_size}
        sem_meta = read_sem_tiff(dest)
    else:
        sem_meta = _json(sdir / "sem_metadata.json", {}) or {}
    if docx:
        src = Path(docx)
        dest = project / "input" / "SEM" / src.name
        if not dest.is_file() or sha256_file(dest) != sha256_file(src):
            shutil.copyfile(src, dest)
        inputs["docx"] = {"source": str(src), "project_path": str(dest.relative_to(project)),
                          "sha256": sha256_file(dest), "bytes": dest.stat().st_size}
        audit_obj = _json(audit, {}) if audit else {}
        report = extract_docx_images(dest, sdir / "inputs" / "eds_report", audit_obj)
        inputs["docx_images"] = report
    if audit:
        src = Path(audit)
        dest = project / "input" / "SEM" / src.name
        shutil.copyfile(src, dest)
        inputs["audit"] = {"source": str(src), "project_path": str(dest.relative_to(project)),
                           "sha256": sha256_file(dest)}
    eds_meta = None
    if eds_raw:
        eds_meta = read_eds_raw(eds_raw, rpl)
        eds_meta["project_reference"] = "EXTERNAL_RAW_NOT_COPIED"
        inputs["eds_raw"] = {"path": str(eds_raw), "sha256": eds_meta["sha256"],
                             "bytes": eds_meta["bytes"], "copied": False,
                             "rpl_path": eds_meta["rpl_path"], "rpl_sha256": eds_meta["rpl_sha256"],
                             "reason": "Raw cube and RPL retained at the source, referenced by SHA256"}
        _write(sdir / "eds_raw_meta.json", eds_meta)
    _write(sdir / "input_receipt.json", {
        "schema": "ctpro-sem-input-receipt/1.0", "project_id": project_id,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inputs": inputs, "original_files_untouched": True})
    _write(sdir / "sem_metadata.json", sem_meta)
    geojson = {"type": "FeatureCollection", "features": [], "properties": {
        "schema": "ctpro-sem-interpretation/1.0",
        "classes": ["RESOLVED_VOID", "Fe_S_CANDIDATE", "Ca_S_O_CANDIDATE", "Si_Al_MATRIX",
                    "Na_Cl_CANDIDATE", "PREPARATION_DAMAGE", "UNRESOLVED"],
        "types": ["observed_2d"], "note": "candidate phases are not confirmed minerals"}}
    _write(sdir / "interpretation.geojson", geojson)
    with (sdir / "landmarks.csv").open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(["id", "sem_u_px", "sem_v_px", "ct_u_px", "ct_v_px",
                                 "role", "object_id", "note", "residual_px"])
    session = {
        "schema": SESSION_SCHEMA, "project_id": project_id, "run_id": SESSION_RUN_ID,
        "session_dir": str(sdir.relative_to(run)),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sample_identity": {
            "status": "AWAITING_USER_CONFIRMATION",
            "project_candidate": project_id,
            "evidence": "SEM report is labelled 项目 2_区 18; CT project is 57R-1W18-21. The supplied audit states sample identity is NOT_CONFIRMED. User must confirm same physical sample and observed surface.",
            "confirmed_by": None, "confirmed_utc": None,
        },
        "sem": {"tiff": inputs.get("sem_tiff"), "metadata_file": "sem_metadata.json",
                "bse_pixel_size_um": sem_meta.get("pixel_size_um"),
                "field_of_view_mm": sem_meta.get("field_of_view_mm"),
                "pixel_convention": "pixel centre, u=column, v=row, zero-based"},
        "eds": {"report_images": inputs.get("docx_images", []),
                "raw_cube": ({"path": str(eds_raw), "hash": eds_meta["sha256"],
                              "energy_calibration": "UNKNOWN"} if eds_meta else None),
                "quantitative_elements": False,
                "T_EDS_to_BSE": {"status": "UNVERIFIED", "matrix": None,
                                 "note": "report maps are display/localisation images; no raw spectrum calibration"}},
        "ct": {"project_id": project_id, "volume_frame": "local CT frame; global direction UNKNOWN",
               "plane": {"axis": "XY", "index": None, "tilt_u_deg": 0.0, "tilt_v_deg": 0.0,
                         "status": "CANDIDATE_PLANE_NOT_YET_VERIFIED"}},
        "identity_confirmed": False,
        "registration": {"status": "UNLOCATED", "scope": "2D_SECTION_ONLY",
                         "transform_file": "transforms.json",
                         "note": "no 3D registration is claimed without confirmed identity, slice index and holdout validation"},
        "annotations": {"file": "interpretation.geojson", "count": 0},
        "status": "SEM_INTERNAL_PREVIEW",
        "limitations": [
            "Sample identity and observed surface are not confirmed.",
            "No CT slice index or direction is embedded in the supplied SEM screenshot.",
            "EDS report images are display images, not raw count matrices; no wt% is inferred.",
            "A 2D section transform is not a 3D registration or mineral volume.",
        ],
    }
    _write(sdir / "transforms.json", {
        "schema": "ctpro-sem-transforms/1.0",
        "T_SEM_to_CT_slice": None, "T_SEM_to_CT_world": None,
        "T_EDS_to_BSE": {"status": "UNVERIFIED", "matrix": None},
        "fixed_moving_convention": "matrix maps SEM pixel (u,v,1) -> CT section pixel (u,v,1); image resampling uses this direction; inverse must be requested explicitly",
        "status": "UNLOCATED"})
    _write(sdir / "registration_qc.json", {
        "schema": "ctpro-sem-registration-qc/1.0", "status": "UNLOCATED",
        "holdout": None, "fit_points": 0, "holdout_points": 0,
        "scope": "2D section only; synthetic tests are separate from real-data verification"})
    try:
        ct = load_ct(project)
        session["ct"].update({
            "source_path": ct["path"], "source_sha256": sha256_file(Path(ct["path"])),
            "array": ct["array_name"], "shape_zyx": ct["shape_zyx"],
            "spacing_xyz_m": ct["spacing_xyz_m"], "origin_xyz_m": ct["origin_xyz_m"],
            "parent_volume_dependency": "project input A_package geometry.vti; not embedded in SEM inputs",
        })
    except Exception as exc:
        session["ct"]["source_error"] = str(exc)
    _write(session_path, session)
    _write(sdir / "region_metrics.csv", [])
    return session


def _sdir(store, project_id):
    return store.run_dir(project_id, SESSION_RUN_ID) / "sem_registration"


def load(store, project_id):
    sdir = _sdir(store, project_id)
    session = _json(sdir / "session.json")
    if not session:
        raise FileNotFoundError("SEM session has not been created")
    # Resolve a compatibility migration only if a project-owned receipt exists.
    # The original session and historic render files remain untouched.
    migration = store.project_dir(project_id) / "results" / "sem_figures_v192_compat" / "metadata" / "figure_migration.json"
    if migration.is_file():
        record = _json(migration, {})
        if record.get("source_session_sha256") == sha256_file(sdir / "session.json"):
            merged = []
            for f in session.get("figures") or []:
                d = migration.parent.parent / "figures" / f["figure_id"]
                m = _json(d / "figure_manifest.json", {})
                if m.get("project_id") == project_id and m.get("scientific_status") == f["status"] and (d / "result.md").is_file():
                    f = {**f, "path": str(d), "files": {ext: str(d / f"{f['figure_id']}.{ext}") for ext in ("pdf", "svg", "png")}}
                merged.append(f)
            session["figures"] = merged
    session["landmarks"] = read_landmarks(store, project_id)
    session["qc"] = _json(sdir / "registration_qc.json", {})
    session["annotations_geojson"] = _json(sdir / "interpretation.geojson", {})
    return session


def read_landmarks(store, project_id):
    path = _sdir(store, project_id) / "landmarks.csv"
    rows = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for k in ("sem_u_px", "sem_v_px", "ct_u_px", "ct_v_px", "residual_px"):
                    if row.get(k) not in (None, ""):
                        row[k] = float(row[k])
                rows.append(row)
    return rows


def write_landmarks(store, project_id, rows):
    path = _sdir(store, project_id) / "landmarks.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "sem_u_px", "sem_v_px", "ct_u_px", "ct_v_px",
                    "role", "object_id", "note", "residual_px"])
        for r in rows:
            w.writerow([r.get(k, "") for k in ("id", "sem_u_px", "sem_v_px", "ct_u_px",
                                              "ct_v_px", "role", "object_id", "note", "residual_px")])


def add_landmark(store, project_id, payload):
    rows = read_landmarks(store, project_id)
    lid = payload.get("id") or f"LM{len(rows)+1:03d}"
    row = {"id": lid,
           "sem_u_px": float(payload["sem_u_px"]), "sem_v_px": float(payload["sem_v_px"]),
           "ct_u_px": float(payload["ct_u_px"]), "ct_v_px": float(payload["ct_v_px"]),
           "role": payload.get("role", "train"), "object_id": payload.get("object_id", "obj1"),
           "note": payload.get("note", ""), "residual_px": ""}
    rows.append(row); write_landmarks(store, project_id, rows)
    return row


def delete_landmark(store, project_id, landmark_id):
    rows = [r for r in read_landmarks(store, project_id) if r["id"] != landmark_id]
    write_landmarks(store, project_id, rows)
    return rows


def plane_slice(store, project_id, axis="XY", index=None, tilt_u_deg=0, tilt_v_deg=0):
    project = store.project_dir(project_id)
    return ct_slice(project, axis, index, tilt_u_deg, tilt_v_deg)


def register(store, project_id, *, ct_pixel_size_m=None, force=False):
    sdir = _sdir(store, project_id)
    session = load(store, project_id)
    rows = read_landmarks(store, project_id)
    train = [r for r in rows if r["role"] == "train"]
    hold = [r for r in rows if r["role"] == "holdout"]
    if len(train) < 3:
        raise ValueError("至少需要 3 个训练点对（建议 8–12 对，并留出 3–4 对独立验证）")
    m = fit_similarity_2d([[r["sem_u_px"], r["sem_v_px"]] for r in train],
                          [[r["ct_u_px"], r["ct_v_px"]] for r in train])
    residuals = {}
    for r in rows:
        pred = apply_2d(m, [[r["sem_u_px"], r["sem_v_px"]]])[0]
        residuals[r["id"]] = float(np.linalg.norm(pred - np.array([r["ct_u_px"], r["ct_v_px"]])))
    # Holdout independence check: a holdout point shares object_id with train.
    train_objs = {r["object_id"] for r in train}
    holdout_objs = {r["object_id"] for r in hold}
    independent = bool(hold) and not (holdout_objs & train_objs)
    holdout = None
    if len(hold) >= 3:
        px = ct_pixel_size_m
        holdout = target_errors(m, [[r["sem_u_px"], r["sem_v_px"]] for r in hold],
                                [[r["ct_u_px"], r["ct_v_px"]] for r in hold],
                                pixel_size_m=(px, px) if px else None)
        holdout["independent_objects"] = independent
        holdout["objects"] = sorted(holdout_objs)
    params = matrix_to_params(m)
    status = "PRELIMINARY_2D"
    if holdout:
        med = holdout["median_px"]; p95 = holdout["p95_px"]
        if not independent:
            status = "NEEDS_REVIEW_NOT_INDEPENDENT"
        elif med <= 1.0 and p95 <= 2.0:
            status = "2D_QC_PASSED_SECTION_ONLY"
        else:
            status = "NEEDS_REVIEW_HOLDOUT"
    if not session.get("identity_confirmed"):
        status = status + "_IDENTITY_UNCONFIRMED"
    # Store with explicit direction and scope.
    transforms = {
        "schema": "ctpro-sem-transforms/1.0",
        "T_SEM_to_CT_slice": m.tolist(), "T_CT_slice_to_SEM": np.linalg.inv(m).tolist(),
        "T_SEM_to_CT_world": None,
        "T_EDS_to_BSE": {"status": "UNVERIFIED", "matrix": None},
        "params": params, "fit_points": len(train), "holdout_points": len(hold),
        "pixel_size_assumption_m": ct_pixel_size_m,
        "fixed_moving_convention": "maps SEM (u,v,1) -> CT section (u,v,1); inverse explicit",
        "status": status,
        "scope": "2D_SECTION_ONLY; not a 3D registration; plane and identity must be separately verified",
        "mirror": params["mirror"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write(sdir / "transforms.json", transforms)
    qc = {"schema": "ctpro-sem-registration-qc/1.0", "status": status,
          "fit_points": len(train), "holdout_points": len(hold),
          "holdout": holdout, "residuals_px": residuals,
          "scale": params["scale"], "rotation_deg": params["rotation_deg"],
          "independent_objects": independent,
          "mirror": params["mirror"],
          "plane": session.get("ct", {}).get("plane"),
          "identity_confirmed": bool(session.get("identity_confirmed")),
          "scope": "2D section transform only; no 3D registration or volume extrapolation",
          "thresholds": {"median_px": 1.0, "p95_px": 2.0,
                         "registered_before_run": True,
                         "note": "project pilot thresholds; not an industry guarantee"}}
    _write(sdir / "registration_qc.json", qc)
    for r in rows:
        r["residual_px"] = round(residuals.get(r["id"], 0.0), 6)
    write_landmarks(store, project_id, rows)
    session["registration"] = {"status": status, "scope": "2D_SECTION_ONLY"}
    session["status"] = "2D_REGISTRATION_DIAGNOSTIC" if "QC_PASSED" in status else "SEM_INTERNAL_PREVIEW"
    _write(sdir / "session.json", session)
    return {"transform": transforms, "qc": qc, "landmarks": rows}


def set_plane(store, project_id, axis, index=None, tilt_u_deg=0, tilt_v_deg=0):
    sdir = _sdir(store, project_id)
    session = load(store, project_id)
    session["ct"]["plane"] = {"axis": axis, "index": index,
                              "tilt_u_deg": float(tilt_u_deg), "tilt_v_deg": float(tilt_v_deg),
                              "status": "CANDIDATE_PLANE_NOT_YET_VERIFIED"}
    _write(sdir / "session.json", session)
    return plane_slice(store, project_id, axis, index, tilt_u_deg, tilt_v_deg)


def confirm_identity(store, project_id, confirmed, note=""):
    sdir = _sdir(store, project_id)
    session = load(store, project_id)
    session["identity_confirmed"] = bool(confirmed)
    session["sample_identity"].update({"status": "USER_CONFIRMED" if confirmed else "AWAITING_USER_CONFIRMATION",
                                       "confirmed_by": "GUI_USER" if confirmed else None,
                                       "confirmed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) if confirmed else None,
                                       "confirmation_note": note})
    _write(sdir / "session.json", session)
    return session


def save_annotations(store, project_id, geojson):
    sdir = _sdir(store, project_id)
    _write(sdir / "interpretation.geojson", geojson)
    features = geojson.get("features", [])
    rows = []
    for f in features:
        props = f.get("properties", {})
        rows.append({
            "feature_id": f.get("id") or props.get("id", ""),
            "phase_candidate": props.get("phase_candidate", ""),
            "phase_confirmed": props.get("phase_confirmed", ""),
            "origin": props.get("origin", "unresolved"),
            "process": props.get("process", "unresolved"),
            "observed_or_inferred": props.get("observed_or_inferred", "observed_2d"),
            "phase_confidence": props.get("phase_confidence", ""),
            "registration_confidence": props.get("registration_confidence", ""),
            "area_um2": props.get("area_um2", ""),
            "evidence": props.get("phase_evidence", ""),
        })
    sdir.joinpath("region_metrics.csv").write_text(
        "\n".join([",".join(rows[0].keys())] + [",".join(str(r[k]) for k in rows[0]) for r in rows]) if rows else "",
        encoding="utf-8")
    session = load(store, project_id)
    session["annotations"] = {"file": "interpretation.geojson", "count": len(features)}
    _write(sdir / "session.json", session)
    return {"count": len(features)}


def metrics(store, project_id):
    session = load(store, project_id)
    geo = session.get("annotations_geojson") or {}
    px = (session.get("sem", {}) or {}).get("bse_pixel_size_um") or 0
    rows = []
    for f in geo.get("features", []):
        props = dict(f.get("properties", {}))
        geom = f.get("geometry", {})
        area_px = 0.0
        if geom.get("type") == "Polygon":
            for ring in geom.get("coordinates", []):
                a = np.asarray(ring, float)
                if len(a) >= 3:
                    area_px += 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) -
                                        np.dot(a[:, 1], np.roll(a[:, 0], 1)))
        rows.append({**props, "area_px2": area_px,
                     "area_um2": area_px * px * px if px else None,
                     "area_fraction_of_bse": area_px / (1024 * 768),
                     "observed_or_inferred": "observed_2d"})
    return {"pixel_size_um": px, "count": len(rows), "regions": rows,
            "denominator": {"bse_pixels": 1024 * 768,
                            "bse_area_um2": 1024 * 768 * px * px if px else None},
            "three_dimensional_extrapolation": False,
            "ct_contact": "NOT_AVAILABLE_UNTIL_3D_REGISTRATION_ACCEPTED"}


def assign_ct_section_names(store, project_id):
    """Map accepted SEM polygons to the selected CT section only.

    This creates a 2D CT section label map plus a names table. It deliberately
    does not propagate names through the 3D volume.
    """
    import numpy as np
    from PIL import Image, ImageDraw
    from .geometry import apply_2d
    sdir = _sdir(store, project_id)
    session = load(store, project_id)
    transforms = _json(sdir / "transforms.json", {}) or {}
    matrix = transforms.get("T_SEM_to_CT_slice")
    if not matrix:
        raise ValueError("尚无已接受的 SEM→CT 切面变换；先完成点对配准")
    geo = session.get("annotations_geojson") or {}
    features = geo.get("features", [])
    if not features:
        raise ValueError("尚无 SEM 标注多边形；先在 BSE 上完成标注")
    plane = session["ct"]["plane"]
    sl = plane_slice(store, project_id, plane.get("axis", "XY"),
                     plane.get("index"), plane.get("tilt_u_deg", 0), plane.get("tilt_v_deg", 0))
    shape = tuple(sl["shape_yx"])
    label = np.zeros(shape, np.uint16)
    img = Image.fromarray(label)
    draw = ImageDraw.Draw(img)
    names = []
    for i, f in enumerate(features, 1):
        ring = f.get("geometry", {}).get("coordinates", [[]])[0]
        if len(ring) < 3:
            continue
        pts = apply_2d(matrix, np.asarray(ring, float))
        poly = [(float(x), float(y)) for x, y in pts]
        draw.polygon(poly, fill=int(i))
        props = f.get("properties", {})
        names.append({"label_value": i, "name": props.get("phase_candidate", "UNRESOLVED"),
                      "phase_confirmed": props.get("phase_confirmed", ""),
                      "origin": props.get("origin", "unresolved"),
                      "process": props.get("process", "unresolved"),
                      "phase_confidence": props.get("phase_confidence", "candidate"),
                      "registration_confidence": props.get("registration_confidence", "2d_section"),
                      "area_px": int(np.sum(np.asarray(img) == i)),
                      "observed_or_inferred": "observed_2d",
                      "scope": "CT section only; no 3D volume extrapolation"})
    labels = np.asarray(img, dtype=np.uint16)
    overlay = np.dstack([np.asarray(sl["image"]) * 255] * 3).astype(np.uint8)
    colours = [(244, 114, 182), (250, 204, 21), (34, 211, 238), (74, 222, 128),
               (167, 139, 250), (248, 113, 113), (148, 163, 184)]
    for row in names:
        colour = colours[(row["label_value"] - 1) % len(colours)]
        overlay[labels == row["label_value"]] = colour
    np.savez_compressed(sdir / "ct_section_labels.npz",
                        labels=labels, names=np.array([r["name"] for r in names]),
                        transform=np.asarray(matrix), plane=np.asarray([plane.get("axis", "XY")]),
                        scope=np.asarray(["2D_CT_SECTION_ONLY"]))
    with (sdir / "ct_region_names.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(names[0]) if names else ["label_value", "name"])
        w.writeheader(); w.writerows(names)
    Image.fromarray(overlay).save(sdir / "ct_section_overlay.png")
    session["ct"]["named_section"] = {"file": "ct_section_labels.npz",
                                      "names_file": "ct_region_names.csv",
                                      "overlay": "ct_section_overlay.png",
                                      "count": len(names),
                                      "scope": "2D_CT_SECTION_ONLY",
                                      "transform_status": transforms.get("status")}
    sdir.joinpath("session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False))
    return {"count": len(names), "names": names, "labels_file": str(sdir / "ct_section_labels.npz"),
            "overlay": str(sdir / "ct_section_overlay.png"),
            "scope": "2D_CT_SECTION_ONLY", "three_dimensional_extrapolation": False}


def accept_auto_candidate(store, project_id):
    """Accept the stored CV candidate for 2D section work; never for 3D."""
    sdir = _sdir(store, project_id)
    auto = _json(sdir / "auto_registration.json", {}) or {}
    matrix = auto.get("matrix_sem_to_ct_slice")
    if not matrix:
        raise ValueError("没有自动配准候选；先运行自动配准")
    session = load(store, project_id)
    transform = {
        "schema": "ctpro-sem-transforms/1.0",
        "T_SEM_to_CT_slice": matrix,
        "T_CT_slice_to_SEM": np.linalg.inv(np.asarray(matrix)).tolist(),
        "T_SEM_to_CT_world": None,
        "T_EDS_to_BSE": {"status": "UNVERIFIED", "matrix": None},
        "status": "CV_CANDIDATE_ACCEPTED_2D_IDENTITY_UNCONFIRMED",
        "scope": "2D_SECTION_ONLY; automatic MI candidate; no holdout verification and no 3D registration",
        "source": "auto_registration.json",
        "identity_confirmed": bool(session.get("identity_confirmed")),
        "plane": session["ct"]["plane"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (sdir / "transforms.json").write_text(json.dumps(transform, indent=2), encoding="utf-8")
    qc = {"schema": "ctpro-sem-registration-qc/1.0",
          "status": "CV_CANDIDATE_ACCEPTED_2D_IDENTITY_UNCONFIRMED",
          "holdout": None, "fit_points": 0, "holdout_points": 0,
          "scope": "automatic MI candidate; no independent holdout; section only",
          "identity_confirmed": bool(session.get("identity_confirmed")),
          "note": "Do not use as a 3D or publication-grade registration"}
    (sdir / "registration_qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    session["registration"] = {"status": qc["status"], "scope": "2D_SECTION_ONLY",
                               "transform_file": "transforms.json"}
    session["status"] = "SEM_CV_CANDIDATE_ACCEPTED"
    (sdir / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"transform": transform, "qc": qc, "session": load(store, project_id)}
