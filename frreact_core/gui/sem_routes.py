"""SEM–CT registration API for the existing workbench."""
from __future__ import annotations
import base64, io, json, shutil, tempfile, time, zipfile
from pathlib import Path
from project_results import ProjectResultStore
from sem_ct import session as sem_session
from sem_ct.ct import load_ct
from sem_ct.figures import generate_figures
from sem_ct.auto import auto_register
from sem_ct.io import read_sem_tiff, sha256_file, crop_report_data
import numpy as np

_ctx = {}


def configure(ctx):
    _ctx.update(ctx)


def _store():
    return ProjectResultStore(_ctx["PROJECTS_ROOT"])


def _project(project_id):
    return _ctx["project_dir"](str(project_id))


def session_get(project_id):
    store = _store()
    try:
        data = sem_session.load(store, project_id)
        return {"exists": True, "session": data}
    except FileNotFoundError:
        return {"exists": False, "project_id": project_id}


def session_create(payload):
    pid = str(payload.get("project_id", "")).strip()
    _project(pid)
    store = _store()
    audit = payload.get("audit")
    if audit:
        audit = str(_ctx["read_path"](audit))
    sem = payload.get("sem_tiff")
    if sem:
        sem = str(_ctx["read_path"](sem))
    docx = payload.get("docx")
    if docx:
        docx = str(_ctx["read_path"](docx))
    raw = payload.get("eds_raw")
    if raw:
        raw = str(_ctx["read_path"](raw))
    rpl = payload.get("rpl")
    if rpl:
        rpl = str(_ctx["read_path"](rpl))
    return sem_session.create_or_load(store, pid, sem_tiff=sem, docx=docx, audit=audit,
                                      eds_raw=raw, rpl=rpl,
                                      reset=bool(payload.get("reset")))


def _png_b64(arr):
    from PIL import Image
    import numpy as np
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    img = Image.fromarray(a)
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def images(project_id):
    """List selectable BSE sources: project SEM inputs and inbox native TIFFs."""
    store = _store(); project = store.project_dir(project_id)
    candidates = []
    roots = [project / "input" / "SEM", _ctx["ROOT"] / "inbox" / "SEM"]
    seen = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
                continue
            if path.name.startswith(".") or path.name in seen:
                continue
            seen.add(path.name)
            entry = {"name": path.name, "path": str(path), "source": "project_input" if root == project / "input" / "SEM" else "inbox",
                     "bytes": path.stat().st_size}
            try:
                if path.suffix.lower() in (".tif", ".tiff"):
                    m = read_sem_tiff(path)
                    entry.update({"width": m["shape_yx"][1], "height": m["shape_yx"][0],
                                  "pixel_size_um": m.get("pixel_size_um")})
                else:
                    from PIL import Image
                    im = Image.open(path)
                    entry.update({"width": im.width, "height": im.height, "pixel_size_um": None})
            except Exception as exc:
                entry["error"] = str(exc)
            candidates.append(entry)
    # Report DOCX files: expose the electron-overview image as a selectable
    # observation surface (display image, not a calibrated native TIFF).
    for docx in sorted((_ctx["ROOT"] / "inbox" / "SEM").rglob("*.docx")):
        if "reports" not in docx.parts or docx.name in seen:
            continue
        seen.add(docx.name)
        candidates.append({"name": docx.name, "path": str(docx), "source": "report_docx",
                           "kind": "docx", "bytes": docx.stat().st_size,
                           "note": "electron overview extracted on selection; no native spacing"})
    return {"project_id": project_id, "images": candidates,
            "note": "pixel size is only taken from ZEISS TIFF metadata; report PNG/JPEG/DOCX has no physical calibration"}


def ct_volumes(project_id=None):
    store = _store(); rows = []
    for project in sorted(store.root.iterdir()):
        if not project.is_dir():
            continue
        try:
            geometry = _ctx["project_dir"](project.name)
            from sem_ct.ct import find_ct_geometry
            path = find_ct_geometry(geometry)
            rows.append({"project_id": project.name, "geometry": str(path)})
        except Exception:
            continue
    return {"volumes": rows}


def set_bse(payload):
    pid = str(payload.get("project_id", "")); raw = str(payload.get("path", "")).strip()
    path = Path(_ctx["read_path"](raw))
    project = _store().project_dir(pid)
    dest_dir = project / "input" / "SEM"; dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / path.name
    if not dest.is_file() or sha256_file(dest) != sha256_file(path):
        shutil.copyfile(path, dest)
    if dest.suffix.lower() == ".docx":
        import zipfile
        from PIL import Image
        with zipfile.ZipFile(dest) as zf:
            names = [n for n in zf.namelist() if n.endswith(("image4.png", "image5.png"))]
            if not names:
                names = [n for n in zf.namelist() if "media/" in n and n.lower().endswith((".png", ".jpg", ".jpeg")) and zf.getinfo(n).file_size]
            if not names:
                raise ValueError("DOCX contains no nonempty report image")
            member = next((n for n in names if n.endswith("image4.png")), names[0])
            raw = zf.read(member)
        electron = dest.with_name(dest.stem + "_electron.png")
        electron.write_bytes(raw)
        crop = dest.with_name(dest.stem + "_electron_crop.png")
        try:
            crop_report_data(electron, crop)
            dest = crop
        except Exception:
            dest = electron
        im = Image.open(dest)
        meta = {"shape_yx": [im.height, im.width], "dtype": im.mode,
                "pixel_size_um": payload.get("pixel_size_um") or None,
                "field_of_view_mm": None,
                "scope": f"report DOCX electron overview ({member}); display image, no physical calibration",
                "stage_fields_are_not_a_ct_transform": True}
    elif dest.suffix.lower() in (".tif", ".tiff"):
        meta = read_sem_tiff(dest)
    else:
        from PIL import Image
        im = Image.open(dest); meta = {"shape_yx": [im.height, im.width], "dtype": im.mode,
                                       "pixel_size_um": payload.get("pixel_size_um") or None,
                                       "field_of_view_mm": None, "scope": "report/PNG image; no physical calibration",
                                       "stage_fields_are_not_a_ct_transform": True}
    store = _store(); session = sem_session.load(store, pid)
    sdir = store.run_dir(pid, session["run_id"]) / session["session_dir"]
    meta.update({"path": str(dest), "sha256": sha256_file(dest), "bytes": dest.stat().st_size})
    session["sem"]["tiff"] = {"source": str(path), "project_path": str(dest.relative_to(project)),
                              "sha256": meta["sha256"], "bytes": meta["bytes"]}
    session["sem"]["bse_pixel_size_um"] = meta.get("pixel_size_um")
    session["sem"]["field_of_view_mm"] = meta.get("field_of_view_mm")
    session["sample_identity"].update({"status": "AWAITING_USER_CONFIRMATION", "confirmed_by": None, "confirmed_utc": None})
    session["identity_confirmed"] = False
    session["registration"] = {"status": "UNLOCATED", "scope": "2D_SECTION_ONLY", "transform_file": "transforms.json",
                               "note": "BSE source changed; previous landmarks and annotations were reset"}
    session["status"] = "SEM_INTERNAL_PREVIEW"
    sem_session.write_landmarks(store, pid, [])
    sdir.joinpath("sem_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    sdir.joinpath("interpretation.geojson").write_text(json.dumps({
        "type": "FeatureCollection", "features": [],
        "properties": {"note": "cleared because BSE source changed"}}, indent=2, ensure_ascii=False))
    session["annotations"] = {"file": "interpretation.geojson", "count": 0}
    sdir.joinpath("transforms.json").write_text(json.dumps({
        "schema": "ctpro-sem-transforms/1.0", "T_SEM_to_CT_slice": None, "T_SEM_to_CT_world": None,
        "T_EDS_to_BSE": {"status": "UNVERIFIED", "matrix": None},
        "fixed_moving_convention": "matrix maps SEM pixel (u,v,1) -> CT section pixel (u,v,1)",
        "status": "UNLOCATED"}, indent=2))
    sdir.joinpath("registration_qc.json").write_text(json.dumps({
        "schema": "ctpro-sem-registration-qc/1.0", "status": "UNLOCATED",
        "note": "BSE source changed; registration must be redone"}, indent=2))
    for stale in ("auto_registration.json", "ct_section_labels.npz", "ct_region_names.csv", "ct_section_overlay.png"):
        try:
            (sdir / stale).unlink()
        except FileNotFoundError:
            pass
    shutil.rmtree(sdir / "figures", ignore_errors=True)
    sdir.joinpath("session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False))
    return sem_session.load(store, pid)


def bse_png(project_id):
    store = _store(); s = sem_session.load(store, project_id)
    rel = s["sem"]["tiff"]["project_path"]
    path = store.project_dir(project_id) / rel
    from PIL import Image
    img = Image.open(path)
    if img.mode not in ("L", "I;16"):
        img = img.convert("L")
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return buf.getvalue()


def eds_png(project_id, name):
    store = _store(); s = sem_session.load(store, project_id)
    sdir = _store().run_dir(project_id, s["run_id"]) / s["session_dir"]
    base = sdir / "inputs" / "eds_report"
    target = Path(str(name)).name
    path = (base / "cropped" / target)
    if not path.is_file():
        path = base / target
    path = path.resolve()
    if sdir.resolve() not in path.parents or not path.is_file():
        raise ValueError("EDS report image not found")
    return path.read_bytes()


def slice_data(project_id, axis="XY", index=None, tilt_u=0.0, tilt_v=0.0):
    store = _store()
    result = sem_session.plane_slice(store, project_id, axis,
                                     None if index in (None, "", "null") else int(index),
                                     float(tilt_u or 0), float(tilt_v or 0))
    frame = result["frame"]
    return {"image": _png_b64((result["image"] * 255).astype(np.uint8)),
            "shape_yx": result["shape_yx"], "axis": axis,
            "frame": {"p0_xyz_m": frame.p0_xyz_m, "basis_u_xyz": frame.basis_u_xyz,
                      "basis_v_xyz": frame.basis_v_xyz,
                      "pixel_size_uv_m": frame.pixel_size_uv_m,
                      "normal_xyz": frame.normal_xyz, "provenance": frame.provenance},
            "pixel_size_um": [s * 1e6 for s in frame.pixel_size_uv_m],
            "plane_status": result["plane_status"],
            "global_direction": result["global_direction"],
            "ct_array": result["ct_array"], "ct_path": result["ct_path"]}


def plane_set(payload):
    pid = str(payload.get("project_id", "")); axis = str(payload.get("axis", "XY"))
    res = sem_session.set_plane(_store(), pid, axis,
                                payload.get("index"), payload.get("tilt_u_deg", 0),
                                payload.get("tilt_v_deg", 0))
    return slice_data(pid, axis, payload.get("index"), payload.get("tilt_u_deg", 0),
                      payload.get("tilt_v_deg", 0))


def landmark_add(payload):
    pid = str(payload.get("project_id", ""))
    sem_session.add_landmark(_store(), pid, payload)
    return sem_session.load(_store(), pid)


def landmark_delete(payload):
    pid = str(payload.get("project_id", ""))
    sem_session.delete_landmark(_store(), pid, str(payload.get("id", "")))
    return sem_session.load(_store(), pid)


def register(payload):
    pid = str(payload.get("project_id", ""))
    store = _store()
    ct = load_ct(store.project_dir(pid))
    spacing = ct["spacing_xyz_m"]
    result = sem_session.register(store, pid, ct_pixel_size_m=float(np.mean(spacing)))
    result["session"] = sem_session.load(store, pid)
    return result


def confirm(payload):
    pid = str(payload.get("project_id", ""))
    return sem_session.confirm_identity(_store(), pid, bool(payload.get("confirmed")),
                                        payload.get("note", ""))


def annotations(payload):
    pid = str(payload.get("project_id", ""))
    return sem_session.save_annotations(_store(), pid, payload.get("geojson") or {"type": "FeatureCollection", "features": []})


def assign_ct(payload):
    return sem_session.assign_ct_section_names(_store(), str(payload.get("project_id", "")))


def auto(payload):
    return auto_register(_store(), str(payload.get("project_id", "")))


def accept_auto(payload):
    return sem_session.accept_auto_candidate(_store(), str(payload.get("project_id", "")))


def metrics(project_id):
    return sem_session.metrics(_store(), project_id)


def figures(payload):
    pid = str(payload.get("project_id", ""))
    return generate_figures(_store(), pid)


def session_file(project_id, name):
    store = _store(); s = sem_session.load(store, project_id)
    sdir = (_store().run_dir(project_id, s["run_id"]) / s["session_dir"]).resolve()
    path = (sdir / str(name)).resolve()
    if sdir not in path.parents or not path.is_file():
        raise ValueError("session file not found")
    return path.read_bytes()


def export_zip(project_id):
    store = _store(); s = sem_session.load(store, project_id)
    sdir = _store().run_dir(project_id, s["run_id"]) / s["session_dir"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sdir.rglob("*"):
            if p.is_file() and "cache" not in p.parts:
                zf.write(p, p.relative_to(sdir).as_posix())
        zf.writestr("EXPORT_README.txt",
                    "CTPro SEM session export. 2D registrations are section-only; "
                    "no 3D mineral volume or fluid flux is claimed.\n")
    return buf.getvalue()
