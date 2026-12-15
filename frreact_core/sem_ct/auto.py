"""Automatic 2D SEM->CT section registration (CPU multi-resolution MI).

This is a candidate generator, not a 3D registration or a scientific acceptance.
GPU is not required; SimpleITK's CPU implementation is used.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
from PIL import Image
from .session import load, _sdir
from .ct import ct_slice


def _gray(path):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("L"), dtype=np.float32) / 255.0


def auto_register(store, project_id):
    import SimpleITK as sitk
    session = load(store, project_id)
    project = store.project_dir(project_id)
    bse_path = project / session["sem"]["tiff"]["project_path"]
    bse = _gray(bse_path)
    plane = session["ct"]["plane"]
    sl = ct_slice(project, plane.get("axis", "XY"), plane.get("index"),
                  plane.get("tilt_u_deg", 0), plane.get("tilt_v_deg", 0))
    ct = np.asarray(sl["image"], dtype=np.float32)
    # Normalise only for MI; no image is written or resampled on disk.
    def norm(a):
        lo, hi = np.percentile(a, [2, 98])
        return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    fixed = sitk.GetImageFromArray(norm(ct))
    moving = sitk.GetImageFromArray(norm(bse))
    fixed.SetSpacing((1.0, 1.0)); moving.SetSpacing((1.0, 1.0))
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.25, seed=20261113)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4,
                                               numberOfIterations=120,
                                               gradientMagnitudeTolerance=1e-6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel([8, 4, 2])
    R.SetSmoothingSigmasPerLevel([4, 2, 1])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    initial = sitk.Similarity2DTransform()
    R.SetInitialTransform(initial, inPlace=False)
    t0 = time.time()
    tx = R.Execute(fixed, moving)
    score = float(R.GetMetricValue())
    # Registration fixed=CT -> moving=SEM.  Invert for SEM -> CT pixels.
    inv = tx.GetInverse()
    p = list(inv.GetParameters())  # angle, scale, tx, ty for Similarity2D in 2D
    angle, scale, tx_, ty_ = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    c, s = np.cos(angle), np.sin(angle)
    matrix = [[scale * c, -scale * s, tx_],
              [scale * s, scale * c, ty_],
              [0.0, 0.0, 1.0]]
    out = {"schema": "ctpro-sem-auto-registration/1.0",
           "method": "SimpleITK Mattes MI, multi-resolution, CPU",
           "status": "CV_CANDIDATE_UNVERIFIED",
           "metric_value": score,
           "matrix_sem_to_ct_slice": matrix,
           "plane": plane,
           "identity_confirmed": bool(session.get("identity_confirmed")),
           "scope": "2D candidate only; no 3D registration or volume extrapolation",
           "elapsed_s": round(time.time() - t0, 2),
           "note": "Candidate must be reviewed against holdout features; not accepted automatically"}
    sdir = _sdir(store, project_id)
    (sdir / "auto_registration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    session["registration"] = {"status": "CV_CANDIDATE_UNVERIFIED", "scope": "2D_SECTION_ONLY",
                               "transform_file": "auto_registration.json",
                               "note": "automatic MI candidate; not accepted; identity/plane unverified"}
    session["status"] = "SEM_CV_CANDIDATE"
    (sdir / "session.json").write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
