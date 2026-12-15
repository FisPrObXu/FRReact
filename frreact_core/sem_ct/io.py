"""SEM TIFF, EDS report and raw EDS cube ingestion with explicit provenance."""
from __future__ import annotations
import hashlib, io, json, re, zipfile
from pathlib import Path
import numpy as np
from PIL import Image


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _num(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            n = _num(item)
            if n is not None:
                return n
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_sem_tiff(path):
    """Read native BSE TIFF and the ZEISS CZ_SEM private metadata block."""
    import tifffile
    path = Path(path)
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        arr = page.asarray()
        meta = {}
        for tag in page.tags.values():
            if isinstance(tag.value, dict):
                meta.update(tag.value)
    pixel_um = _num(meta.get("ap_pixel_size")) or _num(meta.get("ap_image_pixel_size"))
    width_mm = _num(meta.get("ap_width"))
    height_mm = _num(meta.get("ap_height"))
    shape_yx = [int(arr.shape[0]), int(arr.shape[1])]
    support_mm = [shape_yx[1] * pixel_um / 1000 if pixel_um else None,
                  shape_yx[0] * pixel_um / 1000 if pixel_um else None]
    fov_mm = [width_mm, height_mm] if width_mm and height_mm else support_mm
    return {
        "path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size,
        "shape_yx": shape_yx, "dtype": str(arr.dtype),
        "pixel_size_um": pixel_um,
        "field_of_view_mm": fov_mm,
        "support_mm_from_pixels": support_mm,
        "pixel_size_evidence": "ZEISS ap_pixel_size (calibrated); generic TIFF XResolution is not physical spacing",
        "manufacturer_metadata": {k: meta[k] for k in (
            "dp_detector_type", "dp_detector_channel", "ap_pixel_size", "ap_width",
            "ap_height", "ap_actualkv", "ap_wd", "ap_mag", "ap_date", "ap_time",
            "ap_stage_at_t", "ap_scanrotation", "ap_tilt_angle", "dp_scan_rot",
            "dp_stage_tilted", "ap_stage_at_x", "ap_stage_at_y", "ap_stage_at_z",
            "ap_stage_at_r") if k in meta},
        "stage_fields_are_not_a_ct_transform": True,
        "scope": "native BSE overview; sampling pitch is not measured spatial resolution",
    }


def read_docx_images(path, audit=None):
    """Extract non-empty report images from both word/media and media members."""
    path = Path(path)
    titles = {}
    if audit:
        for item in audit.get("sem_report_images", []):
            titles[item["zip_member"]] = item.get("visible_title")
            titles[Path(item["zip_member"]).name] = item.get("visible_title")
    images = []
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist()
                 if re.search(r"(^|/)(word/)?media/[^/]+\.(png|jpe?g|tif?f)$", n, re.I)]
        for n in sorted(names):
            raw = zf.read(n)
            if not raw:
                images.append({"member": n, "empty": True, "bytes": 0})
                continue
            try:
                img = Image.open(io.BytesIO(raw))
                images.append({"member": n, "empty": False, "bytes": len(raw),
                               "width": img.width, "height": img.height,
                               "mode": img.mode, "sha256": hashlib.sha256(raw).hexdigest(),
                               "title": titles.get(n) or titles.get(Path(n).name) or None,
                               "data": raw})
            except Exception as exc:
                images.append({"member": n, "empty": False, "bytes": len(raw),
                               "error": str(exc)})
    for item in images:
        item.pop("data", None) if item.get("error") else None
    return images


def open_report_rgb(path):
    """Load a report image with transparent margins flattened onto white."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    else:
        im = im.convert("RGB")
    return im


def crop_report_data(path, out_path, trim_bottom=0.0):
    """Crop the full-width data rectangle, excluding title/legend/scale bar."""
    img = open_report_rgb(path)
    a = np.asarray(img).astype(np.int16)
    mask = a.max(axis=2) < 245
    rf = mask.mean(axis=1)
    hit = rf > 0.8
    y0 = y1 = None; cur = None
    for i, v in enumerate(hit):
        if v and cur is None:
            cur = i
        if (not v or i == len(hit) - 1) and cur is not None:
            end_i = i if not v else i + 1
            if y1 is None or end_i - cur > y1 - y0:
                y0, y1 = cur, end_i
            cur = None
    if y0 is None or y1 - y0 < 10:
        from scipy import ndimage
        labels, n = ndimage.label(mask)
        sizes = ndimage.sum(mask, labels, range(1, n + 1))
        idx = int(np.argmax(sizes)) + 1
        ys, xs = np.where(labels == idx)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    else:
        cf = mask[y0:y1].mean(axis=0)
        cols = np.where(cf > 0.05)[0]
        x0, x1 = (int(cols.min()), int(cols.max()) + 1) if len(cols) > 10 else (0, img.width)
    if trim_bottom:
        y1 = max(y0 + 10, int(y1 - (y1 - y0) * float(trim_bottom)))
    pad = 2
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
    crop = img.crop((x0, y0, x1, y1))
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out)
    return {"bbox_xyxy": [x0, y0, x1, y1], "width": crop.width, "height": crop.height,
            "cropped": str(out), "note": "full-width data rectangle; title/legend/scale removed"}


def extract_docx_images(path, out_dir, audit=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    report = []
    titles = {}
    if audit:
        for item in audit.get("sem_report_images", []):
            titles[item["zip_member"]] = item.get("visible_title")
            titles[Path(item["zip_member"]).name] = item.get("visible_title")
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist()
                 if re.search(r"(^|/)(word/)?media/[^/]+\.(png|jpe?g|tif?f)$", n, re.I)]
        for n in sorted(names):
            raw = zf.read(n)
            if not raw:
                report.append({"member": n, "empty": True, "bytes": 0}); continue
            try:
                img = Image.open(io.BytesIO(raw))
            except Exception as exc:
                report.append({"member": n, "bytes": len(raw), "error": str(exc)}); continue
            name = Path(n).name
            dest = out / name
            dest.write_bytes(raw)
            crop = out / "cropped" / name
            try:
                crop_info = crop_report_data(dest, crop)
            except Exception as exc:
                crop_info = {"error": str(exc)}
            report.append({"member": n, "saved_as": name, "cropped_as": ("cropped/" + name) if crop_info.get("cropped") else None,
                           "crop": crop_info, "bytes": len(raw),
                           "width": img.width, "height": img.height, "mode": img.mode,
                           "sha256": hashlib.sha256(raw).hexdigest(),
                           "visible_title": titles.get(n) or titles.get(name),
                           "data_type": "report_display_image_not_raw_counts",
                           "quantitative_use": "display/localisation only; no RGB-to-composition inversion"})
    return report


def read_eds_raw(raw_path, rpl_path=None):
    """Read the complete native channel spectrum on its explicit RPL layout."""
    from sem_ct.rpl import RPL_KEY, counts, layout

    raw_path = Path(raw_path)
    header_path = Path(rpl_path) if rpl_path is not None else raw_path.with_suffix('.rpl')
    if not header_path.is_file() or header_path.stat().st_size > 65536:
        raise ValueError('EDS RAW 需要可读的配套 RPL 才能核对通道布局')
    header = header_path.read_bytes()
    raw_stat = raw_path.stat()
    description = header.decode('latin-1')
    spec = layout(description,raw_stat.st_size)
    depth,height,width = spec['shape_cyx']
    _,spectrum = counts(raw_path,spec,[0,depth],[0,width],[0,height])
    fingerprint = sha256_file(raw_path)
    current = raw_path.stat()
    if ((current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns,current.st_ctime_ns) !=
            (raw_stat.st_dev,raw_stat.st_ino,raw_stat.st_size,raw_stat.st_mtime_ns,raw_stat.st_ctime_ns)
            or header_path.read_bytes() != header):
        raise ValueError('读取时 EDS RAW 或 RPL 已变化')
    return {
        'path': str(raw_path), 'sha256': fingerprint, 'bytes': raw_stat.st_size,
        'rpl_header': dict(RPL_KEY.findall(description)), 'rpl_path': str(header_path),
        'rpl_sha256': hashlib.sha256(header).hexdigest(), 'data_layout': spec,
        'shape_yxd': [height,width,depth], 'dtype': str(np.dtype(spec['dtype'])),
        'total_counts': int(spectrum.sum()), 'spectrum_counts': spectrum.tolist(),
        'energy_axis': {'status': 'UNKNOWN', 'unit': None,
                        'note': 'No energy calibration is declared in the RPL layout.'},
        'quantitative_elements': False,
        'scope': 'Raw spectral counts on the acquisition channel axis.',
    }
