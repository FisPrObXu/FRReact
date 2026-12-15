"""Read wet-only native links and independently tracked wall populations."""
from pathlib import Path

import numpy as np

from .openlb_owned_faces import _window, digest


SIGNATURE = 0x43545246
NATIVE_SIGNATURE = 0x43544632
COUNT = 7


def read_reflection_step(folder, capture, raw_shards):
    """Return wet face fields and wall storage terms in the native lattice basis."""
    if (capture.get('wall_reflection_ledger') is not True or capture['unsupported_wet_links'] != 0
            or capture['wall_reflection_links'] <= 0
            or not 0 <= capture['maximum_wall_return_error_lu'] <= 2e-12):
        raise ValueError('Native wet links or their full-way wall returns are unqualified')

    folder = Path(folder)
    shape = np.asarray(capture['shape_xyz'], dtype=int)
    origin = np.asarray(capture['extent_xyz'], dtype=int)
    expected = {name.replace('native_faces_', 'native_reflection_', 1): name for name in raw_shards}
    paths = sorted(folder.glob('native_reflection_block_*.bin'))
    if set(expected) != {path.name for path in paths} or len(paths) != capture['blocks']:
        raise ValueError('Native reflection shards do not share the face archive ownership')

    fields = np.zeros((COUNT, *shape[::-1]))
    shas = {}
    for path in paths:
        reference = np.fromfile(folder / expected[path.name], dtype='<i4', count=16)
        with path.open('rb') as stream:
            meta = np.fromfile(stream, dtype='<i4', count=10)
            frame = np.fromfile(stream, dtype='<f8')
        if (reference.size != 16 or meta.size != 10 or reference[0] != NATIVE_SIGNATURE
                or not np.array_equal(meta[:4], (SIGNATURE, 1, capture['step'], reference[3]))
                or not np.array_equal(meta[4:], reference[10:16])):
            raise ValueError('Native reflection shard provenance or support differs from its owner')
        first, size = meta[4:7], meta[7:10]
        where = _window(first, size, origin, shape)
        if frame.size != COUNT * int(np.prod(size)) or not np.isfinite(frame).all():
            raise ValueError('Native reflection shard size or values are invalid')
        fields[(slice(None), *where)] += frame.reshape((COUNT, *size[::-1]))
        shas[path.name] = digest(path)

    slice_interior = (slice(1,-1),) * 3
    faces = []
    for axis, field in enumerate(fields[:3][::-1]):
        section = list(slice_interior)
        section[axis] = slice(None, -1)
        faces.append(field[tuple(section)])
    return faces, fields[3:][(slice(None), *slice_interior)], shas


def verify_reflection_step(wet_faces, wall_terms, bulk_stream_delta):
    """Check reflected link ownership and the impermeable wet-volume ledger."""
    before, returning, leaving, after = wall_terms
    if any(term.shape != bulk_stream_delta.shape for term in wall_terms):
        raise ValueError('Wall populations do not align with the specimen wet sites')
    residual = bulk_stream_delta + (after - before)
    lateral_max = 0.
    for axis, face in enumerate(wet_faces):
        residual += np.diff(face, axis=axis)
        if axis != 2:  # Only x faces communicate with hydraulic reservoirs.
            lateral_max = max(lateral_max, float(np.max(np.abs(np.take(face, [0, -1], axis=axis)))))
    errors = dict(
        per_cell_wall_return_linf_lu=float(np.max(np.abs(returning - before))),
        per_cell_wall_arrival_linf_lu=float(np.max(np.abs(after - leaving))),
        per_cell_closed_wet_stream_residual_linf_lu=float(np.max(np.abs(residual))),
        sideways_wet_flux_linf_lu=lateral_max,
    )
    if max(errors.values()) > 2e-12:
        raise ValueError(f'Native wall return, arrival or wet-volume closure failed: {errors}')
    return errors
