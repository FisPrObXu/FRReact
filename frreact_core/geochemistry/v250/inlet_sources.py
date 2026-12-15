"""Conservative inlet labels in kg-equivalent, shared by transport and pressure exchange."""
from hashlib import sha256
import numpy as np

from project_results.store import sha256_file
from project_results.workflow import local_file
from . import directed_faces

LABELS = ('B', 'MIX1', 'A', 'MIX2')


def restore(folder, record, rank, cells):
    if record is None or 'inlet_sources' not in record['shards'][rank]:
        return {'kg': np.zeros((cells, len(LABELS)))}
    ref = record['shards'][rank]['inlet_sources']
    path = local_file(folder, ref['archive'])
    if sha256_file(path) != ref['sha256']:
        raise ValueError('Changed inlet label checkpoint')
    with np.load(path, allow_pickle=False) as data:
        mass = data['kg']
        if (tuple(data['labels']) != LABELS or mass.shape != (cells, len(LABELS))
                or not np.isfinite(mass).all() or np.any(mass < -1e-25)):
            raise ValueError('Invalid inlet label checkpoint')
    return {'kg': mass}


def signed_digest(faces):
    digest = sha256()
    for axis in faces:
        digest.update(np.asarray(axis, dtype='<f8').tobytes())
    return digest.hexdigest()


def impose_pressure(faces, report, delta_p):
    factor = delta_p / report['equivalent_pressure_drop_Pa']
    faces = directed_faces.scale_fields(faces, factor)
    return faces, dict(report, mode='coarse-fixed-pressure', equivalent_pressure_drop_Pa=delta_p,
                       target_discharge_m3_s=report['target_discharge_m3_s'] * factor,
                       signed_face_sha256=signed_digest(faces[0]))


def audit_stage(native, record, shape, previous):
    parts = []
    for rank, entry in enumerate(record['shards']):
        lo, hi = entry['span']
        if lo != sum(len(p) for p in parts) or 'inlet_sources' not in entry:
            raise ValueError('Incomplete inlet label partition')
        parts.append(restore(native, record, rank, hi-lo)['kg'])
    stock = np.concatenate(parts)
    if len(stock) != int(np.prod(shape)):
        raise ValueError('Incomplete inlet label domain')
    ledger = record['connected']['inlet_sources']
    inc = np.array(ledger['advective_in_kg'])
    out = sum(np.array(ledger[key]) for key in ('advective_out_kg','pressure_out_kg','closure_out_kg'))
    np.testing.assert_allclose(stock.sum(axis=0) + out, previous + inc, rtol=2e-9, atol=1e-19)
    fields = {f'inlet_{label}_kg': stock[:,i].reshape(shape) for i,label in enumerate(LABELS)}
    ref = record['boundary_transport'].get('faces')
    if ref:
        path = local_file(native, ref['archive'])
        if sha256_file(path) != ref['sha256']:
            raise ValueError('Changed transport face archive')
        with np.load(path, allow_pickle=False) as data:
            signed = [data[key] for key in ('qz','qy','qx')]
            fingerprint = signed_digest(signed)
            if fingerprint != ref['signed_face_sha256']:
                raise ValueError('Transport face identity differs')
            solved = record['boundary_transport'].get('hydraulic_feedback')
            if solved and solved['signed_face_sha256'] != fingerprint:
                raise ValueError('Transport did not use the re-solved face field')
            for key, value, axis in zip(('qz','qy','qx'), signed, range(3), strict=True):
                expected = list(shape)
                expected[axis] -= 1
                if value.shape != tuple(expected) or not np.isfinite(value).all():
                    raise ValueError('Invalid transport face grid')
    return fields, stock.sum(axis=0)


def inherited_faces(folder, record, shape):
    tr = record['boundary_transport']
    ref = tr.get('faces')
    if ref is None:
        return None
    path = local_file(folder, ref['archive'])
    if sha256_file(path) != ref['sha256']:
        raise ValueError('Inherited transport faces changed')
    with np.load(path, allow_pickle=False) as data:
        signed = [data[key] for key in ('qz','qy','qx')]
        for axis, field in enumerate(signed):
            dims = list(shape)
            dims[axis] -= 1
            if field.shape != tuple(dims) or not np.isfinite(field).all():
                raise ValueError('Invalid inherited face geometry')
        if signed_digest(signed) != ref['signed_face_sha256']:
            raise ValueError('Inherited face digest differs from the transport receipt')
        if all('positive_'+key in data for key in ('qz','qy','qx')):
            pos = [data['positive_'+key] for key in ('qz','qy','qx')]
            neg = [data['negative_'+key] for key in ('qz','qy','qx')]
        elif tr.get('hydraulic_feedback'):
            pos,neg = [np.maximum(q,0.) for q in signed],[np.maximum(-q,0.) for q in signed]
        else:
            # Earlier projected native grids can retain counterflow on one coarse face.
            return None
    return signed,pos,neg
