"""Assemble one bounded-memory native OpenLB face capture from owned MPI blocks."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np

SCHEMA = 'ctpro-openlb-owned-faces/1'
SIGNATURE = 0x43544632
DIRECTIONS = 'xyz'
MATCH = re.compile(r'native_faces_block_(0|[1-9][0-9]*)\.bin')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def solver_directory(case, layout):
    """Resolve an untrusted archive layout without accepting external paths."""
    if layout=='direct':
        return case
    if layout=='solver_subdirectory':
        return case/'solver'
    raise ValueError('Unrecognized OpenLB solver archive layout')


def _window(first, size, origin, full):
    lo = first-origin
    hi = lo+size
    if np.any(size<=0) or np.any(lo<0) or np.any(hi>full):
        raise ValueError('Native block lies outside its recorded capture')
    return tuple(slice(int(a),int(b)) for a,b in zip(lo[::-1],hi[::-1],strict=True))


def assemble(folder, capture):
    """Aggregate local halos; validate independently stored native mass changes."""
    material, faces, audit, shas, _ = _assemble(folder, capture, keep_mass_delta=False)
    return material, faces, audit, shas


def read_stream_delta(folder, capture, expected_shards):
    """Return the recorded post-stream minus pre-stream mass in lattice units."""
    _, _, _, shas, mass_delta = _assemble(folder, capture, keep_mass_delta=True)
    if shas != expected_shards:
        raise ValueError("Native mass changes do not match the recorded MPI shards")
    return mass_delta[2]


def assemble_window_step(folder, capture):
    """Assemble faces and (before collision, after collision, stream change) masses."""
    if capture.get('shard_version')!=2:
        raise ValueError('A consecutive window requires collision-stage mass records')
    return _assemble(folder, capture, keep_mass_delta=True)


def _assemble(folder, capture, *, keep_mass_delta):
    shape = np.array(capture['shape_xyz'],dtype=np.int64)
    origin = np.array(capture['extent_xyz'],dtype=np.int64)
    if shape.shape!=(3,) or origin.shape!=(3,) or min(shape)<4:
        raise ValueError('Invalid owned-face capture coordinates')
    version=capture.get('shard_version',1)
    if version not in (1,2):
        raise ValueError('Unknown OpenLB native shard version')
    dims=tuple(map(int,shape[::-1]))
    before=np.empty(dims) if version==2 and keep_mass_delta else None
    collided=np.empty(dims) if before is not None else None
    fields=[np.zeros(dims) for _ in DIRECTIONS]
    material=np.full(dims,255,dtype=np.uint8)
    residual=np.empty(dims)
    files=sorted(folder.glob('native_faces_block_*.bin'))
    if len(files)!=capture['blocks'] or not files:
        raise ValueError('OpenLB capture is missing MPI output blocks')
    shas={}
    for path in files:
        name=MATCH.fullmatch(path.name)
        head=np.fromfile(path,dtype='<i4',count=16).astype(np.int64)
        if (len(head)!=16 or name is None or tuple(head[:4])!=(SIGNATURE,version,capture['step'],int(name[1]))):
            raise ValueError(f'Invalid owned native block identity in {path.name}')
        first,size,support,support_size=(head[i:i+3] for i in (4,7,10,13))
        owned=_window(first,size,origin,shape)
        window=_window(support,support_size,origin,shape)
        overlap_lo=np.maximum(first-1,origin)
        overlap_hi=np.minimum(first+size+1,origin+shape)
        if not np.array_equal(support,overlap_lo) or not np.array_equal(support_size,overlap_hi-overlap_lo):
            raise ValueError('Native face block has the wrong one-voxel contribution halo')
        active=int(np.prod(size))
        contribution_count=int(np.prod(support_size))
        expected=64+24*contribution_count+(9 if version==1 else 25)*active
        if path.stat().st_size!=expected or np.any(material[owned]!=255):
            raise ValueError('Native face block size is inconsistent or its owner overlaps')
        with path.open('rb') as stream:
            stream.seek(64)
            contribution_shape=tuple(map(int,support_size[::-1]))
            for field in fields:
                values=np.fromfile(stream,dtype='<f8',count=contribution_count).reshape(contribution_shape)
                if not np.isfinite(values).all():
                    raise ValueError('OpenLB face shard contains nonfinite flux')
                field[window]+=values
            owned_shape=tuple(map(int,size[::-1]))
            labels=np.fromfile(stream,dtype=np.uint8,count=active).reshape(owned_shape)
            if version==2:
                prev=np.fromfile(stream,dtype='<f8',count=active).reshape(owned_shape)
                post=np.fromfile(stream,dtype='<f8',count=active).reshape(owned_shape)
                if not np.isfinite(prev).all() or not np.isfinite(post).all():
                    raise ValueError('Native collision masses contain nonfinite values')
                if before is not None:
                    before[owned]=prev
                    collided[owned]=post
            changes=np.fromfile(stream,dtype='<f8',count=active).reshape(owned_shape)
            if np.any(labels==255) or not np.isfinite(changes).all():
                raise ValueError('Native material or mass delta is invalid')
            material[owned]=labels
            residual[owned]=changes
        shas[path.name]=digest(path)
    if np.any(material==255):
        raise ValueError('Owned native blocks do not tile the full capture including exterior faces')

    mass_delta = (before, collided, residual.copy()) if keep_mass_delta else None
    trimmed={}
    for index,key in enumerate(DIRECTIONS):
        axis=2-index
        lo=tuple(slice(None,-1) if dim==axis else slice(None) for dim in range(3))
        hi=tuple(slice(1,None) if dim==axis else slice(None) for dim in range(3))
        edge=tuple(-1 if dim==axis else slice(None) for dim in range(3))
        field=fields[index]
        if np.any(field[edge]):
            raise ValueError('Native contribution extends past the captured halo')
        trimmed[key]=field[lo]
        residual[lo]+=field[lo]
        residual[hi]-=field[lo]
    max_error=float(np.max(np.abs(residual[1:-1,1:-1,1:-1])))
    if max_error>2e-12:
        raise ValueError(f'Native streaming and assembled face divergence disagree by {max_error:.3g} lu')
    x_faces=trimmed['x']
    measured=np.array([x_faces[1:-1,1:-1,0].sum(),x_faces[1:-1,1:-1,-1].sum()])
    direct=np.array(capture['sample_cut_rates_lu'])
    if direct.shape!=(2,) or not np.isfinite(direct).all() or np.any(direct<=0):
        raise ValueError('Native sample planes lack positive throughflow')
    plane_disagreement=float(np.max(abs(direct-measured))/np.max(abs(direct)))
    if plane_disagreement>1e-7:
        raise ValueError(f'Assembled sample cuts differ from direct D3Q19 links by {plane_disagreement:.3g}')
    audit=dict(max_abs_stream_mass_residual_lu=max_error,
               whole_sample_projected_lu=measured.tolist(),relative_plane_disagreement=plane_disagreement)
    return material,trimmed,audit,shas,mass_delta


def qualify_trial(summary, capture, *, expected_step=None):
    criteria=summary['convergence_criteria']
    identities=('case_id','mesh_id','mesh_sha256','labels_sha256','conditions_sha256','solver_source_sha256')
    trial=capture['trial']
    tests=((trial['q_m3_s'],criteria['q_floor_m3_s'],np.inf),
           (trial['relative_Q_change'],0.,criteria['relative_change_max']),
           (trial['relative_K_change'],0.,criteria['relative_change_max']),
           (trial['max_Mach'],0.,criteria['mach_max']),
           (trial['relative_density_change'],0.,criteria['relative_density_max']),
           (trial['mass_imbalance'],0.,criteria['mass_imbalance_limit']))
    if (capture['schema']!=SCHEMA or capture['passed'] is not True or summary['status']!='CONVERGED'
            or not summary['solver_completed'] or summary['exit_code']!=0
            or capture['step']!=(summary['iterations'] if expected_step is None else expected_step)
            or any(capture['source'][key]!=summary[key] for key in identities)
            or not all(value is not None and np.isfinite(value) and lo<=value<=hi for value,lo,hi in tests)):
        raise ValueError('OpenLB capture does not qualify as a verified step after its saved terminal state')
    origin=np.asarray(capture['sample_world_origin_m_xyz'],float)
    if (origin.shape!=(3,) or not np.isfinite(origin).all()
            or not np.array_equal(origin,summary['sample_world_origin_m_xyz'])):
        raise ValueError('OpenLB world origin differs from its source VTI geometry')
    if (summary['axis']!='x' or summary['internal_to_original_index']!=[0,1,2]
            or summary['transverse_boundary']!='sealed_no_slip' or any(summary['periodicity'])
            or capture['extent_xyz']!=[-1,-1,-1]
            or capture['shape_xyz']!=[n+2 for n in summary['sample_shape_zyx_internal']]):
        raise ValueError('Native capture does not match the terminal sample coordinate system')


def export(case):
    """Publish a qualified native capture once, or resume an interrupted publication."""
    from project_results.store import _path_lock

    with _path_lock(case/'owned_face_projection'):
        return _export(case)


def _export(case):
    layouts=('direct','solver_subdirectory')
    matching=[layout for layout in layouts if (solver_directory(case,layout)/'native_faces_manifest.json').is_file()]
    if len(matching)!=1:
        raise ValueError('Select exactly one OpenLB native attempt or its enclosing capture directory')
    layout=matching[0]
    folder=solver_directory(case,layout)
    path=folder/'native_faces_manifest.json'
    capture=json.loads(path.read_bytes())
    summary_path=folder/'summary.json'
    summary=json.loads(summary_path.read_bytes())
    qualify_trial(summary,capture)
    out=case/'spatial_faces.npz'
    evidence=case/'spatial_link_evidence.json'
    if evidence.exists():
        saved=json.loads(evidence.read_bytes())
        present={shard.name for shard in folder.glob('native_faces_block_*.bin')}
        hashes=saved.get('input_shards_sha256',{})
        if (saved.get('native_capture_schema')!=SCHEMA or saved.get('solver_layout')!=layout
                or saved.get('native_manifest_sha256')!=digest(path)
                or saved.get('source_summary_sha256')!=digest(summary_path)
                or not out.is_file() or saved.get('output_faces_sha256')!=digest(out)
                or len(present)!=capture['blocks'] or present!=set(hashes)
                or any(digest(folder/name)!=expected for name,expected in hashes.items())):
            raise ValueError('Existing OpenLB projection evidence does not match the native capture')
        return saved
    material,faces,audit,shas=assemble(folder,capture)
    scale=summary['rho_kg_m3']*summary['dx_m']**3/summary['dt_s']
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('OpenLB conversion to physical mass rate must be positive')
    # NPZ is uncompressed to avoid a second CPU-intensive pass over native arrays.
    data={f'mass_q{key}_kg_s':array*scale for key,array in faces.items()}
    data.update(material_zyx=material,lattice_origin_xyz=np.asarray(capture['extent_xyz']),
                spacing_m=np.asarray(summary['dx_m']),native_step=np.asarray(capture['step']))
    if out.exists():
        # The final evidence file is the publication marker. An interrupted
        # publisher can adopt an orphan projection only after exact readback.
        with np.load(out,allow_pickle=False) as orphan:
            if set(orphan.files)!=set(data) or any(
                    not np.array_equal(orphan[name],value) for name,value in data.items()):
                raise ValueError('Existing OpenLB projection differs from the reconstructed native fields')
    else:
        temporary_output=out.with_suffix('.npz.tmp')
        with temporary_output.open('wb') as stream:
            np.savez(stream,**data)
        temporary_output.replace(out)
    provenance=dict(audit,solver_status=summary['status'],step=capture['step'],native_capture_schema=SCHEMA,
        solver_layout=layout,sample_world_origin_m_xyz=capture['sample_world_origin_m_xyz'],
        native_manifest_sha256=digest(path),source_summary_sha256=digest(summary_path),mass_rate_scale_kg_s=scale,
        shape_xyz=capture['shape_xyz'],extent_xyz=capture['extent_xyz'],input_shards_sha256=shas,
        output_faces_sha256=digest(out))
    temporary=evidence.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    temporary.replace(evidence)
    return provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path)
    args=parser.parse_args()
    print(json.dumps(export(args.case),indent=2))


if __name__=='__main__':
    main()
