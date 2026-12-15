"""Hash-bound scientific gates for CT-mask structure and finite-window K.

All topology uses the original ZYX mask and 6-neighbour faces. Display
subsampling is never used for counting, partitioning, or graph construction.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import label as sklabel

SIX = ndi.generate_binary_structure(3, 1)
SCHEMA = 'ctpro-four-figure-validation/1.0'


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.shape, a.dtype.str)).encode()+a.tobytes()).hexdigest()


def face_sets(labels):
    out = {}
    for axis, name in enumerate('zyx'):
        lo = set(np.unique(np.take(labels, 0, axis=axis)).tolist())-{0}
        hi = set(np.unique(np.take(labels, -1, axis=axis)).tolist())-{0}
        out[name] = {'min': sorted(lo), 'max': sorted(hi), 'spanning_ids': sorted(lo & hi)}
    return out


def voxel_audit(mask):
    mask = np.asarray(mask, bool)
    labels, n = ndi.label(mask, SIX)
    independent = sklabel(mask, connectivity=1, background=0)
    count = np.bincount(labels.ravel())[1:]
    count2 = np.bincount(independent.ravel())[1:]
    pairs = np.unique(np.stack([labels[mask], independent[mask]], axis=1), axis=0)
    faces = face_sets(labels)
    propagation = {}
    for axis, name in enumerate('zyx'):
        seed = np.zeros_like(mask)
        sl = [slice(None)]*3; sl[axis] = 0
        seed[tuple(sl)] = mask[tuple(sl)]
        reach = ndi.binary_propagation(seed, structure=SIX, mask=mask)
        ids = faces[name]['min']
        expected = np.isin(labels, ids) if ids else np.zeros_like(mask)
        propagation[name] = {
            'matches_label_reachability': bool(np.array_equal(reach, expected)),
            'reachable_voxels': int(reach.sum()),
            'spans': bool(np.take(reach, -1, axis=axis).any())}
    checks = {
        'voxel_sum': int(count.sum()) == int(np.count_nonzero(mask)),
        'independent_component_partition': len(pairs)==n==int(independent.max()),
        'independent_component_volumes': bool(np.array_equal(np.sort(count), np.sort(count2))),
        'independent_face_flood_fill': all(v['matches_label_reachability'] for v in propagation.values()),
        'independent_spanning': all(propagation[a]['spans']==bool(faces[a]['spanning_ids']) for a in 'xyz')}
    return labels, {'checks': checks, 'passed': all(checks.values()),
                    'mask_hash': digest(mask), 'mask_voxels': int(mask.sum()),
                    'components': int(n), 'largest_voxels': int(count.max(initial=0)),
                    'faces': faces, 'propagation': propagation,
                    'counting_resolution': 'original full-resolution ZYX', 'connectivity': 6}


def shared_faces(regions):
    """Every undirected edge is backed by at least one physical voxel face."""
    pairs=[]
    for axis in range(3):
        a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
        x,y=regions[tuple(a)],regions[tuple(b)]
        hit=(x>0)&(y>0)&(x!=y)
        if hit.any(): pairs.append(np.sort(np.stack([x[hit],y[hit]],axis=1),axis=1))
    if not pairs:return np.empty((0,2),np.int64),np.empty(0,np.int64)
    edges, counts=np.unique(np.concatenate(pairs),axis=0,return_counts=True)
    return edges.astype(np.int64),counts


def multi_component_regions(regions, components):
    valid=regions>0
    pairs=np.unique(np.stack([regions[valid],components[valid]],axis=1),axis=0)
    if not len(pairs):return 0, pairs
    _, counts=np.unique(pairs[:,0],return_counts=True)
    return int(np.count_nonzero(counts>1)),pairs


def rebuild_partition(mask, old_peaks, dt, components):
    from skimage.segmentation import watershed
    # Re-label peak plateaux with face connectivity, then seed every omitted
    # original component at its maximal EDT. No voxel or physical edge is added.
    markers,n=ndi.label((old_peaks>0)&mask,SIX)
    present=set(np.unique(components[markers>0]).tolist())
    added=0
    for cid, sl in enumerate(ndi.find_objects(components),start=1):
        if cid in present or sl is None:continue
        local=components[sl]==cid
        score=np.where(local,dt[sl],-1)
        loc=np.unravel_index(np.argmax(score),score.shape)
        loc=tuple(loc[a]+sl[a].start for a in range(3))
        n+=1;markers[loc]=n;added+=1
    regions=watershed(-dt,markers=markers,mask=mask,connectivity=SIX,watershed_line=False).astype(np.int32)
    return regions,markers,added


def graph_audit(mask, components, regions, spacing_xyz):
    n=int(regions.max())
    edges,contacts=shared_faces(regions)
    vol=np.bincount(regions.ravel(),minlength=n+1)[1:]
    # Independent equal-value connected-region labelling, not binary labelling.
    region_cc=sklabel(regions,background=0,connectivity=1)
    multi,pairs=multi_component_regions(regions,components)
    region_component=np.zeros(n+1,np.int32)
    for r,c in pairs:region_component[int(r)]=int(c)
    conn=edges-1
    if len(conn):
        row=np.r_[conn[:,0],conn[:,1]];col=np.r_[conn[:,1],conn[:,0]]
        mat=coo_matrix((np.ones(len(row)),(row,col)),shape=(n,n)).tocsr()
    else: mat=coo_matrix((n,n)).tocsr()
    nc,gc=connected_components(mat,directed=False)
    degree=np.bincount(conn.ravel(),minlength=n)
    mapping=np.unique(np.stack([gc,region_component[1:]],axis=1),axis=0)
    faces=face_sets(regions)
    graph_spans={}
    for axis,fs in faces.items():
        lo=set(gc[np.array(fs['min'],int)-1]) if fs['min'] else set()
        hi=set(gc[np.array(fs['max'],int)-1]) if fs['max'] else set()
        graph_spans[axis]=bool(lo&hi)
    voxel_faces=face_sets(components)
    # np.unique counts are an independent volume tally from bincount.
    ids,counts=np.unique(regions[mask],return_counts=True)
    checks={
        'unchanged_mask': bool(np.array_equal(regions>0,mask)),
        'every_region_face_connected': int(region_cc.max())==n,
        'one_original_component_per_region': multi==0 and len(pairs)==n,
        'all_edges_backed_by_shared_faces': bool((contacts>0).all()),
        'zero_cross_component_edges': bool(np.all(region_component[edges[:,0]]==region_component[edges[:,1]])),
        'graph_components_bijective_to_voxels': int(nc)==int(components.max())==len(mapping),
        'all_three_face_spans_match': all(graph_spans[a]==bool(voxel_faces[a]['spanning_ids']) for a in 'xyz'),
        'volume_conservation': int(vol.sum())==int(mask.sum()) and bool(np.array_equal(vol,counts)),
        'nonempty_consecutive_region_ids': bool(np.array_equal(ids,np.arange(1,n+1))),
        'degree_handshake': int(degree.sum())==2*len(edges)}
    centroids=np.array(ndi.center_of_mass(mask,regions,np.arange(1,n+1)))[:,::-1]
    arrays={'regions':regions,'throat_conns':conn,'contact_face_count':contacts,
            'pore_voxels':vol,'pore_volume_m3':vol*np.prod(spacing_xyz),
            'coords_vox_xyz':centroids,'degree':degree,'original_component':region_component[1:],
            'graph_component':gc}
    report={'checks':checks,'passed':all(checks.values()),'pores':n,'edges':len(edges),
            'graph_components':int(nc),'graph_spanning':graph_spans,'mask_hash':digest(mask),
            'partition_hash':digest(regions),'definition':'6-face-adjacent watershed region graph; no virtual boundary nodes',
            'volume_definition':'exact partition voxel count times sx*sy*sz',
            'coordination_definition':'distinct neighbouring regions sharing one or more voxel faces',
            'metrics':{
              'pore_volume':{'passed':checks['volume_conservation'] and checks['every_region_face_connected'], 'unit':'m^3'},
              'coordination':{'passed':all(checks.values()),'unit':'count'},
              'throat_diameter':{'passed':False,'reason':'shared face contacts are not validated throat cross-sections'},
              'throat_length':{'passed':False,'reason':'no validated pore-to-throat path/end-point definition'},
              'tortuosity':{'passed':False,'reason':'no validated geodesic or hydraulic path metric'}}}
    return arrays,report


def conditional_k(summary, history, plan, field_arrays=None):
    """Recompute dimensional Darcy K and the solver's numerical gates."""
    s=summary;dx=float(s['dx_m'])
    length=(s['k_app_segment_x_max_cell']-s['k_app_segment_x_min_cell'])*dx
    area=plan['shape_zyx'][1]*plan['shape_zyx'][2]*dx*dx
    q=(s['Qin_m3_s']+s['Qout_m3_s'])/2
    k=s['mu_Pa_s']*q*length/(area*s['delta_p_segment_Pa'])
    last=history[-1];tail=history[-4:]
    dq=[abs(b['Qmean_m3_s']-a['Qmean_m3_s'])/max(abs(b['Qmean_m3_s']),1e-15) for a,b in zip(tail,tail[1:])]
    dk=[abs(b['k_app_segment_m2']-a['k_app_segment_m2'])/max(abs(b['k_app_segment_m2']),1e-30) for a,b in zip(tail,tail[1:])]
    mass=abs(s['mass_flux_in_kg_s']-s['mass_flux_out_kg_s'])/max(abs(s['mass_flux_in_kg_s']),abs(s['mass_flux_out_kg_s']))
    close=lambda a,b:bool(np.isclose(a,b,rtol=1e-10,atol=1e-30))
    checks={
      'positive_finite_SI_values':all(np.isfinite(x) and x>0 for x in [dx,length,area,q,k,s['delta_p_segment_Pa'],s['mu_Pa_s']]),
      'quarter_threequarter_planes':s['k_app_segment_x_min_cell']==16 and s['k_app_segment_x_max_cell']==48,
      'length_recomputed':close(length,s['L_segment_m']),
      'gross_area_recomputed':close(area,s['A_effective_m2']),
      'Qmean_recomputed':close(q,s['Qmean_m3_s']),
      'Darcy_formula_recomputed':close(k,s['k_app_segment_m2']),
      'history_matches_summary':close(last['k_app_segment_m2'],s['k_app_segment_m2']) and close(last['delta_p_segment_Pa'],s['delta_p_segment_Pa']),
      'three_stable_intervals':len(dq)==3 and max(dq)<=1e-4 and max(dk)<=1e-4,
      'mass_balance':mass<1e-3 and close(mass,s['mass_imbalance']),
      'Mach':s['max_Mach']<=.05,'density_change':s['relative_density_change']<=.01,
      'nonzero_flow':abs(q)>1e-15,
      'completed':s.get('exit_code')==0 and bool(s.get('solver_completed')),
      'reservoir_excluded':s.get('reservoir_layers_each_end')==5 and s.get('transverse_boundary')=='sealed_no_slip'}
    reconstruction={}
    if field_arrays is not None:
        v=field_arrays['velocity_m_s'];p=field_arrays['pressure_Pa'];active=field_arrays['active_mask'].astype(bool)
        planes=[]
        for z in (16,48):
            hit=active[z];planes.append({'index_original_z':z,'fluid_cells':int(hit.sum()),
              'Q_m3_s':float(np.sum(v[z,:,:,2][hit])*dx*dx),
              'mean_pressure_Pa':float(np.mean(p[z][hit]))})
        qr=(planes[0]['Q_m3_s']+planes[1]['Q_m3_s'])/2
        dp=planes[0]['mean_pressure_Pa']-planes[1]['mean_pressure_Pa']
        kr=s['mu_Pa_s']*qr*length/(area*dp)
        reconstruction={'planes':planes,'Q_relative_error':abs(qr/q-1),'dp_relative_error':abs(dp/s['delta_p_segment_Pa']-1),'K_m2':kr,'K_relative_error':abs(kr/k-1),'tolerance':.01,
                        'note':'frozen iT24000 single-precision field versus final summary sample; 1% reconstruction tolerance'}
        checks['independent_field_planes']=all(reconstruction[x]<.01 for x in ['Q_relative_error','dp_relative_error','K_relative_error'])
    return {'checks':checks,'passed':all(checks.values()),'conditional_K_m2':k,'length_m':length,'gross_area_m2':area,'Qmean_m3_s':q,'delta_p_segment_Pa':s['delta_p_segment_Pa'],
            'mass_imbalance_recomputed':mass,'max_relative_dQ':max(dq,default=None),'max_relative_dK':max(dk,default=None),
            'field_reconstruction':reconstruction,'units':'mu[Pa s] Q[m^3/s] L[m] / (A[m^2] dp[Pa]) = m^2',
            'measurement':'original z=16 and z=48, fluid-site plane averages; area is full 64x64 gross cross-section',
            'boundary_conditions':'sealed transverse no-slip; five reservoir layers at each end; delta_p_applied=1 Pa',
            'representativeness':{'independent_windows':1,'sizes_vox':[64],'SVE_passed':False,'REV_passed':False,
                'reason':'no independent locations, sizes, or sampling uncertainty; pressure/reservoir sensitivity is not sample replication'}}
