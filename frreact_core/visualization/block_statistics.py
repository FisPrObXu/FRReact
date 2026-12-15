"""Complete-support block statistics, including unequal edge cells."""
from __future__ import annotations
import numpy as np


def block_statistics(pore, valid=None, block_zyx=(16,16,16), spacing_xyz=(1,1,1), origin_center_xyz=(0,0,0)):
    pore=np.asarray(pore,dtype=bool)
    if pore.ndim!=3 or not pore.size:raise ValueError('pore must be a nonempty ZYX volume')
    valid=np.ones_like(pore) if valid is None else np.asarray(valid,dtype=bool)
    if valid.shape!=pore.shape:raise ValueError('valid mask shape mismatch')
    b=np.asarray(block_zyx)
    spacing=np.asarray(spacing_xyz,dtype=float);origin=np.asarray(origin_center_xyz,dtype=float)
    if b.shape!=(3,) or np.any(b<=0) or np.any(b!=b.astype(int)):raise ValueError('positive integer block size required')
    if spacing.shape!=(3,) or np.any(spacing<=0) or not np.isfinite(spacing).all() or origin.shape!=(3,) or not np.isfinite(origin).all():raise ValueError('invalid physical coordinates')
    starts=[np.arange(0,n,int(k)) for n,k in zip(pore.shape,b)]
    stops=[np.minimum(a+int(k),n) for a,k,n in zip(starts,b,pore.shape)]
    def reduce(a):
        a=np.asarray(a,dtype=np.int64)
        for axis,index in enumerate(starts):a=np.add.reduceat(a,index,axis=axis)
        return a
    nv=reduce(valid);npore=reduce(pore&valid);n=reduce(np.ones_like(pore,dtype=np.uint8))
    phi=np.divide(npore,nv,out=np.full(nv.shape,np.nan),where=nv>0)
    edges=[origin[i]+(np.r_[starts[2-i],pore.shape[2-i]]-.5)*spacing[i] for i in range(3)]
    centers=[(x[:-1]+x[1:])/2 for x in edges]
    rows=[]
    for iz,iy,ix in np.ndindex(nv.shape):
        idx=(iz,iy,ix);xyz=(ix,iy,iz)
        rows.append({'z_index':iz,'y_index':iy,'x_index':ix,
          'z0':int(starts[0][iz]),'z1':int(stops[0][iz]),'y0':int(starts[1][iy]),'y1':int(stops[1][iy]),'x0':int(starts[2][ix]),'x1':int(stops[2][ix]),
          'voxel_count':int(n[idx]),'valid_voxels':int(nv[idx]),'pore_voxels':int(npore[idx]),'porosity':float(phi[idx]) if nv[idx] else None,
          'valid_volume_m3':float(nv[idx]*np.prod(spacing)),'pore_volume_m3':float(npore[idx]*np.prod(spacing)),
          **{a+'_m':float(centers[k][j]) for k,(a,j) in enumerate(zip('xyz',xyz))},
          **{a+'_min_m':float(edges[k][j]) for k,(a,j) in enumerate(zip('xyz',xyz))},
          **{a+'_max_m':float(edges[k][j+1]) for k,(a,j) in enumerate(zip('xyz',xyz))}})
    checks={'unique_full_coverage':int(n.sum())==pore.size,'valid_conservation':int(nv.sum())==int(valid.sum()),'pore_conservation':int(npore.sum())==int((pore&valid).sum())}
    if not all(checks.values()):raise AssertionError(checks)
    return {'phi':phi,'pore_voxels':npore,'valid_voxels':nv,'voxel_count':n,'edges_xyz_m':edges,'centers_xyz_m':centers,'rows':rows,
            'weighted_porosity':float(npore.sum()/nv.sum()) if nv.sum() else None,'checks':checks,'block_zyx':b.astype(int).tolist()}
