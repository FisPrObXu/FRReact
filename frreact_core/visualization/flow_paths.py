"""Physical steady-vector streamlines constrained by original voxel support.

Every integration segment is checked by an exact voxel traversal. Corner-only
moves cannot borrow connectivity through solid. Only the specified outlet face
counts as a successful outlet event.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.ndimage import map_coordinates


def segment_support(start,end,mask,spacing_xyz,origin_xyz):
    shape=np.asarray(mask.shape[::-1]);spacing=np.asarray(spacing_xyz,float);origin=np.asarray(origin_xyz,float)
    a=(np.asarray(start)-origin)/spacing+.5;b=(np.asarray(end)-origin)/spacing+.5;delta=b-a
    cell=np.floor(a).astype(int);target=np.floor(b).astype(int)
    if np.any(cell<0) or np.any(cell>=shape):return False,'START_OUTSIDE',0,None
    if not mask[tuple(cell[::-1])]:return False,'HIT_SOLID',0,None
    step=np.sign(delta).astype(int);dt=np.divide(1,np.abs(delta),out=np.full(3,np.inf),where=delta!=0)
    boundary=cell+(step>0)
    t=np.divide(boundary-a,delta,out=np.full(3,np.inf),where=delta!=0)
    while True:
        event=float(t.min())
        if event>1+1e-12:return True,None,1,None
        axes=np.flatnonzero(np.isclose(t,event,rtol=0,atol=1e-12))
        # Supercover every simultaneous-crossing face combination. Requiring
        # these pore supports rejects diagonal-only connections.
        for count in range(1,len(axes)+1):
            for subset in combinations(axes.tolist(),count):
                nextcell=cell.copy();nextcell[list(subset)]+=step[list(subset)]
                outside=np.flatnonzero((nextcell<0)|(nextcell>=shape))
                if len(outside):
                    face=[('xyz'[int(j)],'max' if nextcell[j]>=shape[j] else 'min') for j in outside]
                    return False,'OUT_OF_DOMAIN',max(0,event),face
                if not mask[tuple(nextcell[::-1])]:return False,'HIT_SOLID',max(0,event),None
        cell[axes]+=step[axes];t[axes]+=dt[axes]


def integrate_streamlines(velocity,active,spacing_xyz,origin_xyz,*,axis='z',direction=1,max_seeds=72,max_steps=6000,step_fraction=.30,seed_zyx=None):
    v=np.asarray(velocity,float);mask=np.asarray(active,bool);spacing=np.asarray(spacing_xyz,float);origin=np.asarray(origin_xyz,float)
    if v.shape!=mask.shape+(3,) or not np.isfinite(v).all():raise ValueError('velocity/active mismatch or nonfinite vectors')
    if axis not in 'xyz' or direction not in (-1,1):raise ValueError('invalid flow face')
    flow='xyz'.index(axis);array_axis=2-flow;inlet=0 if direction>0 else mask.shape[array_axis]-1
    inlet_mask=np.take(mask,inlet,axis=array_axis)
    inlet_velocity=np.take(v[...,flow],inlet,axis=array_axis)
    candidates=np.insert(np.argwhere(inlet_mask & (inlet_velocity*direction>0)),array_axis,inlet,axis=1)
    if len(candidates)>max_seeds:
        candidates=candidates[np.linspace(0,len(candidates)-1,max_seeds,dtype=int)]
    if seed_zyx is not None:
        candidates=np.asarray(seed_zyx)
        if (candidates.ndim!=2 or candidates.shape[1]!=3 or candidates.dtype.kind not in 'iu'
                or np.any(candidates<0) or np.any(candidates>=mask.shape)
                or np.any(candidates[:,array_axis]!=inlet) or not np.all(mask[tuple(candidates.T)])):
            raise ValueError('Comparison seeds must be active inlet cell indices in ZYX order')
    def sample(point):
        coords=((point-origin)/spacing)[::-1]
        return np.array([map_coordinates(v[...,i],coords[:,None],order=1,mode='nearest',prefilter=False)[0] for i in range(3)])
    max_length=float(np.linalg.norm(np.asarray(mask.shape[::-1])*spacing)*4)
    points=[];speeds=[];ages=[];offsets=[0];records=[]
    for seed_id,seed in enumerate(candidates):
        point=origin+seed[::-1]*spacing;path=[point.copy()];speed=[float(np.linalg.norm(sample(point)))];age=[0.];length=0.;status='MAX_STEPS';exit_face=None
        for _ in range(max_steps):
            vel=sample(point);magnitude=float(np.linalg.norm(vel))
            if magnitude<=1e-15:status='STAGNATION';break
            dt=float(spacing.min()*step_fraction/magnitude)
            midpoint=point+.5*dt*vel
            valid,why,fraction,face=segment_support(point,midpoint,mask,spacing,origin)
            if not valid:
                nxt=point+(midpoint-point)*fraction;time=.5*dt*fraction
            else:
                mv=sample(midpoint);nxt=point+dt*mv
                valid,why,fraction,face=segment_support(point,nxt,mask,spacing,origin)
                time=dt*fraction;nxt=point+(nxt-point)*fraction
            distance=float(np.linalg.norm(nxt-point));length+=distance
            if distance>0:
                path.append(nxt.copy());speed.append(float(np.linalg.norm(sample(nxt))));age.append(age[-1]+time)
            point=nxt
            if not valid:
                exit_face=face
                success=why=='OUT_OF_DOMAIN' and face==[(axis,'max' if direction>0 else 'min')]
                status='TARGET_OUTLET' if success else ('OUT_OF_DOMAIN_OTHER_FACE' if why=='OUT_OF_DOMAIN' else why)
                break
            if length>max_length:status='MAX_LENGTH';break
        points.extend(path);speeds.extend(speed);ages.extend(age);offsets.append(len(points))
        records.append({'seed_id':seed_id,'seed_zyx':seed.tolist(),'point_count':len(path),'status':status,'exit_face':exit_face,
                        'length_m':length,'path_time_s':age[-1],'all_segments_voxel_traversed':True})
    return {'points_xyz_m':np.asarray(points).reshape(-1,3),'speed_m_s':np.asarray(speeds),'path_time_s':np.asarray(ages),'offsets':np.asarray(offsets,dtype=np.int64),
      'records':records,'axis':axis,'direction':direction,'step_fraction':step_fraction,'max_length_m':max_length,
      'definition':'RK2 steady-vector integration; segment supercover checks exact original voxel support; only declared outlet is success'}
