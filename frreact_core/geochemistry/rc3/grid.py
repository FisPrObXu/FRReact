"""Conservative fine-volume to chemistry graph operators. Arrays are ZYX."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy import ndimage

AXES = ('x','y','z')
ROLES = {'resolved_void','connected_porous','high_flow_porous','low_flow_porous','diffusion_only','inactive_solid'}


@dataclass
class ChemistryGrid:
    fine_to_chem: np.ndarray
    members: np.ndarray
    member_offsets: np.ndarray
    water_m3: np.ndarray
    bulk_m3: np.ndarray
    internal_from: np.ndarray
    internal_to: np.ndarray
    internal_q_m3_s: np.ndarray
    diffusion_endpoints: np.ndarray
    diffusion_m3_s: np.ndarray
    boundary_cell: np.ndarray
    boundary_face: np.ndarray
    boundary_fine_zyx: np.ndarray
    boundary_outward_q_m3_s: np.ndarray

    def aggregate(self, fine):
        """Sum extensive quantities; leading three dimensions must match ZYX."""
        v=np.asarray(fine)
        if v.shape[:3]!=self.fine_to_chem.shape: raise ValueError('grid shape mismatch')
        wet=self.fine_to_chem>=0
        result=np.zeros((len(self.water_m3),)+v.shape[3:],dtype=float)
        np.add.at(result,self.fine_to_chem[wet],v[wet])
        return result

    def concentration(self, fine_c, fine_water):
        a=np.asarray(fine_c); water=np.asarray(fine_water)
        if a.shape[:3]!=water.shape: raise ValueError('concentration/water shape mismatch')
        ext=a*water.reshape(water.shape+(1,)*(a.ndim-3))
        vol=self.water_m3.reshape((-1,)+(1,)*(a.ndim-3))
        return self.aggregate(ext)/vol

    def backmap(self, cell_values, fill=np.nan):
        v=np.asarray(cell_values)
        if v.shape[0]!=len(self.water_m3): raise ValueError('chemistry cell count mismatch')
        wet=self.fine_to_chem>=0
        result=np.full(self.fine_to_chem.shape+v.shape[1:],fill,dtype=float)
        result[wet]=v[self.fine_to_chem[wet]]
        return result


def partition_wet(domain, recipe, material, wet, target_zyx, protected=None, *, refine_blocks=None):
    """Assign each wet voxel by block, material/recipe labels and local six-connectivity."""
    shape=wet.shape
    dst=target_zyx
    if protected is None:
        protected=np.zeros(shape,bool)
    mapping=np.full(shape,-1,np.int32)
    structure=ndimage.generate_binary_structure(3,1)
    count=int(protected.sum())
    mapping[protected]=np.arange(count)
    ordinary=wet & ~protected
    # ceil(k*n/b) is the first fine index satisfying floor(i*b/n) == k.
    edges=[[(k*n+b-1)//b for k in range(b+1)] for n,b in zip(shape,dst,strict=True)]
    intervals=[[slice(lo,hi) for lo,hi in zip(edge[:-1],edge[1:],strict=True)] for edge in edges]
    boxes=product(*intervals)
    if refine_blocks is not None:
        boxes=_refined_boxes(boxes,refine_blocks)
    for box in boxes:
        mask=ordinary[box]
        if not mask.any():
            continue
        owner=mapping[box]
        views=[layer[box] for layer in (domain,recipe,material)]
        keys=np.column_stack([view[mask] for view in views])
        if np.all(keys==keys[0]):
            if mask.all():
                owner.fill(count)
                count+=1
                continue
            regions=(mask,)
        else:
            regions=(mask & (views[0]==u) & (views[1]==v) & (views[2]==w)
                     for u,v,w in np.unique(keys,axis=0))
        for region in regions:
            labels,n=ndimage.label(region,structure=structure)
            owner[region]=count+labels[region]-1
            count+=n
    return mapping,count


def _refined_boxes(boxes, flags):
    for refine,box in zip(flags.flat,boxes,strict=True):
        if refine:
            split=[(slice(s.start,(s.start+s.stop)//2),slice((s.start+s.stop)//2,s.stop)) for s in box]
            if any(piece.start==piece.stop for pair in split for piece in pair):
                raise ValueError('refined blocks must span at least two voxels in each direction')
            yield from product(*split)
        else:
            yield box


def build_grid(domain, recipe, material, phi, saturation, flow_active, diffusion_active,
               spacing_xyz, faces_xyz, target_zyx, diffusivity_m2_s=0., *, protect_boundary_voxels=False, resolved_voxel_mask=None, refine_blocks=None):
    domain=np.asarray(domain)
    shape=domain.shape
    if len(shape)!=3 or min(shape)<1: raise ValueError('expected nonempty ZYX domain')
    recipe,material,phi,sat,fa,da=map(np.asarray,(recipe,material,phi,saturation,flow_active,diffusion_active))
    if any(a.shape!=shape for a in (recipe,material,phi,sat,fa,da)): raise ValueError('layer shape mismatch')
    fa,da=np.asarray(fa,bool),np.asarray(da,bool)
    wet=fa|da
    if not wet.any() or np.any(wet & ((phi<=0)|(sat<=0))): raise ValueError('active cells require positive water volume')
    if not np.all(np.isfinite(phi)&np.isfinite(sat)&(phi>=0)&(phi<=1)&(sat>=0)&(sat<=1)):raise ValueError('phi and saturation must be finite fractions')
    spacing=np.asarray(spacing_xyz,float)
    dst=tuple(int(v) for v in target_zyx)
    if spacing.shape!=(3,) or not np.all(np.isfinite(spacing)&(spacing>0)) or len(dst)!=3 or any(n<1 or n>s for n,s in zip(dst,shape)):raise ValueError('invalid spacing or target shape')
    if type(protect_boundary_voxels) is not bool:
        raise ValueError('boundary voxel protection must be boolean')
    if len(faces_xyz)!=3:
        raise ValueError('expected three XYZ staggered face arrays')
    faces=tuple(np.asarray(q,float) for q in faces_xyz)
    protected=np.zeros(shape,bool)
    for i,q in enumerate(faces):
        ax=2-i
        wanted=list(shape);wanted[ax]+=1
        if q.shape!=tuple(wanted) or not np.isfinite(q).all():
            raise ValueError('invalid staggered face array')
        if protect_boundary_voxels:
            cells=np.moveaxis(protected,ax,0)
            rates=np.moveaxis(q,ax,0)
            cells[0]|=rates[0]!=0
            cells[-1]|=rates[-1]!=0
    if np.any(protected & ~fa):
        raise ValueError('nonzero boundary advection requires an active fine voxel')
    if resolved_voxel_mask is not None:
        resolved=np.asarray(resolved_voxel_mask)
        if resolved.shape!=shape or resolved.dtype!=np.bool_ or np.any(resolved & ~wet):
            raise ValueError('resolved chemistry voxels require a boolean mask on wet ZYX support')
        protected|=resolved
    if refine_blocks is not None:
        refine_blocks=np.asarray(refine_blocks)
        if refine_blocks.shape!=dst or refine_blocks.dtype!=np.bool_:
            raise ValueError('refinement mask must be boolean on the nominal coarse partition')
    mapping,count=partition_wet(domain,recipe,material,wet,dst,protected,refine_blocks=refine_blocks)
    coord=np.argwhere(wet); ids=mapping[wet]
    volume=float(np.prod(spacing)); water=np.bincount(ids,weights=(phi*sat)[wet]*volume,minlength=count)
    bulk=np.bincount(ids,minlength=count)*volume
    member_order=np.argsort(ids,kind='stable')
    offsets=np.r_[0,np.cumsum(np.bincount(ids,minlength=count))]
    adv={}; diff={}; boundary=[]
    D=np.broadcast_to(np.asarray(diffusivity_m2_s,float),shape)
    if np.any(~np.isfinite(D)|(D<0)):raise ValueError('invalid effective diffusion coefficient')
    for i,q in enumerate(faces):
        ax=2-i; axis=AXES[i]
        def sl(s):
            t=[slice(None)]*3;t[ax]=s;return tuple(t)
        l,r,m=sl(slice(None,-1)),sl(slice(1,None)),sl(slice(1,-1))
        a,b=mapping[l],mapping[r]; f=q[m]
        if np.any((f!=0)&~(fa[l]&fa[r])):raise ValueError('nonzero advection across inactive fine face')
        crossing=(a!=b)&(f!=0)
        for u,v,vel in zip(a[crossing],b[crossing],f[crossing],strict=True):
            edge=(int(u),int(v)) if vel>0 else (int(v),int(u))
            adv[edge]=adv.get(edge,0.)+abs(float(vel))
        dl,dr=D[l],D[r]; mask=da[l]&da[r]&(a!=b)&(dl>0)&(dr>0)
        conductance=(2*dl[mask]*dr[mask]/(dl[mask]+dr[mask]))*volume/spacing[i]**2
        for u,v,g in zip(a[mask],b[mask],conductance,strict=True):
            e=tuple(sorted((int(u),int(v))))
            diff[e]=diff.get(e,0.)+float(g)
        for end,sign,name in ((0,-1,'low'),(-1,1,'high')):
            sdf=sl(end); face_q=q[sdf]*sign; cell=mapping[sdf]
            if np.any((face_q!=0)&~fa[sdf]):raise ValueError('boundary flow crosses inactive cell')
            for ij in np.argwhere(face_q!=0):
                key=tuple(ij); xyz=np.insert(ij,ax,0 if end==0 else shape[ax]-1)
                boundary.append((int(cell[key]),axis+'_'+name,xyz.tolist(),float(face_q[key])))
    ak=np.asarray(list(adv),dtype=np.int32).reshape(-1,2)
    return ChemistryGrid(mapping,coord[member_order],offsets,water,bulk,ak[:,0],ak[:,1],
        np.asarray(list(adv.values())),np.asarray(list(diff),dtype=np.int32).reshape(-1,2),np.asarray(list(diff.values())),
        np.array([r[0] for r in boundary],np.int32),np.array([r[1] for r in boundary],dtype='U6'),
        np.array([r[2] for r in boundary],np.int32).reshape(-1,3),np.array([r[3] for r in boundary],float))


def wetted_contacts(donor, wet, spacing_xyz):
    """Yield (fine ZYX water voxel, contact m²), once per shared face."""
    delta=np.asarray(spacing_xyz,float)[::-1]
    if delta.shape!=(3,) or not np.all(np.isfinite(delta)&(delta>0)):raise ValueError('invalid spacing')
    area=np.prod(delta)/delta
    for k in range(3):
        for sign in (-1,1):
            other=list(donor);other[k]+=sign
            if 0<=other[k]<wet.shape[k] and wet[tuple(other)]:
                yield tuple(other),float(area[k])


def allocate_wall_inventory(grid, donor_mask, donor_mol, donor_surface_m2, spacing_xyz):
    """Distribute solid-only stocks by actual six-face wetted contact area."""
    m=np.asarray(donor_mask,bool); inv=np.asarray(donor_mol,float); surf=np.asarray(donor_surface_m2,float)
    if m.shape!=grid.fine_to_chem.shape or inv.shape!=surf.shape or inv.shape[:3]!=m.shape or inv.ndim!=4:
        raise ValueError('inconsistent donor arrays')
    if np.any(m & (grid.fine_to_chem>=0)) or np.any(~np.isfinite(inv)|(inv<0)) or np.any(~np.isfinite(surf)|(surf<0)):
        raise ValueError('invalid solid donor or stock')
    if np.any(inv[~m]!=0) or np.any(surf[~m]!=0):raise ValueError('stock outside declared solid donors')
    out=np.zeros((len(grid.water_m3),inv.shape[-1])); outf=np.zeros_like(out); stranded=np.zeros(inv.shape[-1]); stranded_area=np.zeros_like(stranded)
    wet=grid.fine_to_chem>=0
    edges=[]
    for j in np.argwhere(m & (np.any(inv!=0,axis=-1)|np.any(surf!=0,axis=-1))):
        targets={}; donor=tuple(j)
        for recipient,area in wetted_contacts(donor,wet,spacing_xyz):
            cell=int(grid.fine_to_chem[recipient])
            targets[cell]=targets.get(cell,0.)+area
        if not targets:
            stranded+=inv[donor]; stranded_area+=surf[donor]; continue
        total=sum(targets.values())
        for cell,contact in sorted(targets.items()):
            weight=contact/total;out[cell]+=weight*inv[donor];outf[cell]+=weight*surf[donor]
            edges.append((donor,cell,contact,weight))
    np.testing.assert_allclose(out.sum(axis=0)+stranded,inv.sum(axis=(0,1,2)),rtol=1e-12,atol=0)
    np.testing.assert_allclose(outf.sum(axis=0)+stranded_area,surf.sum(axis=(0,1,2)),rtol=1e-12,atol=0)
    return out,outf,dict(unassigned_mol=stranded.tolist(),unassigned_surface_m2=stranded_area.tolist(),transfers=edges)
