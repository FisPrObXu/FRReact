"""Deterministic VTI/ZYX and solver-internal/XYZ transforms for v1.9.

No overlap matching, support maximization or auto-selected transpose is used.
Native points are located from VTK bounds/extent and the solver sample origin.
"""
from pathlib import Path
import re,json,hashlib
import numpy as np

# VTK ImageData bounds are stored as float32 in the solver's native VTM.
# At 300^3 and ~9.7e-6 m spacing, block origins can differ from the exact
# global grid by ~5e-4 cell (a few nanometres).  That is float32 round-off,
# not a topology/decomposition mismatch; keep the integral-index requirement
# strict while allowing this measured tolerance.
GRID_TOL = 2e-3


def hash_file(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()


def read_vti(path,array):
 import pyvista as pv
 g=pv.read(path);shape=tuple(g.dimensions[::-1]);a=np.asarray(g.point_data[array])
 return a.reshape(shape+a.shape[1:]),np.asarray(g.spacing),np.array([g.bounds[0],g.bounds[2],g.bounds[4]])


def write_vti(path,a,spacing,origin,name='ctpro_pore'):
 a=np.asarray(a);nz,ny,nx=a.shape[:3];ncomp=1 if a.ndim==3 else a.shape[3]
 values=' '.join(format(float(v),'.17g') for v in a.ravel(order='C'))
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(f'''<?xml version="1.0"?>
<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian"><ImageData WholeExtent="0 {nx-1} 0 {ny-1} 0 {nz-1}" Origin="{' '.join(format(float(v),'.17g') for v in origin)}" Spacing="{' '.join(format(float(v),'.17g') for v in spacing)}"><Piece Extent="0 {nx-1} 0 {ny-1} 0 {nz-1}"><PointData Scalars="{name}"><DataArray type="Float64" Name="{name}" NumberOfComponents="{ncomp}" format="ascii">{values}</DataArray></PointData><CellData/></Piece></ImageData></VTKFile>''')


def axis_map(axis):
 # Same explicit contract as source loadPermutedMesh: original XYZ =
 # internal XYZ indexed by this permutation (not an image-overlap heuristic).
 return {'x':(0,1,2),'y':(2,0,1),'z':(1,2,0)}[axis]


def restore_scalar(a,axis):
 p=axis_map(axis);return np.ascontiguousarray(np.transpose(a,tuple(2-p[j] for j in (2,1,0))))


def restore_vector(a,axis):
 p=axis_map(axis);order=tuple(2-p[j] for j in (2,1,0))+(3,)
 return np.ascontiguousarray(np.transpose(a,order)[...,p])


def internal_shape(original_shape,axis):
 xyz=np.array(original_shape[::-1]);p=axis_map(axis);out=np.empty(3,int)
 for original,internal in enumerate(p):out[internal]=xyz[original]
 return tuple(out[::-1])


def merge_native(vtm):
 import pyvista as pv
 def leaves(g):
  if isinstance(g,pv.MultiBlock):
   for sub in g:yield from leaves(sub)
  elif isinstance(g,pv.ImageData):yield g
  else:raise ValueError('native VTM contains non-ImageData block')
 chunks=list(leaves(pv.read(vtm)))
 spacing=np.asarray(chunks[0].spacing);bounds=np.array([[g.bounds[0],g.bounds[2],g.bounds[4]] for g in chunks])
 origin=bounds.min(axis=0);shape=np.zeros(3,int);offsets=[]
 names=set(chunks[0].point_data.keys())
 for g,point_origin in zip(chunks,bounds):
  if not np.allclose(g.spacing,spacing,rtol=1e-5,atol=1e-14):raise ValueError('native MPI spacing mismatch')
  off=np.rint((point_origin-origin)/spacing).astype(int)
  if np.max(np.abs((point_origin-origin)/spacing-off))>GRID_TOL:raise ValueError('MPI block points off global grid')
  offsets.append(off);shape=np.maximum(shape,off+np.array(g.dimensions));names&=set(g.point_data.keys())
 arrays={};counts=np.zeros(tuple(shape[::-1]),np.uint16);overlaps={}
 for name in names:
  raw=np.asarray(chunks[0].point_data[name]);arrays[name]=np.full(tuple(shape[::-1])+raw.shape[1:],np.nan,float);overlaps[name]=0.
 for g,off in zip(chunks,offsets):
  size=np.array(g.dimensions);sl=tuple(slice(int(o),int(o+n)) for o,n in zip(off[::-1],size[::-1]));have=counts[sl]>0
  for name in names:
   raw=np.asarray(g.point_data[name]);a=raw.reshape(tuple(size[::-1])+raw.shape[1:]);dest=arrays[name][sl]
   if have.any():overlaps[name]=max(overlaps[name],float(np.max(np.abs(dest[have]-a[have]))))
   dest[~have]=a[~have]
  counts[sl]+=1
 if (counts==0).any():raise ValueError('uncovered native MPI global point')
 return arrays,spacing,origin,counts,overlaps


def restore_native(vtm,geometry_vti,axis,input_active=None):
 input_mask,spacing,origin=read_vti(geometry_vti,'ctpro_pore');input_mask=input_mask.astype(bool)
 if input_active is not None:
  input_active=np.asarray(input_active,bool)
  if input_active.shape!=input_mask.shape:raise ValueError('assigned active mask shape mismatch')
  input_mask=input_active
 fields,nspacing,norigin,counts,overlap=merge_native(vtm)
 size=internal_shape(input_mask.shape,axis)
 # The self-owned solver geometry puts original sample index 0 at internal
 # physical coordinate (0,0,0); reservoirs/padding occupy negative coordinates.
 start_xyz=np.rint(-norigin/nspacing).astype(int)
 if np.max(np.abs(-norigin/nspacing-start_xyz))>GRID_TOL:raise ValueError('sample zero is not a native grid point')
 sl=tuple(slice(int(o),int(o+n)) for o,n in zip(start_xyz[::-1],size))
 result={}
 for name,a in fields.items():
  cropped=a[sl]
  result[name]=restore_vector(cropped,axis) if cropped.ndim==4 and cropped.shape[-1]==3 else restore_scalar(cropped,axis) if cropped.ndim==3 else np.ascontiguousarray(np.transpose(cropped,tuple(2-axis_map(axis)[j] for j in (2,1,0))+(3,)))
 material_name=next((n for n in result if 'geometry' in n.lower()),None)
 if material_name is None:raise ValueError('actual native geometry/material field missing')
 active=np.isin(np.rint(result[material_name]).astype(int),[1,5,6,7,8])
 checks={'native_material_equals_input_voxelwise':bool(np.array_equal(active,input_mask)),
         'native_shape_matches_original':active.shape==input_mask.shape,
         'scalar_vector_finite':all(np.isfinite(a).all() for a in result.values()),
         'sample_origin_from_native_world_coordinates':True,
         'overlap_material_agrees':overlap[material_name]==0,
         'input_spacing_isotropic_for_LBM':bool(np.allclose(spacing,spacing[0],rtol=1e-12,atol=0))}
 speed=np.linalg.norm(result['physVelocity'],axis=-1)
 checks['no_velocity_in_input_solid']=float(speed[~input_mask].max(initial=0))<1e-10
 info={'passed':all(checks.values()),'checks':checks,'axis':axis,'input_shape_zyx':list(input_mask.shape),
       'native_offsets_zyx':start_xyz[::-1].tolist(),'internal_to_original_index':list(axis_map(axis)),
       'scalar_array_transpose':list(2-axis_map(axis)[j] for j in (2,1,0)),
       'vector_components_original_from_internal':list(axis_map(axis)),
       'spacing_xyz_m':spacing.tolist(),'origin_xyz_m':origin.tolist(),'MPI_overlap_max_abs_difference':overlap,
       'MPI_unique_points':int(counts.size),'MPI_duplicate_samples':int((counts.astype(np.int64)-1).sum()),
       'geometry_sha256':hash_file(geometry_vti),'native_vtm_sha256':hash_file(vtm),
       'source':'derived from loadPermutedMesh/createMesh and VTI physical point coordinates; no best overlap transpose'}
 return result,input_mask,spacing,origin,info
