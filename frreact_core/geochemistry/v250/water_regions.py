"""Map resolved water domains to independent finite-volume transport nodes."""
from dataclasses import dataclass
import math
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import generate_binary_structure, label
from scipy.sparse import coo_matrix

from . import native_flow_axes


def adjacent(axis):
    return (tuple(slice(None,-1) if d==axis else slice(None) for d in range(3)),
            tuple(slice(1,None) if d==axis else slice(None) for d in range(3)))


def split_staggered_faces(fields, shape, axis):
    """Extract internal faces and the two signed exterior planes of a Darcy field."""
    drive = native_flow_axes.index(axis)
    shared, boundary = [], None
    for dim, name in enumerate(native_flow_axes.AXES):
        faces = np.asarray(fields[f'Q{name}_m3_s'])
        expected = tuple(n+(i==dim) for i,n in enumerate(shape))
        if faces.shape != expected:
            raise ValueError(f'Native {name} staggered faces do not match the registered grid')
        low, high = (np.take(faces, end, axis=dim) for end in (0, -1))
        if dim == drive:
            boundary = np.stack((-low, high))
        elif np.any(low != 0.) or np.any(high != 0.):
            raise ValueError(f'Unexpected native boundary flow on closed {name} faces')
        cuts = tuple(slice(1, -1) if i==dim else slice(None) for i in range(3))
        shared.append(faces[cuts])
    return shared, boundary


@dataclass(frozen=True)
class WaterRegions:
    """A deterministic partition by six-connected wet voxels inside each block."""
    native_region: np.ndarray
    region_cell: np.ndarray
    coarse_shape: tuple
    factor: int

    @classmethod
    def from_mask(cls, wet, factor):
        wet = np.asarray(wet)
        if (wet.ndim!=3 or wet.dtype!=bool or type(factor) is not int or factor<1
                or any(n%factor for n in wet.shape) or not wet.any()):
            raise ValueError('Require an explicit wet voxel mask and exactly nested coarse blocks')
        coarse = tuple(n//factor for n in wet.shape)
        ids = np.full(wet.shape,-1,dtype=np.int32)
        owners = []
        next_id = 0
        neighbors = generate_binary_structure(3,1)
        for block in np.ndindex(coarse):
            cut = tuple(slice(i*factor,(i+1)*factor) for i in block)
            selected = wet[cut]
            if np.all(selected):
                ids[cut] = next_id
                count = 1
            elif np.any(selected):
                local,count = label(selected,structure=neighbors)
                ids[cut] = np.where(selected,local+next_id-1,-1)
            else:
                continue
            owners.extend([np.ravel_multi_index(block,coarse)]*count)
            next_id += count
        return cls(ids,np.asarray(owners,dtype=np.int64),coarse,factor)

    @property
    def count(self):
        return len(self.region_cell)

    def require_mixed_compatibility(self):
        counts = np.bincount(self.region_cell,minlength=math.prod(self.coarse_shape))
        if np.any(counts>1):
            raise ValueError('同一粗格内存在独立水域。单水域工作流无法在此网格保留独立水相。')
        if np.any(counts==0):
            raise ValueError('当前单水域工作流无法处理整格干区。')

    def sum_native(self, values):
        values = np.asarray(values)
        if values.shape!=self.native_region.shape:
            raise ValueError('Native fields must share the registered ZYX shape')
        wet = self.native_region>=0
        return np.bincount(self.native_region[wet],weights=values[wet],minlength=self.count)

    def sum_to_cells(self, values):
        values = np.asarray(values)
        if values.shape!=(self.count,):
            raise ValueError('Expected one value per connected water region')
        return np.bincount(self.region_cell,weights=values,minlength=math.prod(self.coarse_shape)).reshape(self.coarse_shape)

    def wall_contacts(self, spacing_zyx_m):
        """Partition each dry interface voxel by the area of its wet faces."""
        pitch = np.asarray(spacing_zyx_m,float)
        if pitch.shape!=(3,) or not np.all(np.isfinite(pitch)&(pitch>0)):
            raise ValueError('Invalid native coordinates for mineral contacts')
        index = np.arange(self.native_region.size).reshape(self.native_region.shape)
        donors,receivers,areas = [],[],[]
        for axis in range(3):
            left,right = adjacent(axis)
            for host,liquid in ((left,right),(right,left)):
                target = self.native_region[liquid]
                shared = (self.native_region[host]<0)&(target>=0)
                donors.append(index[host][shared])
                receivers.append(target[shared])
                areas.append(np.full(int(shared.sum()),np.prod(pitch)/pitch[axis]))
        donor,target,area = map(np.concatenate,(donors,receivers,areas))
        unique,inverse = np.unique(donor,return_inverse=True)
        total = np.bincount(inverse,weights=area,minlength=unique.size)
        return donor,target,area/total[inverse]

    def wall_volumes(self, spacing_zyx_m, fraction, dry_porosity, geometry='voxel_at_face_contact'):
        pitch = np.asarray(spacing_zyx_m,float)
        if type(fraction) not in (int,float) or not np.isfinite(fraction) or not 0<=fraction<=1:
            raise ValueError('Wall accessibility fraction must be explicitly between zero and one')
        donor,target,weight = self.wall_contacts(pitch)
        locations = np.unravel_index(donor,self.native_region.shape)
        parent = np.ravel_multi_index(tuple(d//self.factor for d in locations),self.coarse_shape)
        if geometry=='centroid_pyramids':
            # Six nonoverlapping pyramids join the voxel centre to its faces.
            # Each is one-sixth of rectangular voxel volume, even for anisotropic pitch.
            weight = np.full(weight.shape,1./6.)
        elif geometry!='voxel_at_face_contact':
            raise ValueError('Unknown wet-face mineral allocation geometry')
        dry_porosity = self.check_dry_porosity(dry_porosity)
        available_solid = 1.-dry_porosity.ravel()[donor]
        return donor,target,parent,float(fraction*np.prod(pitch))*weight*available_solid

    def check_dry_porosity(self, dry_porosity):
        value = np.broadcast_to(np.asarray(dry_porosity,float),self.native_region.shape)
        if np.any(~np.isfinite(value)|(value<0)|(value>1)|(value>0)&(self.native_region>=0)):
            raise ValueError('Unresolved porosity must be within [0,1] and outside the wet graph')
        return value

    def inventory(self, phi, labels, fractions_by_class, molar_volume_m3, voxel_m3,
                  *, wall_fraction=0., spacing_zyx_m=None, dry_porosity=0., wall_geometry='voxel_at_face_contact'):
        """Transfer declared solid volumes at wet faces while retaining all dry inventory.

        An oxide volume assigned to one water region is removed from its original
        dry stock. The allocation cannot move aqueous mass across a dry voxel.
        """
        phi, labels = self._check_porosity(phi), np.asarray(labels)
        volumes = np.asarray(molar_volume_m3,float)
        if (labels.shape!=phi.shape or volumes.ndim!=1 or not np.all(np.isfinite(volumes)&(volumes>0))
                or not np.isfinite(voxel_m3) or voxel_m3<=0 or set(np.unique(labels))!=set(fractions_by_class)):
            raise ValueError('Invalid class inventory or molar volumes')
        if type(wall_fraction) not in (int,float) or not np.isfinite(wall_fraction) or not 0<=wall_fraction<=1:
            raise ValueError('Wall accessibility fraction must be explicitly between zero and one')
        water = self.sum_native(phi)*voxel_m3
        bulk = self.sum_native(np.ones(phi.shape,dtype=np.uint8))*voxel_m3
        solid = np.zeros((self.count,len(volumes)))
        inaccessible = np.zeros((math.prod(self.coarse_shape),len(volumes)))
        blocks = tuple(size for n in self.coarse_shape for size in (n,self.factor))
        dry = self.native_region<0
        dry_porosity = self.check_dry_porosity(dry_porosity)
        remaining_dry = dry*(1.-dry_porosity)
        unresolved = dry_porosity.reshape(blocks).sum(axis=(1,3,5)).ravel()*voxel_m3
        if wall_fraction:
            if not np.isclose(np.prod(np.asarray(spacing_zyx_m,float)),voxel_m3,rtol=1e-12,atol=0.):
                raise ValueError('Wall allocation spacing must match the entered voxel volume')
            donor,target,_,wall_m3 = self.wall_volumes(spacing_zyx_m,wall_fraction,dry_porosity,wall_geometry)
            donor_classes = labels.ravel()[donor]
            used = np.bincount(donor,weights=wall_m3/voxel_m3,minlength=phi.size)
            available = remaining_dry.ravel()
            if np.any(used-available>2e-12):
                raise ValueError('Wall allocation exceeds local donor inventory')
            available -= np.minimum(available,used)
            bulk += np.bincount(target,weights=wall_m3,minlength=self.count)

        for material, fractions in fractions_by_class.items():
            fractions = np.asarray(fractions,float)
            cells = labels==material
            if (fractions.shape!=volumes.shape or np.any(~np.isfinite(fractions) | (fractions<0))
                    or (np.any(phi[cells]<1.) and not np.isclose(fractions.sum(),1.,rtol=0.,atol=1e-12))):
                raise ValueError(f'Mineral fractions do not cover class {material}')
            accessible_solid = self.sum_native(cells*(1.-phi))*voxel_m3
            if wall_fraction:
                contact = donor_classes==material
                accessible_solid += np.bincount(target[contact],weights=wall_m3[contact],minlength=self.count)
            dry_solid = (cells*remaining_dry).reshape(blocks).sum(axis=(1,3,5)).ravel()*voxel_m3
            solid += accessible_solid[:,None]*fractions
            inaccessible += dry_solid[:,None]*fractions
        if not np.allclose(water+solid.sum(axis=1),bulk,rtol=2e-12,atol=0.):
            raise ValueError('Resolved water and accessible mineral volumes do not close')
        volume = math.prod(self.native_region.shape)*voxel_m3
        if not np.isclose(bulk.sum()+inaccessible.sum()+unresolved.sum(),volume,rtol=2e-12,atol=0.):
            raise ValueError('Accessible and inaccessible inventories do not close the native domain')
        return dict(water_m3=water,bulk_m3=bulk,stock_mol=solid/volumes,
                    inaccessible_stock_mol=inaccessible/volumes,unresolved_pore_capacity_m3=unresolved)

    def _check_porosity(self, phi):
        phi = np.asarray(phi)
        if (phi.shape!=self.native_region.shape or np.any(~np.isfinite(phi)|(phi<0)|(phi>1))
                or not np.array_equal(phi>0,self.native_region>=0)):
            raise ValueError('Water volume must match the explicitly registered native support')
        return phi

    def graph(self, phi, spacing_zyx_m, *, native_faces=None, native_x_outward=None,
              native_outward=None, axis='x', diffusion_m2_s=0., dispersivity_m=0., balance_rtol=1e-5):
        """Project native counterflow separately and exchange only across wet contacts.

        A sealed graph is specified by an omitted native face field. The
        Darcy boundary is recovered at the native Dirichlet planes before
        grouping, so distinct water domains never share a mixing port.
        """
        phi = self._check_porosity(phi)
        pitch = np.asarray(spacing_zyx_m,float)
        if (pitch.shape!=(3,) or not np.all(np.isfinite(pitch)&(pitch>0))
                or any(not np.isfinite(x) or x<0 for x in (diffusion_m2_s,dispersivity_m,balance_rtol))):
            raise ValueError('Invalid native coordinates or exchange parameter')
        drive = native_flow_axes.index(axis)
        transverse = tuple(dim for dim in range(3) if dim != drive)
        plane_shape = (2, *[phi.shape[dim] for dim in transverse])
        if native_faces is not None and (len(native_faces)!=3 or phi.shape[drive]<2):
            raise ValueError('Require three oriented native face arrays in ZYX order and two drive planes')
        if native_x_outward is not None:
            if axis != 'x' or native_outward is not None:
                raise ValueError('The legacy explicit X ports require a single X boundary')
            native_outward = native_x_outward
        if native_outward is not None:
            native_outward = np.asarray(native_outward)
            if (native_faces is None or native_outward.shape!=plane_shape
                    or not np.isfinite(native_outward).all()):
                raise ValueError('Explicit ports must be finite native drive planes from the same flow field')
        voxel = float(np.prod(pitch))
        water = self.sum_native(phi)*voxel
        adv, exchange = [], []
        plane_div = np.zeros(plane_shape)
        for dim in range(3):
            low,high = adjacent(dim)
            a,b = self.native_region[low],self.native_region[high]
            wet = (a>=0)&(b>=0)
            cross = wet&(a!=b)
            tails,heads = a[cross],b[cross]
            q = np.zeros(tails.size)
            if native_faces is not None:
                faces = np.asarray(native_faces[dim])
                if faces.shape!=a.shape or not np.isfinite(faces).all():
                    raise ValueError('Invalid native face grid or rates')
                if np.any(faces[~wet]!=0):
                    raise ValueError(f'Native {native_flow_axes.AXES[dim]} flow crosses an inactive voxel; the wet topology and solver domain disagree')
                q = faces[cross]
                positive,negative = q>0,q<0
                adv.extend(((tails[positive],heads[positive],q[positive]),
                            (heads[negative],tails[negative],-q[negative])))
                if dim==drive:
                    plane_div[0] += np.take(faces,0,axis=drive)
                    plane_div[1] -= np.take(faces,-1,axis=drive)
                else:
                    l,h = (tuple(sl[i] for i in transverse) for sl in (low,high))
                    for side,end in enumerate((0,-1)):
                        edge = np.take(faces,end,axis=drive)
                        plane_div[side][l] += edge
                        plane_div[side][h] -= edge
            if diffusion_m2_s or dispersivity_m:
                left,right = phi[low][cross],phi[high][cross]
                wet_area = (2*left*right/(left+right))*(voxel/pitch[dim])
                length = self.factor*pitch[dim]
                gross = np.abs(q)
                rates = (diffusion_m2_s*wet_area + dispersivity_m*gross)/length
                positive = rates>0
                exchange.append((tails[positive],heads[positive],rates[positive]))

        tail,head,rates = _combine(adv,self.count)
        a,b,conductance = _combine(exchange,self.count)
        side_nodes = np.moveaxis(np.take(self.native_region,(0,-1),axis=drive),drive,0)
        exterior = -plane_div
        if native_outward is not None:
            boundary_scale = float(-np.minimum(0.,native_outward).sum())
            if float(np.abs(native_outward-exterior).sum())>balance_rtol*boundary_scale:
                raise ValueError('Explicit native ports do not match the native face balance')
            exterior = native_outward
        boundary_cell, boundary_face, boundary_q = [], [], []
        for side,name in enumerate((axis+'-',axis+'+')):
            ports = exterior[side]
            if np.any(ports[side_nodes[side]<0]!=0):
                raise ValueError('Native boundary flow crosses an inactive voxel')
            for sign in (-1,1):
                keep = sign*ports>0
                amounts = np.bincount(side_nodes[side][keep],weights=ports[keep],minlength=self.count)
                nodes = np.flatnonzero(amounts)
                boundary_cell.append(nodes)
                boundary_face.append(np.full(nodes.size,name,dtype='U2'))
                boundary_q.append(amounts[nodes])
        nodes,faces,outward = map(np.concatenate,(boundary_cell,boundary_face,boundary_q))
        residual = (np.bincount(tail,weights=rates,minlength=self.count)
                    - np.bincount(head,weights=rates,minlength=self.count)
                    + np.bincount(nodes,weights=outward,minlength=self.count))
        q_in,q_out = float(-outward[outward<0].sum()),float(outward[outward>0].sum())
        imbalance = float(np.abs(residual).sum())
        if abs(q_in-q_out)>balance_rtol*q_in or imbalance>balance_rtol*q_in:
            raise ValueError('Regional control-volume balance fails the registered native flow tolerance')
        return SimpleNamespace(water_m3=water,internal_from=tail,internal_to=head,
            internal_q_m3_s=rates,boundary_cell=nodes,boundary_face=faces,boundary_outward_q_m3_s=outward,
            diffusion_endpoints=np.column_stack((a,b)),diffusion_m3_s=conductance), dict(
                water_regions=self.count,water_capacity_m3=float(water.sum()),water_in_m3_s=q_in,
                water_out_m3_s=q_out,regional_abs_divergence_m3_s=imbalance,
                boundary_source='explicit native exterior rates' if native_outward is not None
                    else (f'native {axis}-plane residual' if native_faces is not None else 'sealed'),
                diffusion_distance='Coarse-cell pitch in each native axis; area from shared wet voxel faces')


def _combine(chunks, size):
    if not chunks:
        return np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64),np.empty(0)
    tail,head,value = map(np.concatenate,zip(*chunks,strict=True))
    table = coo_matrix((value.astype(np.float64,copy=False),(tail,head)),shape=(size,size)).tocsr().tocoo()
    return table.row,table.col,table.data