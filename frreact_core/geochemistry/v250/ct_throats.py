"""Allocate equal local fill to pore bodies or CT-supported shared-face throats."""

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
from scipy import ndimage


GLOBAL_COMPONENT_POLICY = 'frreact.ct-throat-placement/1'
LOCAL_COMPONENT_POLICY = 'frreact.ct-throat-placement/2'


def _block_components(pore, factor):
    """Label six-connected pore components with an impermeable gap between blocks."""
    coordinates = tuple(np.arange(size)+np.arange(size)//factor for size in pore.shape)
    padded = np.zeros(tuple(index[-1]+1 for index in coordinates),dtype=bool)
    support = np.ix_(*coordinates)
    padded[support] = pore
    labels, count = ndimage.label(padded)
    return labels[support], count


@dataclass(frozen=True)
class Aperture:
    """One-voxel half-throats on shared faces, with disjoint volume support."""

    shape: tuple
    pore_target: int
    through_count: np.ndarray
    throat_count: np.ndarray
    body_count: np.ndarray
    ports: tuple
    policy: str
    native_port_indices: tuple | None = None

    @classmethod
    def compile(cls, labels, factor, classes, resolved, target, *, axis, policy=GLOBAL_COMPONENT_POLICY,
                record_native_ports=False):
        ids = np.asarray(classes)
        labels = np.asarray(labels)
        if policy not in (GLOBAL_COMPONENT_POLICY,LOCAL_COMPONENT_POLICY):
            raise ValueError('Unknown CT throat placement policy')
        if (labels.ndim != 3 or labels.dtype.kind not in 'iu' or type(factor) is not int or factor < 3
                or any(n < factor or n % factor for n in labels.shape) or target not in resolved
                or ids.ndim != 1 or not set(resolved).issubset(classes)
                or not np.all(ids[1:] > ids[:-1]) or axis not in (0,1,2)):
            raise ValueError('Throat geometry requires nested CT labels and an ordered material axis')
        shape = tuple(n//factor for n in labels.shape)
        n = np.prod(shape)
        pore = np.isin(labels, resolved)
        components, count = ndimage.label(pore)
        low, high = (np.unique(np.take(components, i, axis=axis)) for i in (0,-1))
        ids_through = np.intersect1d(low[low > 0], high[high > 0], assume_unique=True)
        native_blocks = tuple(k for width in shape for k in (width,factor))
        through_count = np.isin(components,ids_through).reshape(native_blocks).sum(axis=(1,3,5)).ravel()
        if policy == LOCAL_COMPONENT_POLICY:
            # A connection through another coarse block cannot join two local
            # inventories. The native through-count above retains ROI connectivity.
            del components
            components, count = _block_components(pore,factor)
        # Restrict placement to target pores with at least one native rock-wall contact.
        candidate = (labels == target) & ndimage.binary_dilation(~pore)
        group_count = count + 1
        walls = np.nonzero(candidate)
        wall_cell = np.ravel_multi_index(tuple(i//factor for i in walls),shape)
        keys, available = np.unique(wall_cell*group_count+components[walls],return_counts=True)
        target_column = int(np.searchsorted(ids, target))
        shared = np.zeros(len(keys),dtype=np.int64)
        ports = []
        native_ports = []
        for d in range(3):
            cuts = np.arange(factor-1,labels.shape[d]-1,factor)
            left = np.take(pore,cuts,axis=d)
            right = np.take(pore,cuts+1,axis=d)
            eligible = left & right & (np.take(candidate,cuts,axis=d) | np.take(candidate,cuts+1,axis=d))
            for transverse in (k for k in range(3) if k != d):
                # Exclude intersections of two coarse-face slabs. A voxel
                # belongs to at most one half-throat volume budget.
                interior = (np.arange(labels.shape[transverse])%factor)
                tile = [1,1,1]
                tile[transverse] = len(interior)
                eligible &= ((interior>0)&(interior<factor-1)).reshape(tile)
            position = list(np.nonzero(eligible))
            a = position.copy()
            b = position.copy()
            a[d], b[d] = cuts[position[d]], cuts[position[d]]+1
            ca, cb = (np.ravel_multi_index(tuple(i//factor for i in xyz),shape) for xyz in (a,b))
            la, lb = (np.searchsorted(ids,labels[tuple(xyz)]) for xyz in (a,b))
            wa, wb = candidate[tuple(a)], candidate[tuple(b)]
            ap = ca*group_count+components[tuple(a)]
            bp = cb*group_count+components[tuple(b)]
            np.add.at(shared,np.searchsorted(keys,ap[wa]),1)
            np.add.at(shared,np.searchsorted(keys,bp[wb]),1)
            face_shape = tuple(width-(i == d) for i,width in enumerate(shape))
            face = np.ravel_multi_index(tuple(j if i==d else j//factor for i,j in enumerate(position)),face_shape)
            ports.append((face,ca,cb,la,lb,wa,wb,ap,bp))
            if record_native_ports:
                native_ports.append(tuple(np.ravel_multi_index(coords,labels.shape) for coords in (a,b)))
        bodies = available-shared
        if np.any(bodies<0):
            raise ValueError('Throat support allocates the same target pore volume more than once')
        # Use the selected component with the largest paired capacity in a block.
        cells = keys//group_count
        matched = np.minimum(shared,bodies)
        order = np.lexsort((keys,-matched,cells))
        ordered = order[matched[order]>0]
        unique_cells, first = np.unique(cells[ordered],return_index=True)
        winner = ordered[first]
        selected = np.full(n,-1,dtype=np.int64)
        selected[unique_cells] = keys[winner]
        throat_count = np.zeros(n,dtype=np.int64)
        body_count = np.zeros(n,dtype=np.int64)
        throat_count[unique_cells], body_count[unique_cells] = shared[winner], bodies[winner]
        supported = []
        kept_native = []
        for direction,(face,a,b,g,h,wa,wb,ap,bp) in enumerate(ports):
            wa &= ap==selected[a]
            wb &= bp==selected[b]
            keep = wa | wb
            supported.append(tuple(part[keep] for part in (face,a,b,g,h,wa,wb)))
            if record_native_ports:
                kept_native.append(tuple(indices[keep] for indices in native_ports[direction]))
        return cls(shape,target_column,through_count,throat_count,body_count,tuple(supported),policy,
                   tuple(kept_native) if record_native_ports else None)

    def capacities(self, material, voxel_volume_m3):
        """Use the inherited target pore fraction on its resolved supports."""
        target = self.pore_target
        factor = np.divide(material.pore()[:,target],material.volume[:,target],
                           out=np.zeros(len(self.body_count)), where=material.volume[:,target]>0.)
        if (not np.isfinite(voxel_volume_m3) or voxel_volume_m3 <= 0.
                or not np.all(np.isfinite(factor) & (factor >= 0.) & (factor <= 1.+2e-13))):
            raise ValueError('Invalid inherited porosity of the restored target class')
        return self.throat_count*factor*voxel_volume_m3, self.body_count*factor*voxel_volume_m3

    def port_sha256(self):
        """Bind the ordered CT face support, including which half may fill."""
        digest = sha256(np.asarray(self.shape,dtype='<i8').tobytes())
        for direction in self.ports:
            digest.update(np.asarray(len(direction[0]),dtype='<i8').tobytes())
            for indices in direction:
                digest.update(np.ascontiguousarray(indices,dtype='<i8').tobytes())
        return digest.hexdigest()

    def face_conductance(self, flow, removed_m3, capacity_m3):
        """Combine aperture-corrected half-throats in series and face ports in parallel."""
        if (flow.shape != self.shape or removed_m3.shape != self.throat_count.shape
                or capacity_m3.shape != removed_m3.shape or not np.all(np.isfinite(capacity_m3) & (capacity_m3 >= 0.))
                or not np.all(np.isfinite(removed_m3) & (removed_m3 >= 0.) & (removed_m3 <= capacity_m3))):
            raise ValueError('Throat deposition must fit its local liquid-filled capacity')
        fill = np.divide(removed_m3,capacity_m3,out=np.zeros_like(removed_m3),where=capacity_m3>0.)
        # Circular equivalent area: a coat leaving area fraction f leaves r²
        # fraction f and Poiseuille conductance fraction f².
        residual = (1.-fill)**2
        permeability = flow.material.permeability()
        if getattr(flow, 'split_native_ports', False):
            return self._partitioned_conductance(flow, permeability, residual)
        original, _ = flow.conductance(permeability)
        updated = []
        for d,(face,a,b,g,h,left_wall,right_wall) in enumerate(self.ports):
            left, right = permeability[a,g], permeability[b,h]
            new_left = left * np.where(left_wall,residual[a],1.)
            new_right = right * np.where(right_wall,residual[b],1.)
            old_pair = _harmonic(left,right)
            new_pair = _harmonic(new_left,new_right)
            weight = flow.area[d]/(flow.factor**2*flow.mu*flow.d[d])
            reduction = weight*np.bincount(face,weights=old_pair-new_pair,minlength=len(original[d]))
            arriving = original[d]-reduction
            if np.any(arriving < -1e-12*original[d]):
                raise ValueError('Aperture correction removes more than the reference face conductance')
            updated.append(np.maximum(arriving,0.))
        return updated

    def _partitioned_conductance(self, flow, permeability, residual):
        """Sum only disjoint measured contact counts, never infer a new face."""
        updated = []
        group_count = permeability.shape[1]
        for d,(face,a,b,g,h,left_wall,right_wall) in enumerate(self.ports):
            registered_face,la,lg,lb,lh,count = flow.contacts[d]
            keys = (registered_face*group_count+lg)*group_count+lh
            selected_keys = (face*group_count+g)*group_count+h
            count_background = count.copy()
            if selected_keys.size:
                order = np.argsort(keys)
                indices = np.searchsorted(keys[order], selected_keys)
                if np.any(indices >= len(order)) or not np.array_equal(keys[order[indices]], selected_keys):
                    raise ValueError('Aperture port has no registered face/material contact')
                # Subtract native contact counts, not floating-point conductances.
                # This keeps a tiny background branch when a much stronger open
                # pore branch shuts; counts cannot create a new cross-face edge.
                np.subtract.at(count_background, order[indices], 1)
            if np.any(count_background < 0):
                raise ValueError('Aperture repeats more native ports than registered')
            weight = flow.area[d]/(flow.factor**2*flow.mu*flow.d[d])
            num_faces = len(flow.edges[d][0])
            background = weight*np.bincount(registered_face,weights=count_background*
                _harmonic(permeability[la,lg],permeability[lb,lh]),minlength=num_faces)
            left, right = permeability[a,g], permeability[b,h]
            left = left * np.where(left_wall,residual[a],1.)
            right = right * np.where(right_wall,residual[b],1.)
            throat = weight*np.bincount(face,weights=_harmonic(left,right),minlength=num_faces)
            updated.append(background+throat)
        return updated


def _harmonic(left, right):
    total = left+right
    return np.divide(2.*left*right,total,out=np.zeros_like(total),where=total>0.)


@dataclass(frozen=True)
class Placement:
    """Throat-first placement of newly formed target minerals, with a body complement."""

    aperture: Aperture
    capacity_m3: np.ndarray
    phases: tuple
    molar_volume_m3: np.ndarray
    body_first: tuple = ()

    def with_body_growth(self, material):
        """Track other permitted precipitates when growth outfills the body.

        Historical columns keep their throat-first priority and order. A
        previous checkpoint lacking the extra columns had zero such deposits
        in its throat. No inherited body stock is moved into a throat.
        """
        site = self.target
        extra = tuple(int(j) for j in np.flatnonzero(
            (material.weights[site] > 0.) & material.volume_phases[site]) if j not in self.phases)
        if not extra:
            return self
        phases = self.phases + extra
        return replace(self, phases=phases, body_first=extra, molar_volume_m3=material.vm[list(phases)])

    def _width(self, stock):
        if stock.ndim != 2 or stock.shape[0] != len(self.capacity_m3) or stock.shape[1] not in (
                len(self.phases), len(self.phases)-len(self.body_first)):
            raise ValueError('Unexpected CT throat phase columns')
        return stock.shape[1]

    @property
    def target(self):
        return self.aperture.pore_target

    def identity(self, material):
        identity = dict(policy=self.aperture.policy, class_id=material.ids[self.target],
                        phases=[material.phases[i] for i in self.phases],
                        molar_volume_m3=self.molar_volume_m3.tolist(),
                        capacity_sha256=capacity_digest(self.capacity_m3))
        if self.aperture.policy == LOCAL_COMPONENT_POLICY:
            identity['ct_port_support_sha256'] = self.aperture.port_sha256()
        return identity

    def retained(self, old, new, throat_mol):
        """Keep the fraction of inherited throat inventory that survives dissolution."""
        width = self._width(throat_mol)
        if width < len(self.phases):
            throat_mol = np.pad(throat_mol, ((0,0),(0,len(self.phases)-width)))
        parent = (old.stock-old.fixed_stock)[:, self.target, self.phases]
        returned = (new.stock-new.fixed_stock)[:, self.target, self.phases]
        if throat_mol.shape != parent.shape or not np.all((throat_mol >= 0.) & (throat_mol <= parent)):
            raise ValueError('Throat minerals do not fit the inherited target phase inventory')
        scale = np.divide(np.minimum(parent,returned),parent,out=np.ones_like(parent),where=parent>0.)
        return throat_mol*scale

    def advance(self, old, new, throat_mol):
        """Release a dissolving phase from both supports in proportion to its inventory."""
        retained = self.retained(old,new,throat_mol)
        parent = (old.stock-old.fixed_stock)[:, self.target, self.phases]
        returned = (new.stock-new.fixed_stock)[:, self.target, self.phases]
        permitted = returned-parent
        incoming = np.maximum(permitted,0.)
        free = np.maximum(self.capacity_m3-retained@self.molar_volume_m3,0.)
        # Only the original phases take throat space ahead of body space.
        count = len(self.phases) - len(self.body_first)
        addition = incoming[:,:count]@self.molar_volume_m3[:count]
        allocated = np.divide(free,addition,out=np.ones_like(addition),where=addition>free)
        occupied = retained.copy()
        occupied[:,:count] += incoming[:,:count]*allocated[:, None]
        pore = new.pore()[:,self.target]
        if self.body_first:
            # Pore already accounts for ALL net mineral changes. Fill precisely
            # the part of the newly precipitated body minerals that cannot fit
            # in the body, in proportion to their volumes. Never use more than
            # the new local growth or the actual remaining throat capacity.
            remaining = np.maximum(self.capacity_m3 - self.volume(occupied), 0.)
            need = np.maximum(remaining - np.maximum(pore, 0.), 0.)
            growth = incoming[:,count:]
            added = growth @ self.molar_volume_m3[count:]
            fraction = np.divide(np.minimum(need,added), added, out=np.zeros_like(added), where=added>0.)
            occupied[:,count:] += growth*fraction[:,None]
        # Summing up to the native inventory can round past its last bit.
        occupied = np.minimum(occupied,returned)
        check_inventory(occupied,self.capacity_m3,self.molar_volume_m3,returned,pore)
        return occupied

    def volume(self, occupancies):
        return occupancies @ self.molar_volume_m3[:self._width(occupancies)]

    def body(self, material, occupancies):
        """Use body permeability as the baseline before narrowing the occupied ports."""
        stock = material.stock.copy()
        stock[:, self.target, self.phases[:self._width(occupancies)]] -= occupancies
        return replace(material, stock=stock)

    def conductance(self, flow, occupancies):
        occupied = self.volume(occupancies)
        allowed = 8*np.finfo(float).eps*self.capacity_m3
        if np.any(occupied > self.capacity_m3 + allowed):
            raise ValueError('Throat mineral inventory exceeds its CT capacity')
        return self.aperture.face_conductance(flow,np.minimum(occupied,self.capacity_m3),self.capacity_m3)


def capacity_digest(capacity_m3):
    return sha256(np.ascontiguousarray(capacity_m3,dtype='<f8').tobytes()).hexdigest()


def check_inventory(stock, capacity, molar_volume, total_stock, pore):
    if (stock.ndim != 2 or stock.shape != total_stock.shape or capacity.shape != pore.shape
            or molar_volume.shape != (stock.shape[1],)
            or not np.all(np.isfinite(capacity) & (capacity >= 0.))
            or not np.all(np.isfinite(molar_volume) & (molar_volume > 0.))
            or not np.isfinite(pore).all()
            or not np.all((stock >= 0.) & (stock <= total_stock))):
        raise ValueError('Invalid CT throat capacity or mineral inventory')
    fill = stock @ molar_volume
    epsilon = 64*np.finfo(float).eps*np.maximum(capacity,np.abs(pore))
    # A cell with no throat can still have a filled body. At exact closure
    # scaling a subtractive residual by itself would reject every negative
    # last bit. Use the deposit scale only to recognize a closed target.
    # The throat capacity bound and the stored signed pore remain unchanged.
    from .class_material import resolved_volume
    physical = resolved_volume(pore,total_stock @ molar_volume)
    # Do not penalise a tiny positive pore if it accommodates real throat
    # space. Capacity and fill are compared at their own scale.
    gap = capacity - fill - np.maximum(physical,pore)
    bad = (fill > capacity + epsilon) | (gap > epsilon)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError('Body and throat volumes do not fit the accepted target pore volume '
                         f'cell={i}, pore={pore[i]:.8g}, capacity={capacity[i]:.8g}, fill={fill[i]:.8g}')
