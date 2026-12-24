"""Native pore and wall support for paired, read-only CT grid diagnostics."""
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
from scipy import ndimage

from .ct_throats import LOCAL_COMPONENT_POLICY, _block_components
from .interface_domains import Layout


def _counts(cells, shape):
    return np.bincount(cells, minlength=int(np.prod(shape)))


def _owners(index, native, factor):
    shape = tuple(n // factor for n in native)
    position = np.unravel_index(index, native)
    return np.ravel_multi_index(tuple(x // factor for x in position), shape)


def _target_voxels(keys, native):
    stride = np.array([native[1]*native[2], native[2], 1])
    return keys//6 + (keys % 2)*stride[(keys % 6)//2]


def _half_keys(aperture):
    if aperture.native_port_indices is None or aperture.policy != LOCAL_COMPONENT_POLICY:
        raise ValueError('Local native half-face identities are required')
    parts = []
    for axis, (port, pair) in enumerate(zip(aperture.ports, aperture.native_port_indices, strict=True)):
        for side, flag in enumerate(port[-2:]):
            parts.append(6 * pair[0][flag] + 2 * axis + side)
    return np.sort(np.concatenate(parts))


@dataclass(frozen=True)
class NativeSites:
    """One local connected component per selected cell, before pairing."""
    ports: np.ndarray
    bodies: np.ndarray
    factor: int
    native: tuple
    target: int
    resolved: tuple
    labels_sha256: str
    port_sha256: str

    @classmethod
    def recover(cls, labels, factor, resolved, target, aperture):
        if (type(factor) is not int or factor < 3 or labels.ndim != 3
                or tuple(x*factor for x in aperture.shape) != labels.shape or target not in resolved):
            raise ValueError('Incorrect pore label or reaction grid')
        ports = _half_keys(aperture)
        voxels = _target_voxels(ports, labels.shape)
        if (len(np.unique(voxels)) != len(ports) or np.any(labels.ravel()[voxels] != target)
                or not np.array_equal(_counts(_owners(voxels, labels.shape, factor), aperture.shape),
                                      aperture.throat_count)):
            raise ValueError('Throat voxels are not unique or are on the wrong support')
        pore = np.isin(labels, resolved)
        components, n = _block_components(pore, factor)
        # Each retained half-face belongs to the winner selected in its own block.
        # Flood only that block, even when the same pore continues next door.
        active = np.zeros(n + 1, dtype=bool)
        active[components.ravel()[voxels]] = True
        if active[0] or active.sum() != np.count_nonzero(aperture.throat_count):
            raise ValueError('Ambiguous local throat component')
        mask = (labels == target) & ndimage.binary_dilation(~pore)
        mask &= active[components]
        if not mask.ravel()[voxels].all():
            raise ValueError('Throat does not contact a native wall')
        mask.ravel()[voxels] = False
        bodies = np.flatnonzero(mask)
        if not np.array_equal(_counts(_owners(bodies, labels.shape, factor), aperture.shape),
                              aperture.body_count):
            raise ValueError('Recovered body support disagrees with the compiled local aperture')
        return cls(ports, bodies, factor, labels.shape, target, tuple(sorted(resolved)),
                   sha256(labels.tobytes()).hexdigest(), aperture.port_sha256())


def _local_area(labels, voxels, factor, resolved, spacing):
    """Face area at each target voxel, excluding ROI boundaries and block cuts."""
    area = np.zeros(len(voxels))
    for axis, positions in enumerate(np.unravel_index(voxels, labels.shape)):
        stride = int(np.prod(labels.shape[axis+1:]))
        for sign, cut in ((-1,0),(1,factor-1)):
            i = np.flatnonzero(positions % factor != cut)
            neighbour = labels.ravel()[voxels[i]+sign*stride]
            area[i] += (~np.isin(neighbour, resolved)) * (spacing.prod()/spacing[axis])
    return area


@dataclass(frozen=True)
class CommonSites:
    """Intersection of the two placement rules with a wetted pair in each fine cell."""
    ports: np.ndarray
    bodies: np.ndarray
    native: tuple
    factor: int
    area_m2: np.ndarray
    body_intersection: int
    throat_intersection: int
    source_ports: tuple

    @classmethod
    def match(cls, labels, coarse, fine, spacing_zyx_m):
        spacing = np.asarray(spacing_zyx_m, float)
        if (labels.shape != coarse.native or labels.shape != fine.native or
                coarse.factor <= fine.factor or coarse.factor % fine.factor or
                coarse.target != fine.target or coarse.resolved != fine.resolved or
                coarse.labels_sha256 != fine.labels_sha256 or
                sha256(labels.tobytes()).hexdigest() != fine.labels_sha256 or
                spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0))):
            raise ValueError('Expected nested grids on the same CT labels and metric')
        h = np.intersect1d(coarse.ports, fine.ports, assume_unique=True)
        b = np.intersect1d(coarse.bodies, fine.bodies, assume_unique=True)
        t = _target_voxels(h, labels.shape)
        if not ((labels.ravel()[t] == fine.target).all() and (labels.ravel()[b] == fine.target).all()):
            raise ValueError('Changed common CT target')
        f = fine.factor
        shape = tuple(n // f for n in labels.shape)
        a = _local_area(labels, t, f, fine.resolved, spacing)
        c = _local_area(labels, b, f, fine.resolved, spacing)
        x, y = (_owners(v, labels.shape, f) for v in (t, b))
        paired = (_counts(x[a > 0], shape) > 0) & (_counts(y[c > 0], shape) > 0)
        keep_t = paired[x] & (a > 0)
        keep_b = paired[y] & (c > 0)
        area = np.bincount(x[keep_t], weights=a[keep_t], minlength=paired.size)
        area += np.bincount(y[keep_b], weights=c[keep_b], minlength=paired.size)
        return cls(h[keep_t], b[keep_b], labels.shape, f, area, b.size, h.size,
                   ((coarse.factor,coarse.port_sha256),(fine.factor,fine.port_sha256)))

    def capacity(self):
        shape = tuple(n // self.factor for n in self.native)
        counts = [_counts(_owners(v, self.native, self.factor), shape)
                  for v in (_target_voxels(self.ports,self.native), self.bodies)]
        return np.minimum(*counts)

    def layouts(self, coarse_factor, water_m3, target_m3, film_settings):
        """Aggregate only the wetted fine volume, after applying local caps once."""
        if coarse_factor != self.source_ports[0][0]:
            raise ValueError('Non-nested fluid partitions')
        fine = Layout.create(water_m3, target_m3, self.area_m2, **film_settings)
        shape = tuple(n // self.factor for n in self.native)
        if int(np.prod(shape)) != fine.n_mobile:
            raise ValueError('Fine fluid input does not match the contact grid')
        parent = _owners(np.arange(fine.n_mobile), shape, coarse_factor//self.factor)
        aggregate = lambda x: np.bincount(parent, weights=x)
        wet = np.zeros(fine.n_mobile)
        wet[fine.cells] = fine.area_m2
        coarse = Layout.create(aggregate(water_m3), aggregate(target_m3), aggregate(wet), **film_settings)
        if not np.array_equal(np.flatnonzero(aggregate(wet)),coarse.cells):
            raise ValueError('Common film positions lost on restriction')
        for source, expected in ((fine.area_m2,coarse.area_m2),
                                 (fine.exchange_m3_s,coarse.exchange_m3_s),
                                 (fine.volume_m3[fine.n_mobile:],coarse.volume_m3[coarse.n_mobile:])):
            wet[fine.cells] = source
            if not np.allclose(aggregate(wet)[coarse.cells], expected, rtol=1.e-13, atol=0.):
                raise ValueError('Common film projection is not conservative')
        if not np.allclose(aggregate(fine.volume_m3[:fine.n_mobile]),
                           coarse.volume_m3[:coarse.n_mobile], rtol=1.e-13, atol=0.):
            raise ValueError('Common mobile water projection is not conservative')
        return coarse, fine

    def restrict(self, aperture):
        """Keep only shared native ports for an isolated conductance comparison."""
        if (aperture.policy != LOCAL_COMPONENT_POLICY or aperture.native_port_indices is None or
                any(n % m for n,m in zip(self.native, aperture.shape, strict=True))):
            raise ValueError('Expected a local native aperture')
        factor = self.native[0] // aperture.shape[0]
        if (factor % self.factor or tuple(factor*n for n in aperture.shape) != self.native or
                (factor, aperture.port_sha256()) not in self.source_ports):
            raise ValueError('Incompatible pressure grid')
        ports, native = [], []
        for d,(group, pair) in enumerate(zip(aperture.ports, aperture.native_port_indices, strict=True)):
            flags = [flag & np.isin(6*pair[0]+2*d+side, self.ports)
                     for side,flag in enumerate(group[-2:])]
            keep = flags[0] | flags[1]
            ports.append(tuple(x[keep] for x in (*group[:-2], *flags)))
            native.append(tuple(x[keep] for x in pair))
        if sum(int(left.sum()+right.sum()) for *_,left,right in ports) != self.ports.size:
            raise ValueError('Common throat outside supplied aperture')
        counts = [_counts(_owners(v,self.native,factor), aperture.shape)
                  for v in (_target_voxels(self.ports,self.native), self.bodies)]
        if (np.any(counts[0] > aperture.throat_count) or np.any(counts[1] > aperture.body_count)
                or not np.array_equal(counts[0]>0,counts[1]>0)):
            raise ValueError('Common placement exceeds local support')
        return replace(aperture, ports=tuple(ports), native_port_indices=tuple(native),
                       throat_count=counts[0], body_count=counts[1],
                       policy='frreact.paired-ct-review/1')

    def summary(self, coarse, fine, voxel_m3):
        digest = lambda a: sha256(np.asarray(a, dtype='<i8').tobytes()).hexdigest()
        return dict(common_body_voxels=int(self.body_intersection),
                    common_half_faces=int(self.throat_intersection),
                    paired_body_voxels=int(self.bodies.size), paired_half_faces=int(self.ports.size),
                    body_sha256=digest(self.bodies), half_face_sha256=digest(self.ports),
                    equal_placement_m3=float(self.capacity().sum()*voxel_m3),
                    parents=len(coarse.cells), children=len(fine.cells),
                    film_m3=float(fine.volume_m3[fine.n_mobile:].sum()),
                    wet_area_m2=float(fine.area_m2.sum()), exchange_m3_s=float(fine.exchange_m3_s.sum()))
