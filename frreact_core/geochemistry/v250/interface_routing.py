"""Group mobile solutes while retaining fine pressure nodes and individual films."""

from dataclasses import dataclass, replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .class_material import MaterialState
from .interface_domains import ReactionOwners, SharedMobileLayout
from .interface_storage import HydraulicStorageMap


FINE_BEFORE_SHARED_CHEMISTRY = 'fine-before-shared-chemistry/1'
_REACTIVE_LOAD_BAND_BITS = 2
REACTIVE_LOAD_BAND_RATIO = float(2**_REACTIVE_LOAD_BAND_BITS)


def require_transport_policy(policy, routing):
    if policy is not None and (policy != FINE_BEFORE_SHARED_CHEMISTRY or routing is None):
        raise ValueError('Unknown fine mobile transport policy or missing shared chemistry routing')


@dataclass(frozen=True)
class MobileRouting:
    """Assign a fixed solute reservoir to each fine pressure and material node."""

    owners: np.ndarray

    def __post_init__(self):
        owners = self.owners
        if (owners.ndim != 1 or not owners.size or owners.dtype.kind not in 'iu'
                or np.any((owners < 0) | (owners >= len(owners)))
                or np.any(np.bincount(owners.astype(np.intp), minlength=self.count) == 0)):
            raise ValueError('Mobile routing must cover consecutive nonempty reservoirs')

    @property
    def count(self):
        return int(self.owners.max()) + 1

    def identity(self):
        payload = np.ascontiguousarray(self.owners,dtype='<i8').tobytes()
        return dict(owners_sha256=sha256(payload).hexdigest(),pressure_nodes=len(self.owners),
                    mobile_reservoirs=self.count)

    @classmethod
    def connected(cls, parents, permissions, marker, edges, *, bins):
        """Pool only connected fine cells of the same parent, eligibility, and bin.

        `edges` are positive physical hydraulic contacts. Binning a parent
        never joins separate components or pools across its material permissions.
        """
        parents, permissions, marker = map(np.asarray, (parents, permissions, marker))
        a, b = (np.asarray(side) for side in edges)
        count = len(parents)
        if (parents.shape != (count,) or not count or parents.dtype.kind not in 'iu'
                or np.any(parents < 0) or permissions.ndim != 2 or len(permissions) != count
                or permissions.dtype.kind != 'b' or marker.shape != parents.shape
                or not np.isfinite(marker).all() or type(bins) is not int or bins < 1
                or a.ndim != 1 or a.shape != b.shape or a.dtype.kind not in 'iu'
                or b.dtype.kind not in 'iu' or np.any((a < 0) | (a >= count) | (b < 0) | (b >= count) | (a == b))):
            raise ValueError('Invalid nested mobile routing support or hydraulic contacts')
        keys = np.column_stack((parents, np.packbits(permissions, axis=1)))
        _, group = np.unique(keys, axis=0, return_inverse=True)
        order = np.lexsort((np.arange(count), marker, group))
        sizes = np.bincount(group)
        starts = np.cumsum(sizes) - sizes
        rank = np.arange(count) - starts[group[order]]
        bin_id = np.empty(count, dtype=int)
        bin_id[order] = rank * np.minimum(bins, sizes[group[order]]) // sizes[group[order]]
        within = (group[a] == group[b]) & (bin_id[a] == bin_id[b])
        adjacency = coo_matrix((np.ones(within.sum(), dtype=bool), (a[within], b[within])),
                               shape=(count, count)).tocsr()
        _, owners = connected_components(adjacency, directed=False, return_labels=True)
        return cls(owners)

    def sum_nodes(self, values):
        values = np.asarray(values)
        if not values.ndim or len(values) != len(self.owners):
            raise ValueError('Fine inventory does not cover the pressure nodes')
        total = np.zeros((self.count, *values.shape[1:]), dtype=values.dtype)
        np.add.at(total, self.owners, values)
        return total

    def require_connected(self, a, b):
        """A newly cut group cannot silently mix across the closed contact."""
        interior = self.owners[a] == self.owners[b]
        size = len(self.owners)
        adjacency = coo_matrix((np.ones(interior.sum(),dtype=bool),(a[interior],b[interior])),
                               shape=(size,size)).tocsr()
        if connected_components(adjacency,directed=False,return_labels=False) != self.count:
            raise ValueError('A closed hydraulic contact split a shared water reservoir')

    def separate_nodes(self, independent, edges):
        """Keep selected mobile assemblages local without joining any other groups."""
        independent = np.asarray(independent)
        if independent.shape != self.owners.shape or independent.dtype.kind != 'b':
            raise ValueError('The independent mobile mask must cover the fine pressure nodes')
        a,b = edges
        kept = (self.owners[a] == self.owners[b]) & ~independent[a] & ~independent[b]
        size = len(independent)
        adjacency = coo_matrix((np.ones(kept.sum(),dtype=bool),(a[kept],b[kept])),
                               shape=(size,size)).tocsr()
        _, owners = connected_components(adjacency,directed=False,return_labels=True)
        return MobileRouting(owners)

    def split_reactive_loads(self, load, edges):
        """Keep connected nodes of broadly similar feedback mineral volume per liquid volume.

        Each class is compared within its current reservoir. A class already
        within a factor of four keeps its existing membership. For a wider
        contrast, positive loads use factor-of-four bands and zeros stay apart.
        Separating the original hydraulic edges also preserves connectivity.
        """
        values = np.asarray(load,dtype=float)
        if (values.ndim!=2 or len(values)!=len(self.owners) or not values.shape[1]
                or np.any(~np.isfinite(values) | (values<0.))):
            raise ValueError('Reactive loads must be finite and nonnegative for each fine node and class')
        shape = (self.count,values.shape[1])
        minimum = np.full(shape,np.inf)
        maximum = np.zeros(shape)
        np.minimum.at(minimum,self.owners,values)
        np.maximum.at(maximum,self.owners,values)
        # Divide the maximum first to avoid overflow on large finite loads.
        broad = maximum / REACTIVE_LOAD_BAND_RATIO > minimum
        _, exponent = np.frexp(values)
        band = np.where(values>0.,(exponent-1)//_REACTIVE_LOAD_BAND_BITS,np.iinfo(np.int32).min)
        signatures = np.where(broad[self.owners],band,0)
        a,b = edges
        kept = (self.owners[a]==self.owners[b]) & np.all(signatures[a]==signatures[b],axis=1)
        size = len(self.owners)
        adjacency = coo_matrix((np.ones(kept.sum(),dtype=bool),(a[kept],b[kept])),
                               shape=(size,size)).tocsr()
        _, owners = connected_components(adjacency,directed=False,return_labels=True)
        return MobileRouting(owners)

    def layout(self, fine):
        if isinstance(fine, SharedMobileLayout) or len(self.owners) != fine.n_mobile:
            raise ValueError('A fine water layout is required before grouping mobile solutes')
        mobile, film = fine.split(fine.volume_m3)
        return SharedMobileLayout(self.owners[fine.cells], fine.area_m2, np.r_[self.sum_nodes(mobile), film],
                                  fine.exchange_m3_s, fine.film_ids)

    def concentration(self, fine, values):
        """Project only the mobile inventories, leaving film concentrations exact."""
        mobile, film = fine.split(values)
        volume = fine.volume_m3[:fine.n_mobile]
        pooled = self.sum_nodes(mobile * volume[:, None]) / self.sum_nodes(volume)[:, None]
        return np.concatenate((pooled, film))

    def expand(self, shared, values):
        """Return the concentration represented at each fine cell and film."""
        if shared.n_mobile != self.count:
            raise ValueError('Shared concentrations do not cover the mobile reservoirs')
        mobile, film = shared.split(values)
        return np.concatenate((mobile[self.owners], film))

    def transport_graph(self, fine, layout):
        """Contract internal edges only. Opposing streams and all ports survive."""
        water = layout.aggregate(layout.volume_m3)
        if (len(fine.water_m3) != len(self.owners) or layout.n_mobile != self.count
                or not np.allclose(water, self.sum_nodes(fine.water_m3), rtol=2e-14, atol=0.)):
            raise ValueError('Transport graph and grouped liquid use different pressure nodes')
        a, b = self.owners[fine.internal_from], self.owners[fine.internal_to]
        across = a != b
        diff = self.owners[fine.diffusion_endpoints]
        diffusion_across = diff[:, 0] != diff[:, 1]
        grouped = SimpleNamespace(water_m3=water,
            internal_from=a[across], internal_to=b[across], internal_q_m3_s=fine.internal_q_m3_s[across],
            diffusion_endpoints=diff[diffusion_across], diffusion_m3_s=fine.diffusion_m3_s[diffusion_across],
            boundary_cell=self.owners[fine.boundary_cell], boundary_face=fine.boundary_face,
            boundary_outward_q_m3_s=fine.boundary_outward_q_m3_s)
        return grouped

    def storage_map(self, previous, updated, transported_water_mol_L, water_molar_mass_kg):
        """Use the same fine nodes when the grouped water drives pressure closure."""
        for layout in (previous, updated):
            if (isinstance(layout, SharedMobileLayout) or layout.n_mobile != len(self.owners)
                    or np.any((layout.film_ids < 0) | (layout.film_ids >= len(self.owners)))):
                raise ValueError('Storage routing requires fine film and pressure identities')
        initial, final = (layout.volume_m3[:layout.n_mobile] for layout in (previous, updated))
        water = np.asarray(transported_water_mol_L)
        if (water.shape != (self.count,) or not np.all(np.isfinite(water) & (water > 0.))
                or not np.isfinite(water_molar_mass_kg) or water_molar_mass_kg <= 0.):
            raise ValueError('Each mobile reservoir needs a positive solvent concentration')
        films = np.union1d(previous.film_ids, updated.film_ids)
        solvent = (1000. * water_molar_mass_kg) * initial * water[self.owners]
        return HydraulicStorageMap(self.owners, films, films, initial, final, solvent)


@dataclass(frozen=True)
class SharedReactionOwners:
    """Keep each physical class capacity when a mobile reactor serves several fine cells."""

    fine: ReactionOwners
    route: MobileRouting
    slots: np.ndarray
    mobile: MaterialState

    @classmethod
    def from_material(cls, material, fine_layout, target, route):
        if len(route.owners) != fine_layout.n_mobile:
            raise ValueError('Fine material and mobile routing disagree')
        fine = ReactionOwners.from_material(material, fine_layout, target)
        ordinary = fine.mobile
        eligibility = ordinary.native_masks()
        sizes = np.bincount(route.owners, minlength=route.count)
        eligible_count = route.sum_nodes(eligibility.astype(int))
        if np.any((eligible_count != 0) & (eligible_count != sizes[:, None])):
            raise ValueError('One mobile reactor cannot mix different mineral permissions')
        order = np.argsort(route.owners, kind='stable')
        slots = np.empty(len(order), dtype=int)
        slots[order] = np.arange(len(order)) - (np.cumsum(sizes)-sizes)[route.owners[order]]
        width = int(sizes.max())
        classes = len(ordinary.ids)

        def pack(values):
            local = np.zeros((route.count, width, *values.shape[1:]), dtype=values.dtype)
            local[route.owners, slots] = values
            return local.reshape(route.count, width*classes, *values.shape[2:])

        fields = ('volume','initial_pore','initial_stock','fixed_stock','contact','stock')
        packed = {name:pack(getattr(ordinary,name)) for name in fields}
        for name in ('reactive','volume_phases','priority','weights'):
            packed[name] = np.tile(getattr(ordinary,name),(width,1))
        for name in ('exponents','k0'):
            packed[name] = np.tile(getattr(ordinary,name),width)
        mobile = replace(ordinary,ids=ordinary.ids*width,bounded=(),**packed)
        return cls(fine, route, slots, mobile)

    def stock(self):
        return np.concatenate((self.mobile.active_stock(), self.fine.film.active_stock()))

    def masks(self):
        return np.concatenate((self.mobile.native_masks(), self.fine.film.native_masks()))

    def limits(self, fine_layout):
        limits = self.fine.limits(fine_layout)
        if limits is None:
            return None
        ordinary, film = (limits.capacity[:fine_layout.n_mobile], limits.capacity[fine_layout.n_mobile:])
        if np.any(ordinary[:, limits.sites] > 0.):
            raise ValueError('Capacity-limited precipitation requires an individual wetted film')
        capacity = np.concatenate((self.route.sum_nodes(ordinary), film))
        return replace(limits, stock=self.stock()[:, limits.phases], capacity=capacity)

    def redistribute_stock(self, native_stock):
        """Apply native changes to their connected mobile sites and exact film cells."""
        mobile, film = replace(self.mobile), replace(self.fine.film)
        n = self.route.count
        mobile.apply(native_stock[:n])
        film.apply(native_stock[n:])
        layers = mobile.stock.reshape(n, -1, *self.fine.mobile.stock.shape[1:])
        restored = layers[self.route.owners, self.slots]
        restored[self.fine.cells] += film.stock
        return restored
