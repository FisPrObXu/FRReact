"""Sparse, CT-supported interfacial water with conservative mobile exchange."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from .class_material import MaterialState
from .class_precipitation import SharedBodyCapacity


def wall_area(labels, factor, spacing_zyx_m, target, walls):
    """Count voxel faces joining target pore to rock in the same chemical cell.

    Contacts crossing a coarse boundary do not assign that neighbour's mineral
    inventory to this reactor. No faces outside the ROI are counted.
    """
    labels = np.asarray(labels)
    spacing = np.asarray(spacing_zyx_m, dtype=float)
    walls = tuple(walls)
    if (labels.ndim != 3 or labels.dtype.kind not in 'iu' or type(factor) is not int or factor < 1
            or min(labels.shape) < factor or any(n % factor for n in labels.shape)
            or spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0.))
            or not walls or target in walls):
        raise ValueError('Wetted wall geometry needs a nested CT grid, physical spacing and separate target/rock labels')
    shape = tuple(n // factor for n in labels.shape)
    area = np.zeros(np.prod(shape), dtype=float)
    film = labels == target
    rock = np.isin(labels, walls)
    for axis in range(3):
        low = tuple(slice(None,-1) if d == axis else slice(None) for d in range(3))
        high = tuple(slice(1,None) if d == axis else slice(None) for d in range(3))
        adjacent = (film[low] & rock[high]) | (rock[low] & film[high])
        # One count per physical face, pooled into its owning coarse block.
        coarse_cuts = [slice(None)] * 3
        coarse_cuts[axis] = slice(factor-1,None,factor)
        adjacent[tuple(coarse_cuts)] = False
        positions = np.nonzero(adjacent)
        cells = np.ravel_multi_index(tuple(x//factor for x in positions),shape)
        area += np.bincount(cells,minlength=area.size) * np.prod(np.delete(spacing,axis))
    return area


@dataclass(frozen=True)
class Layout:
    """One mobile row per chemical cell; append a row only for a wetted film."""

    cells: np.ndarray
    area_m2: np.ndarray
    volume_m3: np.ndarray
    exchange_m3_s: np.ndarray

    @classmethod
    def create(cls, water_m3, target_pore_m3, area_m2, *, thickness_m, diffusivity_m2_s,
               distance_m, max_water_fraction):
        water, pore, area = (np.asarray(x,dtype=float) for x in (water_m3,target_pore_m3,area_m2))
        parameters = np.array([thickness_m,diffusivity_m2_s,distance_m,max_water_fraction],float)
        if (water.ndim != 1 or not water.size or water.shape != pore.shape or water.shape != area.shape
                or not np.all(np.isfinite(water) & (water > 0.))
                or not np.all(np.isfinite(pore) & (pore >= 0.) & (pore <= water*(1.+2e-14)))
                or not np.all(np.isfinite(area) & (area >= 0.)) or not np.isfinite(parameters).all()
                or thickness_m <= 0. or diffusivity_m2_s < 0. or distance_m <= 0.
                or not 0. < max_water_fraction < 1.):
            raise ValueError('Invalid water, pore, wall area or film/exchange parameters')
        film = np.minimum(area * thickness_m, np.minimum(pore,water * max_water_fraction))
        cells = np.flatnonzero(film > 0.)
        active_area = film[cells] / thickness_m
        volume = np.r_[water-film,film[cells]]
        exchange = active_area * (diffusivity_m2_s/distance_m)
        if not np.isfinite(exchange).all():
            raise ValueError('Interfacial water exchange conductance overflows')
        return cls(cells,active_area,volume,exchange)

    @property
    def n_mobile(self):
        return self.volume_m3.size-self.cells.size

    @property
    def film_ids(self):
        return self.cells

    def expand(self, concentration):
        """Import a fully mixed parent while preserving each component inventory."""
        concentration = np.asarray(concentration,dtype=float)
        if concentration.ndim != 2 or len(concentration) != self.n_mobile or not np.isfinite(concentration).all():
            raise ValueError('Invalid parent water concentration axes')
        return np.concatenate((concentration,concentration[self.cells]),axis=0)

    def aggregate(self, extensive):
        """Accumulate local extensive quantities on the original chemical grid."""
        mobile, film = self.split(extensive)
        result = mobile.copy()
        result[self.cells] += film
        return result

    def split(self, values):
        values = np.asarray(values)
        if not values.ndim or len(values) != self.volume_m3.size:
            raise ValueError('Water data do not match the mobile and interfacial rows')
        return values[:self.n_mobile], values[self.n_mobile:]

    def graph(self, graph):
        """Preserve physical faces and add only symmetric local exchange edges."""
        water = self.aggregate(self.volume_m3)
        if (len(graph.water_m3) != self.n_mobile or
                not np.allclose(graph.water_m3,water,rtol=8*np.finfo(float).eps,atol=0.)):
            raise ValueError('Interfacial water must partition the registered transported liquid volume')
        ids = np.arange(self.n_mobile,self.volume_m3.size)
        active = self.exchange_m3_s > 0.
        edges = np.column_stack((self.cells[active],ids[active]))
        return SimpleNamespace(**(vars(graph) | dict(water_m3=self.volume_m3,
            diffusion_endpoints=np.concatenate((graph.diffusion_endpoints,edges)),
            diffusion_m3_s=np.concatenate((graph.diffusion_m3_s,self.exchange_m3_s[active])))))

    def reassign_inventory(self, extensive, new):
        """Advect inventory across a moving film boundary inside each coarse cell.

        Change of the film fraction entrains local donor water with its current
        composition. Uniform volume compression alone leaves inventories in
        their domains. The pressure solve supplies external water transfers.
        """
        if self.n_mobile != new.n_mobile:
            raise ValueError('Moving interfaces cannot change the coarse cell identity')
        mobile, film = self.split(extensive)
        if mobile.ndim != 2 or not np.isfinite(extensive).all():
            raise ValueError('Film remapping needs finite inventories by cell and component')
        before = np.zeros(self.n_mobile)
        after = np.zeros_like(before)
        before[self.cells] = self.volume_m3[self.n_mobile:] / self.aggregate(self.volume_m3)[self.cells]
        after[new.cells] = new.volume_m3[new.n_mobile:] / new.aggregate(new.volume_m3)[new.cells]
        film_by_cell = np.zeros_like(mobile)
        film_by_cell[self.cells] = film
        change = after - before
        entering = np.maximum(change,0.) / (1.-before)
        leaving = np.divide(np.maximum(-change,0.),before,out=np.zeros_like(change),where=before>0.)
        transfer = entering[:,None]*mobile - leaving[:,None]*film_by_cell
        return np.concatenate((mobile-transfer,(film_by_cell+transfer)[new.cells]),axis=0)

    def snapshot(self):
        return dict(interface_cells=self.cells,interface_area_m2=self.area_m2,
                    domain_water_volume_m3=self.volume_m3,interface_exchange_m3_s=self.exchange_m3_s)


@dataclass(frozen=True)
class SharedMobileLayout(Layout):
    """A fixed map from separately resolved films to mobile water reservoirs."""

    interface_ids: np.ndarray

    def __post_init__(self):
        if (self.cells.ndim != 1 or self.cells.dtype.kind not in 'iu' or self.n_mobile <= 0
                or self.interface_ids.shape != self.cells.shape or self.interface_ids.dtype.kind not in 'iu'
                or np.any(self.interface_ids < 0) or len(np.unique(self.interface_ids)) != len(self.interface_ids)
                or self.cells.shape != self.area_m2.shape or self.cells.shape != self.exchange_m3_s.shape
                or np.any((self.cells < 0) | (self.cells >= self.n_mobile))
                or not np.all(np.isfinite(self.area_m2) & (self.area_m2 > 0.))
                or not np.all(np.isfinite(self.volume_m3) & (self.volume_m3 > 0.))
                or not np.all(np.isfinite(self.exchange_m3_s) & (self.exchange_m3_s >= 0.))):
            raise ValueError('Invalid shared-mobile water layout')

    @property
    def film_ids(self):
        return self.interface_ids

    def aggregate(self, extensive):
        mobile, film = self.split(extensive)
        result = mobile.copy()
        np.add.at(result,self.cells,film)
        return result

    def reassign_inventory(self, extensive, new):
        raise ValueError('Shared-mobile film volume changes must use the solvent storage closure')

    def snapshot(self):
        return super().snapshot() | dict(interface_ids=self.interface_ids)


@dataclass(frozen=True)
class ReactionOwners:
    """Independent native assemblages sharing one finite class-material ledger."""

    mobile: MaterialState
    film: MaterialState
    cells: np.ndarray

    @classmethod
    def from_material(cls, material, layout, target):
        if isinstance(layout,SharedMobileLayout):
            raise ValueError('Shared-mobile films need explicit, separately bounded mineral owners')
        if len(material.volume) != layout.n_mobile:
            raise ValueError('Class material and interfacial water use different chemical grids')
        group = material.ids.index(str(target))
        owner = np.zeros(material.volume.shape,dtype=bool)
        owner[layout.cells,group] = True

        def project(material, rows, keep, *, mobile):
            def mask(values):
                valid = keep[:,:,None] if values.ndim == 3 else keep
                return np.where(valid,values[rows],0.)

            contact = mask(material.contact)
            if mobile:
                # Unsupported targets can hold old stock, but all new growth
                # in this class requires the existing interfacial-water region.
                contact[:,group] = 0.
            return replace(material,volume=mask(material.volume),initial_pore=mask(material.initial_pore),
                           initial_stock=mask(material.initial_stock),fixed_stock=mask(material.fixed_stock),
                           stock=mask(material.stock),contact=contact)

        return cls(project(material,slice(None),~owner,mobile=True),
                   project(material,layout.cells,owner[layout.cells],mobile=False),layout.cells)

    def stock(self):
        return np.concatenate((self.mobile.active_stock(),self.film.active_stock()))

    def masks(self):
        return np.concatenate((self.mobile.native_masks(),self.film.native_masks()))

    def limits(self, layout):
        mobile, film = layout.split(layout.volume_m3)
        ordinary = self.mobile.precipitation_limits(mobile)
        targeted = self.film.precipitation_limits(film)
        return None if ordinary is None else replace(ordinary,
            stock=self.stock()[:,ordinary.phases],capacity=np.concatenate((ordinary.capacity,targeted.capacity)))

    def shared_body_capacity(self):
        """Build the actual Class 2/3 support and the flexible Class 1 support."""
        material = self.mobile
        body_ids = tuple(str(x) for x in getattr(material, 'body_ids', ('2','3')))
        body = np.isin(material.ids, body_ids)
        configured = material.weights > 0.
        if (not body_ids or body.sum() != len(body_ids) or len(configured[body]) < 1
                or not np.all(configured[body] == configured[body][0])
                or not material.volume_phases[body].all()):
            raise ValueError('Class 2/3 shared capacity requires the registered common wetted body support')
        allowed = configured[None,:,:] & (material.contact > 0.)[:,:,None]
        wetted = allowed.any(axis=2)
        if np.any(wetted[:,~body].sum(axis=1) > 1):
            raise ValueError('The shared body capacity has non-nested precipitation sites')
        mobile = allowed.any(axis=1)
        eligible_body = allowed[:,body].any(axis=1)
        exclusive = eligible_body & ~allowed[:,~body].any(axis=1)
        # No redundant multiplier when all precipitates have the same sites.
        body_constraint = exclusive.any(axis=1) & np.any(exclusive != mobile, axis=1)
        enabled = eligible_body.any(axis=1)
        phase_masks = np.stack((mobile & enabled[:,None], exclusive & body_constraint[:,None]),axis=1)
        site_masks = np.stack((wetted, wetted & body),axis=1)
        free = np.minimum(material.usable_pore(),material.usable_pore(selected=False))
        volume = (material.stock-material.fixed_stock)*material.vm
        accessible = np.einsum('ncg,ngp->ncp',site_masks,volume)
        available = np.einsum('ncg,ng->nc',site_masks,free)

        def pad_film(values):
            return np.pad(values, [(0,len(self.cells))] + [(0,0)]*(values.ndim-1))

        return SharedBodyCapacity(self.stock(), pad_film(accessible), pad_film(available),
                                  pad_film(phase_masks), material.vm)

    def redistribute_stock(self, native_stock, *, delta=None):
        """Apply each domain's return within its own class capacity before joining."""
        n = len(self.mobile.volume)
        mobile, film = replace(self.mobile), replace(self.film)
        mobile.apply(native_stock[:n], delta=None if delta is None else delta[:n])
        film.apply(native_stock[n:], delta=None if delta is None else delta[n:])
        result = mobile.stock.copy()
        result[self.cells] += film.stock
        return result
