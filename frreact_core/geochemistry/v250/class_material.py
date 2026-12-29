"""Finite solid inventories within one connected aqueous reactor per nested CT block."""
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from .class_precipitation import Limits

SCHEMA = 'frreact.class-material/1'
STATES = ('retained_rock', 'existing_pore', 'partial_removal', 'complete_removal')


def resolved_volume(residual, reference):
    """Resolve closure at the scale of the operands, never of the residual.

    Retain signed differences beyond the numerical band for rejection by
    the caller. There is no absolute volume floor or transfer of mass.
    """
    scale = np.asarray(reference)
    if not np.all(np.isfinite(scale) & (scale >= 0.)):
        raise ValueError('Invalid volume reference')
    return np.where(np.abs(residual) <= 96*np.finfo(float).eps*scale, 0., residual)


def _subnormal_remainder(stock, target):
    """Proportional dissolution in units of the smallest binary64 amount.

    Below the normal range even a one-unit rounding discrepancy can exceed
    the (underflowed) relative tolerance. Allocate remaining integer units
    by largest remainder without introducing a new site or changing mass.
    """
    unit=np.finfo(float).smallest_subnormal
    counts=[int(v/unit) for v in stock]
    total=sum(counts)
    wanted=int(target/unit)
    if not 0<=wanted<=total or not total or min(counts)<0:
        raise ValueError('Invalid depleted inventory')
    shares,remainders=zip(*(divmod(n*wanted,total) for n in counts))
    units=list(shares)
    for j in sorted(range(len(units)),key=remainders.__getitem__,reverse=True)[:wanted-sum(units)]:
        units[j]+=1
    return np.asarray(units,dtype=float)*unit


def fraction(value):
    if type(value) not in (int, float) or not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('体积分数须为 0 至 1 的有限数')
    return float(value)


def porosities(row):
    """Conditional removal replaces a fraction of the initial solid by pore volume."""
    model = row.get('material')
    initial = (row['phi'], row.get('storage_phi', row['phi']))
    if model is None:
        return initial
    initial = tuple(fraction(v) for v in initial)
    mode = model['initial_state']
    if mode not in STATES:
        raise ValueError('未知类别初态')
    removed = fraction(model['removed_fraction'])
    if ((mode in ('existing_pore', 'complete_removal') and removed != (mode == 'complete_removal'))
            or (mode == 'partial_removal' and not 0 < removed < 1)
            or (mode == 'retained_rock' and removed != 0)):
        raise ValueError('去充填比例与初态类型不一致')
    if mode == 'existing_pore' and initial != (1., 1.):
        raise ValueError('原有孔隙类别须声明初始孔隙率和储量孔隙率均为 1')
    return tuple(v + (1 - v)*removed for v in initial)


def validate(config, basis):
    rules = config.get('class_model')
    classes = config['classes']
    if rules is None:
        if any('material' in r for r in classes.values()):
            raise ValueError('逐类材料参数缺少模型版本')
        return
    if (rules.get('schema') != SCHEMA or rules.get('hydraulics') not in ('evolving', 'fixed_faces')
            or rules.get('chemistry') not in ('reactive', 'frozen')):
        raise ValueError('请选择已登记的类别模型及化学、水力模式')
    active = set(config['chemistry']['equilibrium_phases']) | set(config['chemistry'].get('kinetic_phases',{}))
    for row in classes.values():
        m = row['material']
        if not isinstance(m['name'], str) or not m['name'].strip() or type(m['accessible']) is not bool:
            raise ValueError('填写类别名称并声明矿物与反应水的接触资格')
        porosities(row)
        for key in ('reactive_phases', 'volume_phases'):
            values = m[key]
            if not isinstance(values, list) or len(values) != len(set(values)) or set(values)-basis.keys():
                raise ValueError('类别矿相清单含未登记或重复的矿相')
        e = m.get('permeability_exponent')
        if e is not None and (type(e) not in (int,float) or not np.isfinite(e) or e <= 0):
            raise ValueError('启用水力反馈时，孔隙率指数须为正有限数')
        if e is not None and porosities(row)[1] <= 0:
            raise ValueError('幂律更新需要正的参考储量孔隙率')
    rules_by_phase = rules['precipitation']
    if not isinstance(rules_by_phase,dict) or set(rules_by_phase)-active:
        raise ValueError('沉淀分配仅用于参与计算的矿相')
    for phase, targets in rules_by_phase.items():
        if not isinstance(targets,dict) or set(targets)-classes.keys():
            raise ValueError('沉淀目标须为本项目的类别')
        for cid, rule in targets.items():
            material = classes[cid]['material']
            if (not material['accessible'] or phase not in material['reactive_phases']
                    or type(rule['priority']) is not int or rule['priority'] < 0
                    or type(rule['weight']) not in (float,int)
                    or not np.isfinite(rule['weight']) or rule['weight'] <= 0):
                raise ValueError('沉淀区域须可接触且可反应，优先级非负，权重为正有限数')
    bounded = rules.get('capacity_limited_precipitation', {})
    if not isinstance(bounded, dict) or set(bounded) - set(config['chemistry']['equilibrium_phases']):
        raise ValueError('容量限制仅用于已配置的平衡矿相')
    for phase, nucleation in bounded.items():
        targets = rules_by_phase.get(phase, {})
        if (nucleation != 'wetted_target' or len(targets) != 1 or
                phase not in classes[next(iter(targets))]['material']['volume_phases'] or
                phase in config['chemistry'].get('dissolve_only_phases', ())):
            raise ValueError('容量限制需要一个启用体积反馈的成核类别和可沉淀矿相')


def restrict_precipitation(config, basis, targets):
    """Allow a branch to remove existing destinations without changing its initial deck."""
    model = config['class_model']
    precipitation = model['precipitation']
    if not isinstance(targets, dict) or not targets or model['chemistry'] != 'reactive':
        raise ValueError('局部沉淀分支须声明已有的反应矿相和目标类别')
    for phase, target in targets.items():
        if not isinstance(target, str) or target not in precipitation.get(phase, {}):
            raise ValueError('局部沉淀分支只能收窄已有沉淀去向')
    rules = precipitation | {phase: {target: precipitation[phase][target]} for phase, target in targets.items()}
    limited = model.get('capacity_limited_precipitation', {}) | {phase: 'wetted_target' for phase in targets}
    result = config | {'class_model': model | {'precipitation': rules, 'capacity_limited_precipitation': limited}}
    validate(result, basis)
    return result


def checkpoint_ids(ids):
    """Keep the original signed NPZ representation whenever all identifiers fit."""
    dtype = np.uint64 if any(int(code) > 2**63-1 for code in ids) else np.int64
    return np.array(ids, dtype=dtype)


def _group_volumes(source):
    ids = np.asarray(source['class_ids'])
    return tuple(str(int(i)) for i in ids), np.asarray(source['by_class_m3']).reshape(len(ids), -1).T


def contact_volumes(raw, rows, ids, factor, voxel_m3):
    """Count wetted voxels and their face-neighbour wall voxels inside each block."""
    wet_ids=np.array([int(i) for i,r in rows.items() if porosities(r)[1]>0], dtype=raw.dtype)
    wet=np.isin(raw,wet_ids)
    exposed=wet.copy()
    if not np.all(wet):
        for axis in range(3):
            w=np.moveaxis(wet,axis,0)
            e=np.moveaxis(exposed,axis,0)
            for start in range(0,len(w),factor):
                end=start+factor
                e[start:end-1]|=w[start+1:end]
                e[start+1:end]|=w[start:end-1]
    z,y,x=(n//factor for n in raw.shape)
    def volume(cid):
        selected=(raw==int(cid)) & exposed
        return selected.reshape(z,factor,y,factor,x,factor).sum(axis=(1,3,5))*voxel_m3
    return np.stack([volume(i) for i in ids])


def _fit_competing_phases(demand, free, pore, volume_phases, priority, weights):
    """Fit simultaneous solid volumes at one cell when sequential filling runs out of sites.

    Variables are fractions of each mineral's demand. First minimize volume sent
    to lower-priority sites, then minimize deviations from capacity-weighted shares.
    Equality constraints require the entire amount of each mineral.
    """
    import warnings
    from scipy.optimize import OptimizeWarning, linprog

    def fit(objective, **constraints):
        # HiGHS owns a separate thread pool even with OpenMP/BLAS set to one.
        # SciPy forwards the native thread option and reports it as unrecognised.
        options = dict(threads=1, primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r"Unrecognized options detected: .*'threads'.*",
                                    category=OptimizeWarning)
            return linprog(objective, method='highs-ds', options=options, **constraints)

    capacity = np.maximum(0., np.where(volume_phases, np.minimum(free, pore)[:, None], free[:, None]))
    group, phase = np.nonzero((demand > 0) & (priority >= 0) & (capacity > 0))
    minerals = np.flatnonzero(demand > 0)
    if not minerals.size or not set(minerals).issubset(phase):
        raise ValueError('反应矿相没有本格可用沉淀空间')
    n = len(group)
    conservation = (minerals[:, None] == phase).astype(float)
    site = np.unique(group)[:, None] == group
    amounts = demand[phase]
    occupied = np.concatenate([site * amounts, site * amounts * volume_phases[group, phase]])
    limits = np.concatenate([free[np.unique(group)], pore[np.unique(group)]])
    # Both physical capacity and the modelled pore volume must fit. Remove
    # unused constraints and express each row in local dimensionless units.
    used = occupied.any(axis=1)
    occupied = occupied[used] / limits[used, None]
    bounds = np.minimum(1., capacity[group, phase] / amounts)
    targets = np.zeros(n)
    cost = np.zeros(n)
    for j in minerals:
        edge = phase == j
        tiers = priority[group[edge], j]
        cost[edge] = np.searchsorted(np.unique(tiers), tiers) * demand[j] / demand.sum()
        for tier in np.unique(tiers):
            tier_edges = edge & (priority[group, phase] == tier)
            local_weights = weights[group[tier_edges], j]
            share = capacity[group[tier_edges], j] * (local_weights / local_weights.max())
            targets[tier_edges] = share / share.sum()
    bounds = list(zip(np.zeros(n), bounds, strict=True))
    first = fit(cost, A_ub=occupied, b_ub=np.ones(len(occupied)),
                A_eq=conservation, b_eq=np.ones(len(minerals)), bounds=bounds)
    if not first.success:
        raise ValueError('同时生成的矿物超出本格许可容量')
    # Secondary objective on the same optimal priority face. The absolute
    # deviation variables measure departure from the separate per-tier targets.
    eye = np.eye(n)
    constraints = np.block([[occupied, np.zeros_like(occupied)], [eye, -eye], [-eye, -eye]])
    eq = np.column_stack([conservation, np.zeros_like(conservation)])
    values = np.ones(len(minerals))
    if cost.any():
        eq = np.vstack([eq, np.r_[cost, np.zeros(n)]])
        values = np.r_[values, first.fun]
    fitted = fit(np.r_[np.zeros(n), np.ones(n)], A_ub=constraints,
                 b_ub=np.r_[np.ones(len(occupied)), targets, -targets],
                 A_eq=eq, b_eq=values, bounds=bounds + [(0, None)] * n)
    if fitted.success:
        fractions = fitted.x[:n]
    else:
        extra_edges = n - len(minerals)
        unique = extra_edges == 0
        if extra_edges == 1:
            # One flexible phase leaves one degree of freedom. Its distinct
            # destination costs fix that degree at the first priority optimum.
            flexible = np.bincount(phase, minlength=len(demand)) == 2
            unique = np.ptp(cost[flexible[phase]]) > 0.
        if not unique:
            raise ValueError('本格矿相分配未能同时满足库存和类别优先级')
        fractions = first.x
    allocation = np.zeros_like(weights)
    allocation[group, phase] = fractions * amounts
    return allocation


@dataclass
class MaterialState:
    ids: tuple
    phases: tuple
    volume: np.ndarray
    vm: np.ndarray
    initial_pore: np.ndarray
    initial_stock: np.ndarray
    fixed_stock: np.ndarray
    contact: np.ndarray
    reactive: np.ndarray
    volume_phases: np.ndarray
    priority: np.ndarray
    weights: np.ndarray
    bounded: tuple
    exponents: np.ndarray
    k0: np.ndarray
    stock: np.ndarray
    body_ids: tuple = ('2', '3')

    @classmethod
    def create(cls, source, config, basis):
        ids, volume = _group_volumes(source)
        phases = tuple(basis)
        vm = np.array(list(basis.values()))*1e-6
        rows = [config['classes'][i] for i in ids]
        mats = [row['material'] for row in rows]
        phi = np.array([porosities(row)[1] for row in rows])
        recipe = np.array([[row['solid_volume_fractions'].get(p,0.) for p in phases] for row in rows])
        pore = volume * phi
        initial = (volume-pore)[:,:,None] * recipe / vm
        if not np.allclose(initial.sum(axis=1), source['stock_mol'], rtol=3e-12, atol=0):
            raise ValueError('逐类矿物库存与化学格总库存不一致')
        reactive = np.array([[m['accessible'] and p in m['reactive_phases'] for p in phases] for m in mats])
        contact=np.asarray(source['class_contact_m3']).reshape(len(ids),-1).T
        share=np.divide(contact,volume,out=np.zeros_like(volume),where=volume>0)
        if np.any((share<0)|(share>1+2e-14)):
            raise ValueError('接触水相的类别体积超出 CT 占有体积')
        fixed=initial*(1-np.minimum(share,1)[:,:,None]*reactive)
        volume_phases = np.array([[p in m['volume_phases'] for p in phases] for m in mats])
        priority = np.full(reactive.shape,-1,np.int64)
        weights = np.zeros(reactive.shape)
        for phase, targets in config['class_model']['precipitation'].items():
            j = phases.index(phase)
            for cid, rule in targets.items():
                g = ids.index(cid)
                priority[g,j], weights[g,j] = rule['priority'], rule['weight']
        rules = config['class_model']
        bounded = tuple((phases.index(phase), ids.index(next(iter(rules['precipitation'][phase]))))
                        for phase in rules.get('capacity_limited_precipitation', {}))
        return cls(ids,phases,volume,vm,pore,initial,fixed,contact,reactive,volume_phases,priority,weights,bounded,
                   np.array([m.get('permeability_exponent') or 0. for m in mats]),
                   np.array([r['K_m2'] for r in rows]),initial.copy())

    def active_stock(self):
        return (self.stock-self.fixed_stock).sum(axis=1)

    def native_masks(self):
        # Cells without a target can still consume an existing finite accessible stock.
        return (self.contact > 0).astype(float) @ (self.weights > 0) > 0

    def precipitation_limits(self, water):
        if not self.bounded:
            return None
        phases, sites = zip(*self.bounded, strict=True)
        free = np.minimum(self.pore(), self.pore(selected=False))
        # In the existing saturated class model, an open target with CT
        # contact can contain local water even without an advective face.
        available = np.where((self.contact > 0.) & (water[:, None] > 0.) &
                             (free > 96 * np.finfo(float).eps * self.volume), free, 0.)
        return Limits(phases, sites, self.vm[list(phases)], available, self.active_stock()[:, phases])

    def pore(self, stock=None, selected=True):
        """Signed class ledger used by conservation checks and restart."""
        change = (self.stock if stock is None else stock) - self.initial_stock
        weights = self.volume_phases*self.vm if selected else np.broadcast_to(self.vm, self.volume_phases.shape)
        return self.initial_pore - np.einsum('cgm,gm->cg',change,weights)

    def usable_pore(self, selected=True):
        pore = resolved_volume(self.pore(selected=selected),self.volume)
        if np.any(pore < 0.):
            raise ValueError('类别孔容为负，不能计算导流能力')
        return pore

    def permeability(self):
        ratio = np.divide(self.usable_pore(),self.initial_pore,out=np.ones_like(self.initial_pore),
                          where=self.initial_pore>0)
        return self.k0 * ratio**self.exponents

    def apply(self, native_stock, *, timing=None, delta=None):
        """Allocate within a cell, releasing dissolved solid volume before precipitation.

        No accepted state changes until the entire native return fits its local sites.
        """
        started=perf_counter()
        old = self.active_stock()
        if native_stock.shape != old.shape or np.any(~np.isfinite(native_stock) | (native_stock<0)):
            raise ValueError('原生反应返回无效库存')
        direct = delta is not None
        if not direct:
            delta = native_stock-old
        elif (delta.shape!=old.shape or not np.isfinite(delta).all() or np.any(delta < -old)
              or not np.array_equal(old+delta,native_stock)):
            raise ValueError('Inconsistent domain reaction extent')
        # Use the native amount left after dissolution. Subtracting a nearly
        # unit dissolved fraction loses precision in a depleted phase's stock.
        fraction_left = np.divide(np.minimum(native_stock,old),old,out=np.ones_like(old),where=old>0)
        candidate = self.fixed_stock+(self.stock-self.fixed_stock)*fraction_left[:,None,:]
        subnormal=(old<np.finfo(float).tiny)&(native_stock<old)&(native_stock>0.)
        for c,j in zip(*np.nonzero(subnormal)):
            fixed=self.fixed_stock[c,:,j]
            # Preserve the exact allocation of all previously valid restarts.
            error=(candidate[c,:,j]-fixed).sum()-native_stock[c,j]
            if abs(error)<=96*np.finfo(float).eps*old[c,j]:
                continue
            candidate[c,:,j]=fixed+_subnormal_remainder(self.stock[c,:,j]-fixed,native_stock[c,j])
        # Both real free solid capacity and the selected feedback pore must stay physical.
        remaining = self.pore(candidate,selected=False)
        geometry = self.pore(candidate)
        if direct:
            # Re-evaluating the pore of a large, almost unchanged inventory
            # loses the very release that can make another phase grow.
            loss = np.divide(np.maximum(-delta,0.),old,out=np.zeros_like(old),where=old>0)
            released = (self.stock-self.fixed_stock)*self.vm*loss[:,None,:]
            remaining = np.maximum(0.,self.pore(selected=False))+released.sum(axis=2)
            geometry = np.maximum(0.,self.pore())+(released*self.volume_phases).sum(axis=2)
            base_free,base_geo = remaining.copy(),geometry.copy()
        for j in range(len(self.phases)):
            demand = np.maximum(delta[:,j],0) * self.vm[j]
            if not demand.any():
                continue
            for tier in sorted(set(self.priority[:,j]) - {-1}):
                eligible = self.priority[:,j] == tier
                # Proportional to accessible free space times user weight, with redistribution
                # when high-weight sites fill. Each iteration saturates a site or finishes.
                for _ in range(int(eligible.sum())+1):
                    capacity = np.maximum(0,np.where(self.volume_phases[:,j],
                                             np.minimum(geometry,remaining),remaining)) * eligible
                    capacity *= self.contact>0
                    tier_weights = self.weights[:,j] * eligible
                    weights = capacity * (tier_weights / tier_weights.max())
                    total = weights.sum(axis=1)
                    served = np.minimum(demand,capacity.sum(axis=1))
                    shares = np.divide(weights,total[:,None],out=np.zeros_like(weights),where=total[:,None]>0)
                    proposed = served[:,None]*shares
                    put = np.minimum(capacity,proposed)
                    candidate[:,:,j] += put/self.vm[j]
                    remaining -= put
                    geometry -= put*self.volume_phases[:,j]
                    # A feasible proportional split finishes the tier for that cell.
                    # Only unfilled positive demand can reach another site.
                    finished = (total>0) & (served==demand) & (proposed<=capacity).all(axis=1)
                    demand = np.where(finished,0.,np.maximum(0.,demand-put.sum(axis=1)))
                    if not np.any((demand>0) & (total>0)):
                        break
            # Local floating point closure is checked in moles below.
        cell_error = (candidate-self.fixed_stock).sum(axis=1)-native_stock
        roundoff = 96*np.finfo(float).eps
        tolerance = roundoff*np.maximum(old,native_stock)
        difficult=np.flatnonzero((np.abs(cell_error)>tolerance).any(axis=1))
        fit_start=perf_counter()
        phases=np.zeros(len(self.phases),dtype=int) if timing is not None else None
        for c in difficult:
            base = self.fixed_stock[c]+(self.stock[c]-self.fixed_stock[c])*fraction_left[c]
            # Dissolving phases receive no subsequent precipitation.
            base[:,subnormal[c]]=candidate[c][:,subnormal[c]]
            change = (base-self.initial_stock[c])*self.vm
            free = self.initial_pore[c]-change.sum(axis=1)
            geo = self.initial_pore[c]-(change*self.volume_phases).sum(axis=1)
            if direct:
                free,geo = base_free[c],base_geo[c]
            demand = np.maximum(delta[c],0)*self.vm
            if phases is not None:
                phases+=demand>0
            try:
                filled = _fit_competing_phases(demand,np.where(self.contact[c]>0,free,0.),geo,
                                               self.volume_phases,self.priority,self.weights)
            except ValueError as exc:
                raise ValueError(f'化学格 {c} 的矿相分配失败，整步未提交：{exc}') from exc
            candidate[c] = base + filled/self.vm
            error = (candidate[c]-self.fixed_stock[c]).sum(axis=0)-native_stock[c]
            if np.any(np.abs(error)>tolerance[c]):
                raise ValueError(f'化学格 {c} 的原生矿物变化与逐类分配不一致，整步未提交')
        fit_s=perf_counter()-fit_start
        for pore in (self.pore(candidate),self.pore(candidate,selected=False)):
            if np.any((pore < -roundoff*self.volume) | (pore > self.volume*(1+roundoff))):
                raise ValueError('类别孔容超出占有体积，整步未提交')
        if np.any(candidate < 0):
            cell,group,phase=np.argwhere(candidate<0)[0]
            raise ValueError(f'化学格 {cell} 类别 {self.ids[group]} 的 {self.phases[phase]} 库存'
                             f'为 {candidate[cell,group,phase]:.17g} mol，整步未提交')
        self.stock = candidate
        if timing is not None:
            timing.update(cells=len(old),fallback_cells=len(difficult),linear_programs=2*len(difficult),
                          fallback_s=fit_s,wall_s=perf_counter()-started,
                          competing_phases={m:int(n) for m,n in zip(self.phases,phases,strict=True) if n})

    def snapshot(self):
        actual = self.pore(selected=False)
        modeled = self.pore()
        return dict(class_ids=checkpoint_ids(self.ids),class_stock_mol=self.stock,
                    class_volume_m3=self.volume,class_pore_m3=modeled,class_free_capacity_m3=actual,
                    class_contact_m3=self.contact,class_fixed_stock_mol=self.fixed_stock,
                    class_fixed_geometry_difference_m3=modeled-actual,class_K_m2=self.permeability(),
                    class_reactive_mask=self.reactive,class_volume_mask=self.volume_phases,
                    class_initial_stock_mol=self.initial_stock,class_initial_pore_m3=self.initial_pore)

    def restore(self, data, total):
        restored = data['class_stock_mol']
        if (tuple(map(str,data['class_ids']))!=self.ids or restored.shape!=self.stock.shape
                or np.any(~np.isfinite(restored)|(restored<self.fixed_stock))
                or not np.allclose(restored.sum(axis=1),total,rtol=3e-12,atol=0)):
            raise ValueError('检查点类别、库存或模型身份不一致')
        candidate = replace(self,stock=restored)
        for k in (True,False):
            pore = candidate.pore(selected=k)
            eps = 96*np.finfo(float).eps*self.volume
            if np.any((pore < -eps) | (pore > self.volume+eps)):
                raise ValueError('检查点类别孔容超出物理范围')
        for key,value in candidate.snapshot().items():
            if not np.array_equal(data[key],value):
                raise ValueError('类别状态读回不一致 '+key)
        self.stock = restored.copy()
