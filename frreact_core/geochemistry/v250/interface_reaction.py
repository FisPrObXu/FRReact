"""Conservative local implicit correction for reaction-driven interface exchange."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np


class ExchangeConvergenceError(ValueError):
    """A trial did not satisfy the finite-rate exchange law."""

    def __init__(self, diagnostics, *, best_transfer_mol=None, best_pair_defect=None):
        self.diagnostics = diagnostics
        self.best_transfer_mol = best_transfer_mol
        self.best_pair_defect = best_pair_defect
        super().__init__(f'Interface reaction balance did not converge in {diagnostics["evaluations"]} '
                         f'native evaluations (scaled defect {diagnostics["scaled_defect"]:.3g})')


def _accelerated(history_x, history_f):
    """Independent small Anderson systems for the reactor pairs."""
    current = history_x[-1]+history_f[-1]
    if len(history_x) == 1:
        return current
    x = np.diff(np.stack(history_x,axis=2),axis=2)
    f = np.diff(np.stack(history_f,axis=2),axis=2)
    normal = f.transpose(0,2,1) @ f
    diagonal = np.diagonal(normal,axis1=1,axis2=2).max(axis=1)
    normal += np.eye(f.shape[-1])[None,:,:] * (1e-10*diagonal+1e-32)[:,None,None]
    rhs = (f.transpose(0,2,1) @ history_f[-1][:,:,None])
    weights = np.linalg.solve(normal,rhs)
    return current-((x+f) @ weights)[:,:,0]


def _element_basis(values, basis, direction):
    if basis is None:
        return values
    water, hydrogen, oxygen = basis
    transformed = values.copy()
    transformed[:,hydrogen] += direction*2.*values[:,water]
    transformed[:,oxygen] += direction*values[:,water]
    return transformed


@dataclass(frozen=True)
class EquilibriumSources:
    """Finite reversible minerals available to represent a trial feed."""

    stock_mol: np.ndarray
    atoms: np.ndarray
    reversible: np.ndarray

    def available(self):
        return np.where(self.reversible, self.stock_mol, 0.)

    def feed(self, aqueous, available):
        """Repartition a trial's unchanged total inventory between water and minerals."""
        pending = aqueous.copy()
        withdrawn = np.zeros_like(available)
        for phase, atoms in enumerate(self.atoms):
            used = atoms > 0.
            if not np.any(used) or not np.any(available[:, phase] > 0.):
                continue
            need = np.maximum(-pending[:, used] / atoms[used], 0.).max(axis=1)
            withdrawn[:, phase] = np.minimum(need, available[:, phase])
            pending += withdrawn[:, phase, None] * atoms
        return pending, withdrawn


def _buffered_transfer(x, update, scale, stiffness, lower, upper, sources, stock, cells, n_mobile, stalled):
    """Propose redistribution of a phase buffering both waters.

    Along a shared saturated phase's stoichiometry, moving material within
    the present stocks can change the solid amounts with little change in
    concentration. The rate-law residual still changes by the transfer
    itself. The proposal is evaluated by the native solver like any trial.
    """
    available = np.asarray(stock,dtype=float)
    if available.shape != sources.stock_mol.shape or not np.all(np.isfinite(available) & (available >= 0.)):
        raise ValueError('Invalid equilibrium stocks for an interface correction')
    mobile, film = available[cells], available[n_mobile:]
    buffered = ((mobile > 0.) & (film > 0.) & sources.reversible[cells] & sources.reversible[n_mobile:])
    rows = np.flatnonzero(stalled & buffered.any(axis=1))
    proposals = x.copy()
    for row in rows:
        phases = np.flatnonzero(buffered[row])
        directions = sources.atoms[phases]/scale[row]
        slopes = directions/(1.+stiffness[row,0])
        norm = np.einsum('ij,ij->i',slopes,slopes)
        projection = slopes@update[row]
        amount = np.divide(projection,norm,out=np.zeros_like(norm),where=norm>0.)
        amount = np.clip(amount,-film[row,phases],mobile[row,phases])
        changes = amount[:,None]*directions
        bound = np.where(changes>0.,upper[row]-x[row],x[row]-lower[row])
        step = np.divide(bound,np.abs(changes),out=np.ones_like(changes),where=changes!=0.)
        amount *= np.clip(step.min(axis=1),0.,1.)
        benefit = amount*(2.*projection-amount*norm)
        best = int(np.argmax(benefit))
        if benefit[best] > 0.:
            proposals[row] += amount[best]*directions[best]
    changed = np.any(proposals != x,axis=1)
    return proposals,changed


def _secant_coordinate(x, update, rows, lower, upper, residual_at):
    """Estimate the dominant component's slope close to the current trial."""
    if not len(rows):
        return 0
    columns = np.argmax(np.abs(update[rows]),axis=1)
    old = x[rows,columns]
    residual = update[rows,columns]
    norm = np.max(np.abs(update[rows]),axis=1)
    low,high = lower[rows,columns],upper[rows,columns]
    smallest = 16.*np.finfo(float).eps*np.maximum(1.,np.abs(old))
    shift = np.sign(residual)*np.clip(norm,smallest,2e-3)
    sample = np.clip(old+shift,low,high)
    blocked = sample==old
    sample[blocked] = np.clip(old[blocked]-shift[blocked],low[blocked],high[blocked])
    trial = x.copy()
    trial[rows,columns] = sample
    sampled = residual_at(trial)[rows]
    value = sampled[np.arange(len(rows)),columns]
    slope = np.divide(value-residual,sample-old,out=np.zeros_like(old),where=sample!=old)
    correct = np.divide(-residual,slope,out=np.zeros_like(old),where=slope<0.)
    offsets = np.clip(correct,-.02,.02)
    accepted = np.zeros(len(rows),dtype=bool)
    for factor in (1.,.5,.25):
        candidates = np.clip(old+factor*offsets,low,high)
        active = candidates!=old
        if not active.any():
            break
        trial = x.copy()
        trial[rows[active],columns[active]] = candidates[active]
        values = residual_at(trial)[rows]
        better = active & (np.max(np.abs(values),axis=1)<norm)
        accepted |= better
        x[rows[better],columns[better]] = candidates[better]
        update[rows[better]] = values[better]
        offsets[better] = 0.
    better = ~accepted & (np.max(np.abs(sampled),axis=1)<norm)
    x[rows[better],columns[better]] = sample[better]
    update[rows[better]] = sampled[better]
    return int(np.count_nonzero(accepted | better))


def _newton_transfer(x, update, lower, upper, scale, stiffness, water_basis, residual_at, tolerance, sweeps,
                     *, secant_rescue=False):
    """Use bounded local Jacobians after the fixed-point iteration stalls."""
    x, update = x.copy(), update.copy()
    builds = 0
    solvent_updates = 0
    secant_updates = 0
    for sweep in range(sweeps):
        norms = np.max(np.abs(update),axis=1)
        if water_basis is not None:
            water,h,o = water_basis
            # At fixed exchanged elemental H and O, the native equilibrium
            # can leave returned water unchanged as the trial water varies.
            # In this limit the normalized rate residual has slope -1/(1+s).
            rows = np.flatnonzero((norms>tolerance) & (stiffness[:,0]>1.)
                                  & (np.abs(update[:,water])>=.5*norms))
            if len(rows):
                candidate = x.copy()
                shift = (1.+stiffness[rows,0])*update[rows,water]
                candidate[rows,water] = np.clip(x[rows,water]+shift,lower[rows,water],upper[rows,water])
                trial = residual_at(candidate)[rows]
                improved = np.max(np.abs(trial),axis=1)<norms[rows]
                accepted = rows[improved]
                x[accepted],update[accepted] = candidate[accepted],trial[improved]
                solvent_updates += len(accepted)
                norms = np.max(np.abs(update),axis=1)
        active = np.flatnonzero(norms>tolerance)
        if not len(active):
            break
        builds += 1
        current = x[active]
        residual = update[active]
        low, high = lower[active], upper[active]
        directions = np.broadcast_to(np.eye(x.shape[1]), (len(active),x.shape[1],x.shape[1])).copy()
        if water_basis is not None:
            directions[:,h,water] = 2.*scale[active,water]/scale[active,h]
            directions[:,o,water] = scale[active,water]/scale[active,o]
        jacobian = np.zeros_like(directions)
        for j in range(x.shape[1]):
            axis = directions[:,:,j]
            step = 5e-7*(1.+np.abs(current[:,j]))
            positive = np.where(axis>0.,high-current,current-low)
            negative = np.where(axis>0.,current-low,high-current)
            positive = np.divide(positive,np.abs(axis),out=np.full_like(axis,np.inf),where=axis!=0.).min(axis=1)
            negative = np.divide(negative,np.abs(axis),out=np.full_like(axis,np.inf),where=axis!=0.).min(axis=1)
            # A phase can exhaust on only one side. If a preceding
            # linearization stalled, probe the intended correction side.
            prefer_forward = residual[:,j]>=0. if sweep>0 else np.ones(len(active),dtype=bool)
            if sweep>0:
                step = np.maximum(step,2.*np.abs(residual[:,j]))
            if secant_rescue:
                # Near convergence, a fixed perturbation can cross a
                # native equilibrium branch before sampling its slope.
                spacing = 32.*np.finfo(float).eps*np.maximum(1.,np.abs(current[:,j]))
                step = np.minimum(step,np.maximum(.25*norms[active],spacing))
            forward = (prefer_forward & (positive>=step*.5)) | (negative<step*.5)
            distance = np.where(forward,np.minimum(step,positive),-np.minimum(step,negative))
            viable = np.abs(distance)>step*1e-3
            if not viable.any():
                continue
            perturbed = x.copy()
            perturbed[active] = np.clip(current+distance[:,None]*axis,low,high)
            delta = residual_at(perturbed)[active]-residual
            jacobian[:, :, j] = np.divide(delta,distance[:,None],out=np.zeros_like(delta),where=viable[:,None])
        change = np.stack([np.linalg.lstsq(j,-f,rcond=1e-10)[0] for j,f in zip(jacobian,residual,strict=True)])
        change = (directions@change[:,:,None])[:,:,0]
        trust = np.max(np.abs(change)/(.08+.5*np.abs(current)),axis=1,initial=1.)
        change /= trust[:,None]
        for backtrack in range(9):
            if not len(active):
                break
            candidate = x.copy()
            candidate[active] = np.clip(current+change*(.5**backtrack),lower[active],upper[active])
            trial = residual_at(candidate)[active]
            improved = np.max(np.abs(trial),axis=1)<norms[active]
            x[active[improved]], update[active[improved]] = candidate[active[improved]], trial[improved]
            active, current, change = active[~improved], current[~improved], change[~improved]
        # At phase exhaustion a finite perturbation can span two local
        # slopes. Check a direct correction of the dominant component
        # before rebuilding the Jacobian for the remaining pairs.
        if len(active):
            dominant = np.argmax(np.abs(update[active]),axis=1)
            for multiplier in (1.,4.):
                candidate = x.copy()
                base = x[active,dominant]
                candidate[active,dominant] = np.clip(base+multiplier*update[active,dominant],
                                                     lower[active,dominant],upper[active,dominant])
                trial = residual_at(candidate)[active]
                improved = np.max(np.abs(trial),axis=1)<norms[active]
                x[active[improved]], update[active[improved]] = candidate[active[improved]], trial[improved]
                active, dominant = active[~improved], dominant[~improved]
                if not len(active):
                    break
        if secant_rescue:
            unresolved = np.flatnonzero(np.max(np.abs(update),axis=1)>tolerance)
            secant_updates += _secant_coordinate(x,update,unresolved,lower,upper,residual_at)
    return x,builds,solvent_updates,secant_updates


def _polish_single_pair(x,lower,upper,residual_at,tolerance):
    """Refine a stalled isolated pair without changing its rate or inventory bounds."""
    from scipy.optimize import least_squares, linprog

    movable = upper[0]>lower[0]
    if not movable.any():
        return x
    low, high = lower[0,movable],upper[0,movable]

    def scaled_residual(point):
        trial = x.copy()
        trial[0,movable] = point
        return residual_at(trial)[0]/tolerance

    def jacobian(point):
        step = .5*tolerance*np.maximum(1.,np.abs(point))
        left, right = np.maximum(point-step,low),np.minimum(point+step,high)
        slopes = []
        for index in range(len(point)):
            a, b = point.copy(),point.copy()
            a[index],b[index] = left[index],right[index]
            slopes.append((scaled_residual(b)-scaled_residual(a))/(b[index]-a[index]))
        return np.column_stack(slopes)

    point = x[0,movable]
    previous = np.max(np.abs(scaled_residual(point)))
    result = least_squares(scaled_residual,point,jac=jacobian,bounds=(low,high),
                           x_scale='jac',ftol=1e-12,xtol=1e-13,gtol=1e-13,max_nfev=12)
    if np.max(np.abs(result.fun))<previous:
        point = result.x
    residual = scaled_residual(point)
    # The least-squares estimate can leave one component just above its
    # acceptance criterion. Minimize the largest linearized residual locally.
    for _ in range(4):
        norm = np.max(np.abs(residual))
        if norm<=1.:
            break
        slope = jacobian(point)
        radius = np.minimum(.02*(1.+np.abs(point)),2./np.maximum(1.,np.max(np.abs(slope),axis=0)))
        scaled = slope*radius
        limit = -np.ones((len(residual),1))
        problem = linprog(np.r_[np.zeros(len(point)),1.],
                          A_ub=np.vstack((np.column_stack((scaled,limit)),np.column_stack((-scaled,limit)))),
                          b_ub=np.r_[-residual,residual],
                          bounds=list(zip(np.maximum(-1.,(low-point)/radius),
                                          np.minimum(1.,(high-point)/radius),strict=True))+[(0.,None)],
                          method='highs')
        if not problem.success:
            break
        for factor in (1.,.5,.25,.125,.0625):
            candidate = np.clip(point+factor*radius*problem.x[:-1],low,high)
            estimate = scaled_residual(candidate)
            if np.max(np.abs(estimate))<norm:
                point,residual = candidate,estimate
                break
        else:
            break
    trial = x.copy()
    trial[0,movable] = point
    return trial


def equilibrate(concentration, layout, dt, evaluate, *, signed, seed_mol=None, water_basis=None,
                sources=None, tolerance=2e-8, absolute_mol_L=1e-11, maximum=35, newton_sweeps=0,
                secant_rescue=False,minimum_trial_water_fraction=0.,polish_isolated_pair=False):
    """Solve q = dt g (end contrast - transport contrast) in real moles.

    The transport operator already exchanges the transported concentration
    contrast. This implicit correction exchanges only the additional contrast
    created by the mineral reactions. q moves between the two domains. With
    reversible mineral sources the trial may use inventory from the donor's
    original minerals to construct a valid native feed. The original total
    inventory and true solid reference are preserved.

    The callback takes the adjusted aqueous feed and returns the native result
    including its aqueous concentrations in mol/L. When sources are supplied
    it also receives the amounts temporarily removed from the parent minerals.
    A failed residual never commits.
    """
    base = np.asarray(concentration,dtype=float)
    if (base.ndim != 2 or len(base) != len(layout.volume_m3) or not np.isfinite(base).all()
            or not np.isfinite(dt) or dt <= 0. or not np.isfinite(tolerance) or tolerance <= 0.
            or type(maximum) is not int or maximum < 1
            or type(newton_sweeps) is not int or newton_sweeps < 0):
        raise ValueError('Invalid interface reaction step or local water state')
    if not np.isfinite(absolute_mol_L) or absolute_mol_L<=0.:
        raise ValueError('Invalid absolute concentration accuracy for interface reaction')
    if not np.isfinite(minimum_trial_water_fraction) or not 0.<=minimum_trial_water_fraction<1.:
        raise ValueError('Trial solvent retention requires a fraction in [0, 1)')
    if polish_isolated_pair and (len(layout.cells)!=1 or not newton_sweeps):
        raise ValueError('The bounded residual refinement requires one independent pair and a Newton estimate')
    base = _element_basis(base,water_basis,1)
    mobile, film = layout.split(base)
    liters = layout.volume_m3*1000.
    mobile_liters, film_liters = layout.split(liters)
    left = mobile_liters[layout.cells,None]
    right = film_liters[:,None]
    inverse_volume = 1./left+1./right
    conductance = (1000.*dt*layout.exchange_m3_s)[:,None]
    stiffness = conductance*inverse_volume
    contrast = mobile[layout.cells]-film
    magnitude = np.maximum(np.abs(mobile[layout.cells]),np.abs(film))
    scale = (magnitude+absolute_mol_L/tolerance)/inverse_volume
    conserved = np.ones(base.shape[1],dtype=bool)
    conserved[list(signed)] = False
    if np.any(base[:,conserved] < 0.):
        raise ValueError('Negative transported inventory in a nonnegative component')
    aqueous = base * liters[:, None]
    inventory = aqueous
    if sources is not None:
        stock, atoms, mask = sources.stock_mol, sources.atoms, sources.reversible
        if (stock.ndim != 2 or stock.shape[0] != len(base) or mask.shape != stock.shape
                or mask.dtype != bool or atoms.shape != (stock.shape[1], base.shape[1])
                or not np.all(np.isfinite(stock) & (stock >= 0.))
                or not np.all(np.isfinite(atoms) & (atoms >= 0.))):
            raise ValueError('Invalid reversible sources for the interface trial')
        available = sources.available()
        inventory = aqueous + available @ atoms
    strict = (0,) if water_basis is None else water_basis
    exchangeable = inventory
    if minimum_trial_water_fraction:
        # The native aqueous solver needs wet trial domains. Reserve a
        # fraction of transported water without changing inventories or the
        # full-rate residual applied to every accepted transfer.
        exchangeable = inventory.copy()
        water = strict[0]
        exchangeable[:,water] -= minimum_trial_water_fraction*aqueous[:,water]
    mobile_inventory, film_inventory = layout.split(exchangeable)
    shared = np.bincount(layout.cells,minlength=layout.n_mobile)>1
    has_shared_mobile = bool(shared.any())
    if has_shared_mobile and newton_sweeps:
        raise ValueError('A shared mobile reservoir requires a coupled local Jacobian')
    upper = np.where(conserved,mobile_inventory[layout.cells]/scale,np.inf)
    lower = np.where(conserved,-film_inventory/scale,-np.inf)
    # Round trial endpoints inward and keep the native solvent strictly positive.
    upper[:, conserved] = np.nextafter(upper[:, conserved], 0.)
    lower[:, conserved] = np.nextafter(lower[:, conserved], 0.)
    # Do not consume the last representable unit of explicit solvent in a trial.
    upper[:,strict] = np.nextafter(upper[:,strict],0.)
    lower[:,strict] = np.nextafter(lower[:,strict],0.)
    if has_shared_mobile:
        upper[shared[layout.cells]] = np.inf
        mobile_bound = np.nextafter(mobile_inventory[:,conserved],0.)

        def constrain_mobile(trial):
            transfer = (trial*scale)[:,conserved]
            outgoing = np.maximum(transfer,0.)
            incoming = np.maximum(-transfer,0.)
            requested = np.zeros_like(mobile_bound)
            allowed = mobile_bound.copy()
            np.add.at(requested,layout.cells,outgoing)
            np.add.at(allowed,layout.cells,incoming)
            factor = np.divide(np.nextafter(allowed,0.),requested,out=np.ones_like(allowed),
                               where=requested > allowed)
            result = trial.copy()
            result[:,conserved] = np.where(transfer>0.,trial[:,conserved]*factor[layout.cells],trial[:,conserved])
            return result

    active = conductance > 0.
    lower = np.where(active,lower,0.)
    upper = np.where(active,upper,0.)
    x = (np.zeros_like(contrast) if seed_mol is None else
         (stiffness/(1.+stiffness))*_element_basis(np.asarray(seed_mol,dtype=float),water_basis,1)/scale)
    if x.shape != contrast.shape or not np.isfinite(x).all():
        raise ValueError('Invalid exchange trial predictor')
    x = np.clip(x,lower,upper)
    if has_shared_mobile:
        x = constrain_mobile(x)
    history_x,history_f = [],[]
    bounds = []
    best_norm = np.full(len(layout.cells),np.inf)
    best_x = x.copy()
    best_update = np.zeros_like(x)
    damping = np.ones(len(layout.cells))
    buffered_trials = 0
    evaluations = 0
    roundoff = 16 * np.finfo(float).eps * inventory[:, conserved]

    def measure(trial):
        nonlocal evaluations
        transfer = trial*scale
        pending = aqueous.copy()
        if has_shared_mobile:
            np.add.at(pending,layout.cells,-transfer)
        else:
            pending[layout.cells] -= transfer
        pending[layout.n_mobile:] += transfer
        released = None
        if sources is not None:
            pending, released = sources.feed(pending, available)
        if np.any(pending[:, conserved] < -roundoff) or np.any(pending[:, strict] <= 0.):
            raise ValueError('Native interface feed exceeds available elemental or solvent inventory')
        # Remove only arithmetic undershoot at a representable material bound.
        pending[:, conserved] = np.maximum(pending[:, conserved], 0.)
        feed = _element_basis(pending / liters[:, None], water_basis, -1)
        answer = evaluate(feed) if released is None else evaluate(feed, released)
        evaluations += 1
        reacted_mobile,reacted_film = layout.split(_element_basis(answer['c'],water_basis,1))
        correction = (reacted_mobile[layout.cells]-reacted_film)-contrast
        residual = conductance*correction-transfer
        update = (residual/(1.+stiffness))/scale
        if not np.isfinite(update).all():
            raise ValueError('The native interface trial returned a non-finite exchange balance')
        return answer,transfer,residual,update,released

    def review(update, residual, released):
        norm = float(np.max(np.abs(update),initial=0.))
        bounds.append(norm)
        row,col = np.unravel_index(np.argmax(np.abs(update)),update.shape) if update.size else (0,0)
        diagnostics = dict(evaluations=evaluations,scaled_defect=norm,scaled_defects=bounds,
            tolerance=tolerance,absolute_mol_L=absolute_mol_L,
            maximum_flux_mismatch_mol=float(np.max(np.abs(residual),initial=0.)),
            maximum_relaxation_number=float(np.max(stiffness,initial=0.)),
            worst_pair=int(layout.cells[row]) if update.size else None,worst_component=int(col),
            worst_pair_best_scaled_defect=float(best_norm[row]) if update.size else 0.)
        if minimum_trial_water_fraction:
            diagnostics['minimum_trial_water_fraction'] = minimum_trial_water_fraction
        if released is not None:
            diagnostics['trial_mineral_release_mol'] = float(released.sum())
            diagnostics['released_rows'] = int(np.count_nonzero(np.any(released > 0., axis=1)))
            diagnostics['buffered_pair_proposals'] = buffered_trials
        return diagnostics

    for iterations in range(1,maximum+1):
        answer,transfer,residual,update,released = measure(x)
        norms = np.max(np.abs(update),axis=1)
        improved = norms<best_norm
        best_norm[improved] = norms[improved]
        best_x[improved],best_update[improved] = x[improved],update[improved]
        diagnostics = review(update,residual,released)
        if diagnostics['scaled_defect'] <= tolerance:
            return answer,_element_basis(transfer,water_basis,-1),diagnostics
        history_x=(history_x+[x])[-7:]
        history_f=(history_f+[update])[-7:]
        proposed = _accelerated(history_x,history_f)
        poor = norms > 2.*best_norm
        damping = np.where(poor,.5*damping,np.minimum(1.,1.25*damping))
        proposed[poor] = best_x[poor]+damping[poor,None]*best_update[poor]
        proposed[norms<=tolerance] = x[norms<=tolerance]
        if sources is not None and 'stock_mol' in answer and iterations>=4:
            stalled = (stiffness[:,0]>1.) & (norms>tolerance) & (norms>=.8*prior_norms) & ~poor
            if stalled.any():
                buffered, selected = _buffered_transfer(x,update,scale,stiffness,lower,upper,sources,
                                                        answer['stock_mol'],layout.cells,layout.n_mobile,stalled)
                proposed[selected] = buffered[selected]
                buffered_trials += int(np.count_nonzero(selected))
        prior_norms = norms
        change = proposed-x
        # Buffered reactions can move much more than the donor's dissolved
        # inventory. Limit changes relative to the current transfer as well
        # as the aqueous scale, independently for each component.
        relative_change = np.max(np.abs(change)/(.08+.5*np.abs(x)),axis=1,initial=1.)
        proposed = x+change/relative_change[:,None]
        # End-point bounds constrain trial feeds only. If they prevent the full
        # rate law from closing, return no accepted result.
        x = np.clip(proposed,lower,upper)
        if has_shared_mobile:
            x = constrain_mobile(x)
    if newton_sweeps:
        x,builds,solvent_updates,secant_updates = _newton_transfer(best_x,best_update,lower,upper,scale,
            stiffness,water_basis,lambda trial:measure(trial)[3],tolerance,newton_sweeps,secant_rescue=secant_rescue)
        answer,transfer,residual,update,released = measure(x)
        if polish_isolated_pair and np.max(np.abs(update))>tolerance:
            before = evaluations
            x = _polish_single_pair(x,lower,upper,lambda trial:measure(trial)[3],tolerance)
            answer,transfer,residual,update,released = measure(x)
            polish_evaluations = evaluations-before
        else:
            polish_evaluations = 0
        norms = np.max(np.abs(update),axis=1)
        improved = norms<best_norm
        best_x[improved] = x[improved]
        best_norm = np.minimum(best_norm,norms)
        diagnostics = review(update,residual,released)
        diagnostics['newton_jacobian_builds'] = builds
        diagnostics['newton_evaluations'] = evaluations-maximum-polish_evaluations
        diagnostics['solvent_trial_improvements'] = solvent_updates
        if polish_isolated_pair:
            diagnostics['isolated_residual_refinement_evaluations'] = polish_evaluations
        if secant_rescue:
            diagnostics['secant_coordinate_improvements'] = secant_updates
        if diagnostics['scaled_defect']<=tolerance:
            return answer,_element_basis(transfer,water_basis,-1),diagnostics
    remaining = np.flatnonzero(norms>tolerance)
    order = remaining[np.argsort(norms[remaining])[-8:][::-1]]
    diagnostics['unconverged_pair_count'] = len(remaining)
    examples = []
    for i in order:
        j = int(np.argmax(np.abs(update[i])))
        left, right = lower[i,j], upper[i,j]
        measured = transfer[i,j]/scale[i,j]
        row = dict(cell=int(layout.cells[i]),component=j,scaled_defect=float(norms[i]),
                   best_scaled_defect=float(best_norm[i]),
                   trial_transfer_mol=float(transfer[i,j]),
                   rate_law_target_mol=float(transfer[i,j]+residual[i,j]),
                   scaled_distance_to_lower=float(measured-left) if np.isfinite(left) else None,
                   scaled_distance_to_upper=float(right-measured) if np.isfinite(right) else None)
        if water_basis is not None:
            w = water_basis[0]
            row['trial_water_before_native_mol'] = [
                float(aqueous[layout.cells[i],w]-transfer[i,w]),
                float(aqueous[layout.n_mobile+i,w]+transfer[i,w])]
        examples.append(row)
    diagnostics['unconverged_examples'] = examples
    raise ExchangeConvergenceError(diagnostics,best_transfer_mol=_element_basis(best_x*scale,water_basis,-1),
                                   best_pair_defect=best_norm)


def equilibrate_continued(concentration, layout, dt, evaluate, *, observe=None, **controls):
    """Follow trial exchange strength to the actual rate law without advancing time.

    The caller must rewind the same transported state and original minerals
    on every native evaluation. Only the result for unscaled conductance is
    returned. Failed intermediate parameter steps contract the log step.
    """
    mobile, film = layout.split(layout.volume_m3)
    relaxation = dt*layout.exchange_m3_s*(1./mobile[layout.cells]+1./film)
    exponent, last, increment = -6., None, .75
    seed = None
    accepted, rejected = [], []
    started = perf_counter()
    for attempt in range(1,41):
        fraction = 10.**exponent
        before = sum(row['evaluations'] for row in (*accepted,*rejected))
        observation = dict(attempt=attempt,exchange_fraction=fraction)
        if observe is not None:
            observe(observation | dict(trial_state='solving',elapsed_wall_s=perf_counter()-started,
                                      completed_native_evaluations=before))
        trial = layout if fraction == 1. else replace(layout,exchange_m3_s=fraction*layout.exchange_m3_s)
        try:
            answer, transfer, details = equilibrate(concentration,trial,dt,evaluate,seed_mol=seed,**controls)
        except ExchangeConvergenceError as error:
            details = error.diagnostics
            rejected.append(dict(exchange_fraction=fraction,evaluations=details['evaluations'],
                                 scaled_defect=details['scaled_defect']))
            if observe is not None:
                observe(observation | dict(trial_state='rejected',elapsed_wall_s=perf_counter()-started,
                                          completed_native_evaluations=before+details['evaluations'],
                                          scaled_defect=details['scaled_defect']))
            if last is None or exponent-last < .04:
                details.update(parameter_predictors=accepted,parameter_rejections=rejected,
                               failed_exchange_fraction=fraction)
                raise
            increment = .5*(exponent-last)
            exponent = last+increment
            continue
        if observe is not None:
            observe(observation | dict(trial_state='exchange_converged',elapsed_wall_s=perf_counter()-started,
                                      completed_native_evaluations=before+details['evaluations'],
                                      scaled_defect=details['scaled_defect']))
        if fraction == 1.:
            details.update(parameter_predictors=accepted,parameter_rejections=rejected,
                           total_native_evaluations=details['evaluations']+
                           sum(row['evaluations'] for row in (*accepted,*rejected)))
            return answer, transfer, details
        accepted.append(dict(exchange_fraction=fraction,evaluations=details['evaluations'],
                             scaled_defect=details['scaled_defect']))
        last = exponent
        weight = (fraction*relaxation/(1.+fraction*relaxation))[:,None]
        seed = np.divide(transfer,weight,out=np.zeros_like(transfer),where=weight>0.)
        increment = min(.75,1.5*increment)
        exponent = min(0.,last+increment)
    raise ExchangeConvergenceError(details | dict(parameter_predictors=accepted,parameter_rejections=rejected,
        failed_exchange_fraction=None,parameter_budget_exhausted=True))


def equilibrate_pairwise_continued(concentration, layout, dt, evaluate, *, seed_mol=None, observe=None,
                                  record_full_rate_seeds=None, **controls):
    """Advance independent predictor fractions, followed by one actual full-law trial.

    The native callback always rewinds the original transported state. Intermediate
    transfers are numerical guesses only. One difficult pair can backtrack without
    discarding validated predictors from the remaining independent pairs.
    """
    if len(np.unique(layout.cells))!=len(layout.cells):
        raise ValueError('Independent parameter continuation cannot advance shared mobile reservoirs')
    if not len(layout.cells):
        return equilibrate(concentration,layout,dt,evaluate,seed_mol=seed_mol,**controls)
    mobile,film = layout.split(layout.volume_m3)
    relaxation = (dt*layout.exchange_m3_s*(1./mobile[layout.cells]+1./film))[:,None]
    count = len(relaxation)
    tolerance = controls.get('tolerance',2e-8)
    exponent = np.full(count,-6. if seed_mol is None else 0.)
    increment = np.full(count,.75)
    accepted = np.full(count,-np.inf)
    previous_accepted = accepted.copy()
    seed = np.zeros((count,concentration.shape[1])) if seed_mol is None else np.array(seed_mol,dtype=float,copy=True)
    predictions = np.zeros_like(seed)
    previous_predictions = np.zeros_like(seed)
    history = []
    started = perf_counter()
    total_evaluations = 0
    for attempt in range(1,41):
        fraction = 10.**exponent
        physical = bool(np.all(exponent==0.))
        if observe is not None:
            observe(dict(attempt=attempt,trial_state='solving',predictor='pairwise continuation',
                         exchange_fraction_range=[float(fraction.min()),float(fraction.max())],
                         target_pairs_confirmed=int(np.count_nonzero(accepted==0.)),
                         elapsed_wall_s=perf_counter()-started,completed_native_evaluations=total_evaluations))
        trial = layout if physical else replace(layout,exchange_m3_s=fraction*layout.exchange_m3_s)
        try:
            answer,transfer,details = equilibrate(concentration,trial,dt,evaluate,seed_mol=seed,
                                                   secant_rescue=True,**controls)
            resolved = np.ones(count,dtype=bool)
        except ExchangeConvergenceError as error:
            details,transfer = error.diagnostics,error.best_transfer_mol
            resolved = error.best_pair_defect<=tolerance
        total_evaluations += details['evaluations']
        advanced = resolved & (exponent>accepted)
        previous_accepted[advanced] = accepted[advanced]
        previous_predictions[advanced] = predictions[advanced]
        accepted[resolved] = exponent[resolved]
        weight = fraction[:,None]*relaxation/(1.+fraction[:,None]*relaxation)
        candidate = np.divide(transfer,weight,out=np.zeros_like(transfer),where=weight>0.)
        predictions[resolved] = candidate[resolved]
        if record_full_rate_seeds is not None and np.any(advanced & (exponent==0.)):
            verified = accepted==0.
            record_full_rate_seeds(layout.cells[verified],predictions[verified])
        history.append(dict(attempt=attempt,exchange_fraction_range=[float(fraction.min()),float(fraction.max())],
            converged_pairs=int(resolved.sum()),target_pairs_confirmed=int(np.count_nonzero(accepted==0.)),
            scaled_defect=details['scaled_defect'],evaluations=details['evaluations']))
        if physical and bool(resolved.all()) and details['scaled_defect']<=tolerance:
            final = details | dict(pairwise_parameter_predictors=history,total_native_evaluations=total_evaluations)
            if observe is not None:
                observe(history[-1] | dict(trial_state='exchange_converged',elapsed_wall_s=perf_counter()-started,
                                           completed_native_evaluations=total_evaluations))
            return answer,transfer,final

        # A sibling's rejection does not invalidate a verified predictor. Use
        # the last accepted value for a failed pair, or start lower if it has
        # no verified predictor at any parameter yet.
        known = np.isfinite(accepted)
        contracting = ~resolved & known & (exponent>accepted)
        increment[contracting] = .5*(exponent[contracting]-accepted[contracting])
        increment[resolved] = np.minimum(.75,1.5*increment[resolved])
        stalled = (~resolved & known & (increment<.015)) | (~resolved & ~known & (exponent<=-8.))
        inconsistent = ~resolved & known & (exponent==accepted)
        if np.any(stalled | inconsistent):
            break
        next_exponent = np.maximum(-8.,np.minimum(-6.,exponent-1.))
        next_exponent[known] = np.minimum(0.,accepted[known]+increment[known])
        exponent = next_exponent
        # In strongly buffered pairs the transfer can vary with conductance
        # even when the relaxation weight is almost one. Use at most one
        # measured predictor change from two verified weaker-rate trials.
        span = 10.**accepted-10.**previous_accepted
        extension = 10.**exponent-10.**accepted
        secant = np.divide(extension,span,out=np.zeros(count),where=np.isfinite(previous_accepted) & (span>0.))
        seed = predictions.copy()
        seed += np.clip(secant,0.,1.)[:,None]*(predictions-previous_predictions)
    diagnostics = details | dict(pairwise_parameter_predictors=history,total_native_evaluations=total_evaluations,
                                 target_pairs_confirmed=int(np.count_nonzero(accepted==0.)),
                                 parameter_budget_exhausted=len(history)==40)
    raise ExchangeConvergenceError(diagnostics)
