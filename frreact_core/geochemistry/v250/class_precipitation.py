"""Bound native equilibrium growth by available, wetted solid volume."""

from dataclasses import dataclass, replace
from sys import exception

import numpy as np


@dataclass(frozen=True)
class Limits:
    phases: tuple
    sites: tuple
    molar_volume: np.ndarray
    capacity: np.ndarray
    stock: np.ndarray
    shared: object = None

    def cells(self, start, end):
        return Limits(self.phases, self.sites, self.molar_volume,
                      self.capacity[start:end], self.stock[start:end],
                      None if self.shared is None else self.shared.cells(start, end))

    def bound(self, increments):
        volumes = np.maximum(increments, 0.) * self.molar_volume
        bounded = volumes.copy()
        for site in set(self.sites):
            local = np.asarray(self.sites) == site
            total = volumes[:, local].sum(axis=1)
            free = self.capacity[:, site]
            fraction = np.divide(free, total, out=np.ones_like(total), where=total > free)
            bounded[:, local] *= fraction[:, None]
        return bounded / self.molar_volume


@dataclass(frozen=True)
class SharedBodyCapacity:
    """Nested volume constraints for the mobile Class 2/3 reaction sites.

    Flexible precipitates can also use Class 1 where it is wetted. Feasibility
    requires the body-exclusive growth to fit the body and total growth to fit
    all wetted sites. These two inequalities are sufficient for nested supports.
    """

    stock: np.ndarray                 # native reactor × mineral, mol
    dissolution: np.ndarray           # reactor × constraint × mineral, m³
    available_m3: np.ndarray          # reactor × constraint (total, body), m³
    precipitate: np.ndarray           # reactor × constraint × mineral
    molar_volume: np.ndarray
    price_hint: np.ndarray | None = None

    def cells(self, start, end):
        return SharedBodyCapacity(self.stock[start:end], self.dissolution[start:end],
                                  self.available_m3[start:end], self.precipitate[start:end], self.molar_volume,
                                  None if self.price_hint is None else self.price_hint[start:end])

    def balance(self, returned):
        return self.balance_delta(returned - self.stock)

    def balance_delta(self, change):
        """Use the original reaction extents, before adding the unexposed pool."""
        if change.shape!=self.stock.shape or not np.isfinite(change).all() or np.any(change < -self.stock):
            raise ValueError('Invalid shared reaction extent')
        removed = np.divide(np.maximum(-change, 0.), self.stock, out=np.zeros_like(change), where=self.stock > 0.)
        released = np.einsum('ncp,np->nc', self.dissolution, removed)
        occupied = np.einsum('ncp,np->nc', self.precipitate, np.maximum(change, 0.) * self.molar_volume)
        return released, occupied, self.available_m3 + released - occupied

    def si_target(self, price):
        # Each active spatial constraint contributes its volume shadow price
        # to the same thermodynamic potential. The reference volume only scales
        # the search variable. No phase-specific allocation is reserved.
        return np.einsum('ncp,nc->np', self.precipitate, price) * (self.molar_volume / 1e-4)


def _shared_phase_targets(engine, target, rows):
    return ''.join(f'EQUILIBRIUM_PHASES_MODIFY {row}\n' + ''.join(
        f' -component {name}\n -si {target[row,col]:.17g}\n'
        for col,name in enumerate(engine.phases) if engine.modes[row,col] == 'equilibrium')
        for row in rows)


def _solve_shared_capacity(shared, first, replay):
    """Find nonnegative shadow prices using independently bracketed reactor trials."""
    price = np.zeros_like(shared.available_m3)
    active = shared.precipitate.any(axis=2)
    # This is an internal scalar solve tolerance to select the feasible bracket
    # end. Class placement and existing physical checks still decide acceptance.
    scale = np.maximum(shared.available_m3, shared.dissolution.sum(axis=2))
    spacing = 96 * np.finfo(float).eps * scale
    accuracy = np.sqrt(np.finfo(float).eps) * scale
    answer = first
    calls = 0

    def evaluate():
        nonlocal calls
        calls += 1
        result = replay(shared.si_target(price))
        return result, shared.balance(result['stock_mol'])[2]

    _, _, margin = shared.balance(answer['stock_mol'])
    if not np.any(active & (margin < -spacing)):
        return answer, price, calls

    for _ in range(64):
        for axis in (0, 1):
            search = active[:, axis] & ((margin[:, axis] < -spacing[:, axis]) |
                     ((price[:, axis] > 0.) & (margin[:, axis] > accuracy[:, axis])))
            if not search.any():
                continue
            previous = price[:, axis].copy()
            if np.any(search & (previous > 0.)):
                price[search, axis] = 0.
                answer, margin = evaluate()
            needs_price = search & (margin[:, axis] < 0.)
            if not needs_price.any():
                continue
            low = np.zeros(len(price))
            low_defect = margin[:, axis].copy()
            high = np.maximum(previous, .125)
            hint = shared.price_hint[:, axis] if shared.price_hint is not None else np.zeros(len(price))
            # Recheck the prior accepted price against the current transported
            # water and solid inventory before using it as a bracket endpoint.
            seeded = needs_price & (previous == 0.) & (hint > .125)
            high[seeded] = hint[seeded]
            high_defect = np.zeros(len(price))
            unbracketed = needs_price.copy()
            for _ in range(24):
                price[unbracketed, axis] = high[unbracketed]
                answer, margin = evaluate()
                high_defect[unbracketed] = margin[unbracketed, axis]
                unbracketed = needs_price & (high_defect < 0.)
                if not unbracketed.any():
                    break
                low[unbracketed] = high[unbracketed]
                low_defect[unbracketed] = high_defect[unbracketed]
                on_seed = unbracketed & seeded & (high == hint)
                high[on_seed] *= 1.125
                high[unbracketed & ~on_seed] *= 2.
            else:
                raise ValueError('Native shared pore capacity could not be bracketed')
            for iteration in range(32):
                refine = needs_price & (high_defect > accuracy[:, axis])
                if not refine.any():
                    break
                width = high[refine] - low[refine]
                fraction = -low_defect[refine] / (high_defect[refine] - low_defect[refine])
                # An accepted price can place the new root close to a bracket
                # end. Allow early trials near that end, then use the original
                # safeguard if refinement takes longer.
                guard = np.where(seeded[refine], .001, .1) if iteration < 4 else .1
                trial = low[refine] + width * np.clip(fraction, guard, 1.-guard)
                price[refine, axis] = trial
                answer, margin = evaluate()
                feasible = refine & (margin[:, axis] >= 0.)
                infeasible = refine & ~feasible
                high[feasible], high_defect[feasible] = price[feasible, axis], margin[feasible, axis]
                low[infeasible], low_defect[infeasible] = price[infeasible, axis], margin[infeasible, axis]
            if not np.array_equal(price[needs_price, axis], high[needs_price]):
                price[needs_price, axis] = high[needs_price]
                answer, margin = evaluate()
        overflow = active & (margin < -spacing)
        slack_price = (price > 0.) & (margin > accuracy)
        if not overflow.any() and not slack_price.any():
            return answer, price, calls
    raise ValueError('Native shared pore capacity did not close both site constraints')


def _flags(engine, limits, cells=None, upper=None, release=None):
    blocks, transfers = [], []
    present = engine.modes[:, limits.phases] == 'equilibrium'
    for cell in range(engine.n) if cells is None else cells:
        lines, reactants = [], []
        for i in np.flatnonzero(present[cell]):
            phase = engine.phases[limits.phases[i]]
            disabled = upper is not None or limits.capacity[cell, limits.sites[i]] == 0.
            lines.append(f' -component {phase}\n -dissolve_only {int(disabled)}\n')
            if upper is not None:
                borrowed = 0. if release is None else release[cell, i]
                reservation = (upper[cell, i] + borrowed) * engine.scaling.factor[cell]
                if reservation > 0.:
                    moles = (limits.stock[cell, i] + upper[cell, i]) * engine.scaling.factor[cell]
                    lines.append(f' -moles {moles:.17g}\n')
                    reactants.append(f' {phase} {-reservation:.17g}\n')
        if lines:
            blocks.append(f'EQUILIBRIUM_PHASES_MODIFY {cell}\n' + ''.join(lines))
        if reactants:
            transfers.append(f'REACTION {cell}\n' + ''.join(reactants) + ' 1 moles\n')
    return ''.join(blocks + transfers)


def equilibrate(engine, limits, solve, *, release=None, bind_feed=None, solve_bound=None):
    """Solve without a cap first, then replay any finite-capacity violation.

    In the replay the capacity reservation is a paired aqueous-to-solid
    transfer. The native solver may dissolve it again, but cannot grow beyond
    it. Excess dissolved material remains in the accepted solution.
    """
    if engine.native_threads != 1:
        raise ValueError('类别容量限制要求每个原生反应分区使用一个线程')

    def submit(text, stage):
        if text:
            engine.check(engine.rm.RunString(True, False, False, text + 'END\n'), stage)

    submit(_flags(engine, limits), 'apply wetted precipitation domains')
    can_grow = np.any((limits.capacity[:, limits.sites] > 0.) &
                      (engine.modes[:, limits.phases] == 'equilibrium'))
    if not can_grow and limits.shared is None:
        return solve()

    size = engine.n
    rows = np.arange(size)
    def copy_rows(source, destination, indices, stage):
        submit(''.join(f'COPY cell {source+i} {destination+i}\n' for i in indices), stage)

    copy_rows(0, size, rows, 'retain pre-reaction cells')
    saved_trials = False
    replay_cells = np.empty(0, dtype=int)
    priced_cells = np.empty(0, dtype=int)
    zero_si = np.zeros(engine.modes.shape) if limits.shared is not None else None
    try:
        answer = solve()
        growth = np.maximum(answer['stock_mol'][:, limits.phases] - limits.stock, 0.)
        upper = limits.bound(growth)
        tolerance = 32 * np.finfo(float).eps * np.maximum(limits.stock, growth)
        replay_cells = np.flatnonzero(np.any(growth - upper > tolerance, axis=1))
        if replay_cells.size:
            # Set the temporary reaction after restoring the exact pretrial
            # assemblage. Input processing executes COPY after other blocks.
            copy_rows(size, 0, rows, 'restore pre-reaction cells')
            submit(_flags(engine, limits, replay_cells, upper, release), 'apply native precipitation capacity')
            answer = solve()
            accepted = answer['stock_mol'][:, limits.phases]
            error = accepted - limits.stock - upper
            if np.any(error[replay_cells] > 96 * np.finfo(float).eps * np.maximum(accepted, limits.stock)[replay_cells]):
                raise ValueError('原生矿相超过本格接水类别的有限沉淀容量')
        if limits.shared is not None:
            calls = 0
            first = answer
            selective = solve_bound is not None
            used_proposal = False

            film = _flags(engine, limits, replay_cells, upper, release) if replay_cells.size else ''

            def apply_targets(target, changed):
                nonlocal priced_cells
                cells = changed[np.any(target[changed]!=0.,axis=1)]
                priced_cells = np.union1d(priced_cells,cells)
                submit(_shared_phase_targets(engine,target,cells), 'apply shared pore volume capacity')

            def full_replay(target):
                nonlocal calls
                calls += 1
                copy_rows(size, 0, rows, 'restore shared capacity parent')
                submit(film, 'reapply native film capacity')
                apply_targets(target,rows)
                return solve()

            def replay(target):
                nonlocal saved_trials, calls, used_proposal
                constrained = np.flatnonzero(np.any(target!=0.,axis=1))
                if not constrained.size:
                    return first
                if not saved_trials:
                    saved_trials = True
                    copy_rows(size, 0, rows, 'restore shared capacity parent')
                    submit(film, 'reapply native film capacity')
                    bind_feed()
                    copy_rows(0, 2*size, rows, 'retain complete transported feed for trials')
                copy_rows(2*size, 0, constrained, 'restore transported feed in constrained cells')
                apply_targets(target,constrained)
                calls += 1
                partial = solve_bound(constrained)
                used_proposal = True
                result = {name:value.copy() for name,value in first.items()}
                for name,value in result.items():
                    value[constrained] = partial[name][constrained]
                return result

            shared = limits.shared

            def search(replay_trial):
                try:
                    return _solve_shared_capacity(shared,first,replay_trial)
                except ValueError:
                    if shared.price_hint is None or not np.any(shared.price_hint > .125):
                        raise
                    return _solve_shared_capacity(replace(shared,price_hint=None),first,replay_trial)

            if selective:
                try:
                    answer, price, _ = search(replay)
                    if used_proposal:
                        answer = full_replay(shared.si_target(price))
                        _, _, margin = shared.balance(answer['stock_mol'])
                        scale = np.maximum(shared.available_m3,shared.dissolution.sum(axis=2))
                        # A priced facet must close on the feasible side of the bracket.
                        # A negative remainder can otherwise exceed the allocator's tolerance
                        # when the available pore is tiny relative to the inherited solid stock.
                        floor = np.where(price > 0., 0., -96*np.finfo(float).eps*scale)
                        if (np.any(shared.precipitate.any(axis=2) & (margin < floor))
                                or np.any((price > 0.) & (margin > np.sqrt(np.finfo(float).eps)*scale))):
                            raise ValueError('Subset equilibrium did not propose a valid full reaction')
                except ValueError:
                    answer,price,_ = search(full_replay)
            else:
                answer,price,_ = search(full_replay)
            freed, placed, remaining = limits.shared.balance(answer['stock_mol'])
            answer.update(shared_capacity_price=price, shared_capacity_target_si=limits.shared.si_target(price),
                          shared_capacity_released_m3=freed, shared_capacity_occupied_m3=placed,
                          shared_capacity_remaining_m3=remaining,
                          shared_capacity_trial_solves=np.full(engine.n, calls, dtype=int))
    finally:
        trial_error = exception()
        try:
            if priced_cells.size:
                submit(_shared_phase_targets(engine, zero_si, priced_cells), 'restore reference saturation targets')
            reaction = (' -reaction ' + ' '.join(map(str, replay_cells)) + '\n') if replay_cells.size else ''
            end = (3 if saved_trials else 2)*size-1
            submit(f'DELETE\n -cells {size}-{end}\n' + reaction, 'clear precipitation trial cells')
        except ValueError as cleanup_error:
            if not isinstance(trial_error, ValueError):
                raise
            raise ValueError(f"{trial_error}\nNative precipitation trial cleanup also failed: {cleanup_error}") from trial_error
    return answer
