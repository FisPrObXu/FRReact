"""Reactivate a missing finite phase in a same-contact GEMS initial guess."""
from time import perf_counter

import numpy as np

from .activity_world import ActivityAudit, ActivityWorld
from .gem_ct_batch import Audit
from .gem_finite import initial_guess
from .gem_nested import Ledger
from .gem_node import GemNode, domain_key
from .gem_system import fingerprint, require
from .reserve_seed import reserve_seed


# Explore the segment between two feasible primal vectors. These weights never
# change the native trial's chemical totals, limits, or convergence settings.
WEIGHTS = tuple(10.**(-j) for j in range(1, 15))


def reactivate(options, job, failures):
    binding, doc, dissolve, cold = options
    i, domain, dose, fluid, stock, budget, saved = job
    domain_key(i, domain)
    require(binding['mode']=='SIA' and cold==(saved is not None), 'Wrong interior request')
    ledger = Ledger(budget)
    ledger.validate(dose, stock, {r['key']:r for r in doc['species'] if r['state']=='Solid'}, dissolve)
    key = fingerprint([list(job[:5]), budget,
                       [binding['sha256'], binding['mode'], fingerprint(doc), sorted(dissolve)]])
    activity = ActivityAudit(binding)
    attempts = list(failures)
    with GemNode(binding) as node:
        template = node.dump()
        check = Audit(binding, template, doc)
        q = check.trial(template, i, fluid, stock, dissolve)
        indices = [check.n+check.solids.index(k) for k in ledger.phases]

        def validate(record, metrics):
            activity.check(record)
            x = np.array(record['node']['payload']['dbr']['xDC'])[indices]*dose
            require(ledger.valid(x, np.zeros(2)), 'Interior result requires constrained solve')
            return i, domain, record, metrics

        if cold:
            require(saved['contact']==key and saved['method']=='interior' and saved['factor']==1.
                    and saved['weight'] in WEIGHTS and saved['phase'] in dissolve
                    and stock.get(saved['phase'],0.)>0., 'Changed interior contact')
            node.restore(saved['node'], i, domain)
            result = node.dump()
            require(result==saved['node']['payload']['dbr'], 'Changed interior DBR')
            return validate(saved, check.check(q, result, 1.))

        for phase in sorted(k for k in dissolve if stock.get(k,0.)>0.):
            # A prior rejection is a hint only. Reproduce the missing-phase
            # failure on the full, current trial before using this direction.
            prefix = 'Affinity '+phase+' '
            if not any(len(r)==4 and r[:3]==['polish',[phase],1.] and r[3].startswith(prefix)
                       for r in failures):
                continue
            j = check.n+check.solids.index(phase)
            try:
                seed = reserve_seed(node, template, check, i, fluid, stock, dissolve, [phase], q)
                base,_ = node.solve(initial_guess(binding, q, seed), same_domain_guess=True)
                try:
                    check.check(q, base, 1.)
                except ValueError as exc:
                    if not str(exc).startswith(prefix) or base['xDC'][j]!=0.:
                        raise
                    reason = str(exc)
                else:
                    continue
            except (RuntimeError, ValueError) as exc:
                attempts.append(['direction', phase, str(exc)])
                continue
            for weight in WEIGHTS:
                guess = dict(base)
                for k in ('xDC','xPH','bPS','bSP','xPA','mPS','vPS','rMB'):
                    guess[k] = ((1.-weight)*np.array(base[k])+weight*np.array(seed[k])).tolist()
                x = np.array(guess['xDC'])
                require(x[j]>0. and (abs(x@check.A-q['bIC'])<=1.e-12+1.e-11*np.abs(q['bIC'])).all(),
                        'Invalid interior inventory')
                trial = initial_guess(binding, q, guess)
                try:
                    result, stats = node.solve(trial, same_domain_guess=True)
                    metrics = check.check(q, result, 1.)
                except (RuntimeError, ValueError) as exc:
                    attempts.append(['interior', phase, weight, str(exc)])
                    continue
                record = dict(contact=key, method='interior', factor=1., phase=phase, weight=weight,
                              reason=reason, solver=stats, attempts=attempts, node=node.snapshot(i,domain))
                require(record['node']['payload']['dbr']==result, 'Unstable interior DBR')
                return validate(record, metrics)
    return i, domain, None, attempts


class InteriorWorld(ActivityWorld):
    """Optional rejected-contact hints select an initial method, never a saved result."""
    hints = None

    def _local(self, command, options, part):
        if command=='gem_kinetic_rows':
            from .gem_kinetic_contact import batch
            start=perf_counter()
            try:
                if getattr(self,'_gem_dynamic_active',False):
                    if not hasattr(self,'_kinetic_context'):
                        from .gem_kinetics import Aqueous
                        self._kinetic_context=Aqueous(options[0]).__enter__()
                    return batch(options,part,self._kinetic_context)
                return batch(options,part)
            finally:
                self.chemistry_s+=perf_counter()-start
        if command!='gem_nested':
            return super()._local(command, options, part)
        cold = options[-1]
        hints = self.hints or {}
        def special(job):
            if cold:
                return job[-1]['method']=='interior'
            return job[:2] in hints and options[0]['mode']=='SIA'
        # The parent synchronizes the ranks, including empty partitions.
        regular = iter(super()._local(command, options, [j for j in part if not special(j)]))
        start = perf_counter()
        try:
            output = []
            for job in part:
                if special(job):
                    row = reactivate(options, job, [] if cold else hints[job[:2]])
                else:
                    row = next(regular)
                    if not cold and row[2] is None and options[0]['mode']=='SIA' and any(
                            r[0]=='polish' for r in row[3]):
                        row = reactivate(options, job, row[3])
                output.append(row)
            return output
        finally:
            self.chemistry_s += perf_counter()-start
