"""Bounded GEMS retry for failed trace-species and solid equilibria.

No change to DCH, DBR, DK, DHB, composition, or final acceptance tests.
The auxiliary IPM digest identifies the solver used to obtain the DBR.
"""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import shlex
import json
import numpy as np
from .gem_system import digest, fingerprint, require, verified, register, ROLES
from .gem_finite import initial_guess

METHOD = 'coupled-trace-v1'
# Keep trace elements in the coupled solution, use the augmented KKT solve,
# and request extra native iterations for a growing trace solid.
OPTIONS = dict(pa_TracePolish=0, pa_IpmKktCond=0, pa_IpmTraceSolidStop=1.e-9)
WATER_PER_KG = 55.50837344  # GEMS3K_H2O_MOL_PER_KG, for the guess only


def package(system, files):
    doc = json.loads(files['ipm'])
    ipm = doc[0]['ipm']
    require(not OPTIONS.keys() & ipm.keys(), 'Explicit trace solver controls')
    ipm.update(OPTIONS)
    blob = json.dumps(doc, sort_keys=True, allow_nan=False).encode()
    derived = dict(system, files=dict(system['files'], ipm=digest(blob)))
    return derived, dict(files, ipm=blob)


@contextmanager
def open_retry(binding, identity):
    """Register one private numerical variant per affected rank and group."""
    from .gem_node import GemNode
    from .activity_world import ActivityAudit
    system, files = package(*verified(binding))
    listing = Path(binding['entry']).read_bytes()
    require(digest(listing)==system['listing_sha256'], 'Changed retry listing')
    names = shlex.split(listing.decode('utf-8-sig'))[1:]
    with TemporaryDirectory() as tmp:
        entry = Path(tmp)/Path(binding['entry']).name
        entry.write_bytes(listing)
        for k, name in zip(ROLES, names, strict=True):
            require(Path(name).name==name and name not in ('.','..'), 'Invalid retry path')
            (entry.parent/name).write_bytes(files[k])
        alt = register(entry, binding['source'], mode=binding['mode'])
        require(alt['system']==system, 'Changed coupled trace system')
        with GemNode(alt, native_defaults=any(identity[k] != binding["system"][k] for k in ("DHB","DK"))) as node:
            require(node.identity==dict(identity,system_sha256=alt['sha256']),
                    'Changed native engine or tolerances')
            yield node, alt, ActivityAudit(alt)


def eligible(history):
    if not isinstance(history, list) or len(history) != 3:
        return False
    for row, factor in zip(history, (1., 3., 10.), strict=True):
        if not (isinstance(row, list) and len(row)==3 and row[:2]==['AIA', factor]
                and isinstance(row[-1], str)):
            return False
    # A persistent pure-phase failure is independent of the mineral name.
    # Retain the earlier mixed-history gate for already archived returns.
    if all(r[-1].startswith('Affinity ') for r in history):
        return True
    return any(r[-1].startswith(('Dissolved activity ', 'Affinity Fluorapatite ',
                                  'Affinity Enstatite ')) for r in history)


def diopside_start(history, stock):
    return (stock.get('Diopside') == 0 and len(history)==3 and
            all(row[:2]==['AIA', f] and 'W14IPM:' in row[-1] and
                row[-1].split()[-6:]==['Al','Mg','Na','O','Si','Ti']
                for row,f in zip(history,(1.,3.,10.),strict=True)))


def validate(binding, record):
    require(binding['mode']=='SIA' and eligible(record.get('attempts')) and
            record.get('factor')==1., 'Invalid coupled trace retry')
    system,_ = package(*verified(binding))
    stats = record['solver']
    require(stats.get('ipm_sha256')==system['files']['ipm'] and
            stats.get('system_sha256')==fingerprint(system) and
            stats.get('options')==OPTIONS and
            stats.get('status')==record['node']['payload']['dbr']['NodeStatusCH'] and
            isinstance(stats.get('corrections'),list) and len(stats['corrections'])<=3 and
            all(isinstance(s,str) and s.startswith(('Affinity ', 'Dissolved activity ',
                'Activity or ionic strength')) for s in stats['corrections']),
            'Changed coupled trace solver')


def predictor(check, trial, result, *, incremental=False, volume=None):
    """Newton guess at frozen activity coefficients, never a return value.

    Unknowns are dual increments, log solvent amount and active solid amounts.
    Linearise solute log molalities, water mole fraction and IC balances together.
    Only phases already present in this contact can enter this correction.
    """
    n = check.n
    u = np.asarray(result['uIC'], dtype=float).copy()
    x = np.asarray(result['xDC'], dtype=float).copy()
    aq = x[:n]
    ids = np.flatnonzero(x[n:]>0)+n
    A, S = check.A[:n], check.A[ids]
    b = np.asarray(trial['bIC'])
    gam = np.asarray(result['gam'][:n])
    require(len(ids)>0 and aq[-1]>0 and np.all(gam[aq>0]>0), 'No trace predictor')
    mat = np.column_stack((A, np.ones(n)))
    mat[-1,:-1] = 0.
    # When the full balance stagnates, carry the residual of the Newton
    # increments to avoid repeatedly subtracting nearly equal bulk totals.
    balance = b - x @ check.A if incremental else None
    if volume is not None:
        # Last row enforces the local pore budget in the Newton guess.
        # Retain the native chemical volume for all thermodynamic checks.
        coeff,gap = volume
        v = coeff[ids]
        pressure = 0.
        column = np.r_[np.zeros(len(u)+1),v]
    for _ in range(20):
        y = A@u-check.g[:n]
        dev = np.zeros(n)
        present = aq>0
        dev[present] = np.log(aq[present]*gam[present]*WATER_PER_KG/aq[-1])-y[present]
        dev[-1] = 0.
        water = np.log(aq[-1]*gam[-1]/aq.sum())-y[-1]
        jac = np.block([[A.T@(aq[:,None]*mat), S.T],
                        [np.r_[A[-1],-1]+(aq@mat)/aq.sum(), np.zeros(len(ids))],
                        [S, np.zeros((len(ids),1+len(ids)))]])
        if not incremental:
            balance = b - x @ check.A
        rhs = np.r_[balance+A.T@(aq*dev), water+aq@dev/aq.sum(), check.g[ids]-S@u]
        if volume is None:
            step = np.linalg.solve(jac, rhs)
        else:
            system = np.block([[jac, -column[:,None]],[column[None,:],np.zeros((1,1))]])
            update = np.linalg.solve(system, np.r_[rhs+pressure*column,gap])
            step = update[:-1]
        dx = mat@step[:len(u)+1]-dev
        alpha = 1/max(1.,np.max(np.abs(dx[aq>1.e-30]))/.6)
        if incremental:
            balance -= alpha * ((aq * dx) @ A + step[len(u)+1:] @ S)
        if volume is not None:
            gap -= alpha * (column @ step)
            pressure += alpha * update[-1]
        x[ids] += alpha*step[len(u)+1:]
        require(np.all(x[ids]>0), 'Trace predictor left the active set')
        u += alpha*step[:len(u)]
        aq *= 1+alpha*dx
        require(np.all(aq>=0) and aq[-1]>0, 'Invalid predicted solution')
        if np.max(np.abs(dx[aq>1.e-16])) < 1.e-9:
            break
    else:
        if not incremental:
            return predictor(check, trial, result, incremental=True, volume=volume)
        raise ValueError('Trace predictor did not converge')
    require(np.all(np.abs(x@check.A-b)<=1.e-12+np.abs(b)*1.e-11),
            'Unbalanced trace predictor')
    if volume is not None:
        return x,pressure
    return dict(result, xDC=x.tolist(), uIC=u.tolist(), xPH=[float(aq.sum())]+x[n:].tolist(),
                bPS=(aq@A).tolist(), bSP=(x[n:]@check.A[n:]).tolist(), xPA=[float(aq[-1])])


def solve(node, binding, check, activity, trial):
    """Use only the unrestricted native answer, including after each predictor."""
    result, stats = node.solve(trial)
    corrections = []
    for turn in range(4):
        try:
            check.check(trial, result, 1.)
            activity.check(dict(method=METHOD, node=dict(payload=dict(identity=node.identity,dbr=result))))
            return result, dict(stats, corrections=corrections, options=dict(OPTIONS),
                                system_sha256=node.identity['system_sha256'],
                                ipm_sha256=node.system['files']['ipm'])
        except ValueError as exc:
            if turn==3 or not str(exc).startswith(('Affinity ', 'Dissolved activity ',
                                                   'Activity or ionic strength')):
                raise
            corrections.append(str(exc))
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                seed = predictor(check, trial, result)
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            raise ValueError('Trace predictor failed') from exc
        result,stats = node.solve(initial_guess(binding,trial,seed),same_domain_guess=True)
