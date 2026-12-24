"""Numerical stopping rules for explicitly versioned GEMS CT requests.

The layers are deliberately separate and must not be conflated:
* AFFINITY is the native solid-affinity/complementarity acceptance limit
  in log10 units (``sign_error < 0.01`` for the current profile).
  It is not a deadband on kinetic fluxes or an IPM stopping criterion.
* LINEAR is the relative residual/update target for distributed refinement and
  row-owner transport (1e-10).  ``small_update`` uses it componentwise without
  an absolute zero floor, so trace solutes are judged relatively.
* BACKWARD is the local scaled equation backward-error limit (1e-9).
* VOLUME is the bounded-v1 free-pore ledger slack relative to available space
  (1e-8); strict requests retain binary64 EPS.
* ROOT is the coarse bracket tolerance used during constrained searches.
"""
import os
import numpy as np

BOUNDED = 'bounded-v1'
LINEAR = 1.e-10
VOLUME = 1.e-8
ROOT = 1.e-9
AFFINITY_NEGATIVE_PROOF = 1.e-7  # sufficient negativity for a binary64 capacity proof
_AFFINITY_PROFILE = os.environ.get("FRREACT_GEMS_AFFINITY", "1e-2")
if _AFFINITY_PROFILE not in ("0.01", "1e-2", "1e-3", "1e-7"):
    raise ValueError("Unknown GEMS affinity profile; use 1e-2, 1e-3 or 1e-7")
AFFINITY = float(_AFFINITY_PROFILE)
AFFINITY_SEARCH = (1.e-7 if os.getenv("FRREACT_GEMS_SEARCH") == "historical" else AFFINITY)
# Exported pH compared with independently reconstructed activity, in pH units.
# An FRReact output-consistency tolerance, not a GEMS solver parameter.
PH_EXPORT = 1.e-5 if os.getenv("FRREACT_GEMS_IPM") == "historical" else 1.e-4
GEMS_NATIVE_DK = 1.e-6  # pinned GEMS3K 5.4.1 ms_multi_diff.cpp
GEMS_NATIVE_DHB = 1.e-13
BACKWARD = 1.e-9
STATIC_BATH_DIAGONAL = 'fsum-v1'


def bounded(model):
    name = model.get('numerics', 'strict')
    if name not in ('strict', BOUNDED):
        raise ValueError('Unknown GEMS CT numerical controls '+str(name))
    return name == BOUNDED


def darcy_profile(plan):
    """Bind the tested aggregation rule to newly prepared strict finite-redox plans."""
    from .gem_redox import BASIS
    if plan.get('table', {}).get('balance_basis') == BASIS and not bounded(plan['model']):
        return dict(version=1, threshold=0.05, physical_constant=True)
    return None


def darcy_controls(plan):
    """A frozen request without the profile must reproduce the original solve."""
    if 'darcy_gamg' not in plan:
        return None
    profile = plan['darcy_gamg']
    expected = darcy_profile(plan)
    if (expected is None or profile != expected or
            any(type(profile[k]) is not type(v) for k, v in expected.items())):
        raise ValueError('Unknown Darcy GAMG profile')
    return profile['threshold'], profile['physical_constant']


def static_bath_controls(plan):
    """Only new strict plans opt in to the same interpolation for the A0 potential."""
    if 'static_bath_gamg' not in plan:
        return None
    profile = plan['static_bath_gamg']
    if (darcy_controls(plan) is None or profile != plan['darcy_gamg'] or
            any(type(profile[k]) is not type(v) for k, v in plan['darcy_gamg'].items())):
        raise ValueError('Unknown initial storage GAMG profile')
    return profile['threshold'], profile['physical_constant']


def static_bath_fsum(plan):
    """Keep the original accumulation order for previously registered plans."""
    if 'static_bath_diagonal' not in plan:
        return False
    if static_bath_controls(plan) is None or plan['static_bath_diagonal'] != STATIC_BATH_DIAGONAL:
        raise ValueError('Unknown initial storage diagonal profile')
    return True


def transient_storage_controls(plan):
    """Opt in separately for the Newton pressure increment after transport."""
    if 'transient_storage_gamg' not in plan:
        return None
    profile = plan['transient_storage_gamg']
    if (not static_bath_fsum(plan) or profile != plan['static_bath_gamg'] or
            any(type(profile[k]) is not type(v) for k, v in plan['static_bath_gamg'].items())):
        raise ValueError('Unknown transient storage GAMG profile')
    return profile['threshold'], profile['physical_constant']


def reference_controls(plan):
    """Preserve the old reference field solve unless the request explicitly opts in."""
    if 'reference_gamg' not in plan:
        return None
    profile = plan['reference_gamg']
    expected = darcy_profile(plan)
    if (transient_storage_controls(plan) is None or profile != expected or
            any(type(profile[k]) is not type(v) for k, v in expected.items())):
        raise ValueError('Unknown reference field GAMG profile')
    return profile['threshold'], profile['physical_constant']


def small_update(before, after):
    """Componentwise test, including trace solutes. No absolute zero floor."""
    return bool(np.isfinite(after).all() and np.isfinite(before).all() and
                (np.abs(after-before) <= LINEAR*np.maximum(np.abs(before),np.abs(after))).all())


# Version the local chemical subspace separately from pressure solver controls.
LOCAL_BASIS = 'finite-local-IC-v1'
TRACE_TRANSPORT = 'finite-transport-pow2-v1'


def trace_transport(plan):
    """Only newly issued strict finite-redox requests opt in."""
    if 'trace_transport' not in plan:
        return False
    if (plan['trace_transport'] != TRACE_TRANSPORT or not local_basis(plan)
            or bounded(plan['model'])):
        raise ValueError('Invalid trace transport profile')
    return True


def local_basis(plan):
    """Replay earlier frozen plans with their original washout assembly."""
    if 'local_basis' not in plan:
        return False
    from .gem_redox import BASIS
    if plan['local_basis'] != LOCAL_BASIS or plan['table'].get('balance_basis') != BASIS:
        raise ValueError('Invalid finite contact basis')
    return True


# Fixed-period comparisons keep the nominal daily transport resolution.
# No key is added to adaptive requests (including existing production jobs).
SUBDAY_PERIODS_S = (3*3600, 6*3600, 12*3600)
FIXED_PERIODS_S = SUBDAY_PERIODS_S + tuple(int(d*86400) for d in (1,2,4,8,16,32,64,128,182.625))


def fixed_clock(plan, period_s):
    from .gem_redox import BASIS
    from transport_runtime.contract import LIMITS
    if plan.get('table',{}).get('balance_basis')!=BASIS or bounded(plan['model']):
        raise ValueError('固定耦合步仅用于严格精度的有限氧化还原实验')
    if type(period_s) is not int or period_s not in FIXED_PERIODS_S:
        raise ValueError('请选择有效的固定耦合步')
    # Only the explicit subdaily comparison profile is independent of the
    # adaptive controller's one-day floor. Keep existing request hashes intact.
    subday=period_s in SUBDAY_PERIODS_S
    if not subday and not LIMITS['minimum_s']<=period_s<=LIMITS['maximum_s']:
        raise ValueError('请选择有效的固定耦合步')
    steps=plan['steps']
    if type(steps) is not int or steps<2 or (steps*period_s)%86400:
        raise ValueError('固定耦合步无法保持模型的每日输运子步数')
    substeps=steps*period_s//86400
    if substeps<2:
        raise ValueError('每次耦合至少需要两个输运子步，请选择更长间隔')
    if substeps>2**31-1:
        raise ValueError('固定耦合步的输运子步数过大')
    return dict(version=2 if subday else 1,interval_s=period_s,transport_substeps=substeps)


def coupling_clock(plan, kind, schedule):
    if 'coupling_clock' not in plan:
        return None
    profile=plan['coupling_clock']
    if kind!='history' or not isinstance(profile,dict) or not schedule:
        raise ValueError('固定耦合步须使用可编辑的模型阶段')
    expected=fixed_clock(plan,profile.get('interval_s'))
    if profile!=expected or any(type(v) is not int for v in profile.values()):
        raise ValueError('耦合时钟或输运子步与模型不一致')
    previous=0
    for i,s in enumerate(schedule,1):
        start,end=s.get('start_s'),s.get('end_s')
        if (type(start) not in (float,int) or start!=previous
                or type(end) not in (float,int) or end-previous<86400
                or (end-previous)%profile['interval_s']):
            raise ValueError(f'阶段 {i} 历时不能被固定耦合步整除，请修改历时或选择自适应')
        previous=end
    return expected
