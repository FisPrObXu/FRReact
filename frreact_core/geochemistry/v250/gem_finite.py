"""Single-point pure minerals in one liquid. Reject inconsistent native duals."""
from math import fsum, isclose, log

from .gem_system import check_node, parse, require, verified


def _table(binding, trial):
    system, payload = verified(binding)
    check_node(system, trial)
    _, d = parse(payload["dch"], "dch")
    _, ipm = parse(payload["ipm"], "ipm")
    require(d["TKval"] == [trial["TK"]] and d["Pval"] == [trial["P"]]
            and d["ccPH"] == ["a"] + ["s"]*(d["nPH"]-1)
            and d["nDCinPH"][1:] == [1]*(d["nPH"]-1)
            and d["ccDC"][d["nDCs"]:] == ["O"]*(d["nPH"]-1)
            and all(x == 0 for x in ipm["fDQF"] + ipm["YOF"] + ipm["lnGmf"])
            and all(x == 0 for x in trial["dll"]) and trial["dt"] == 0,
            "Expected static one-point unshifted pure phases with zero lower bounds")
    return d,ipm


def implied_upper(binding, trial, solid, element):
    """Prove the finite limit follows from a positive material balance.

    Only remove a redundant inequality from the initializer. Always resubmit
    the original constraints for the final native solve.
    """
    d,ipm = _table(binding, trial)
    i = d["ICNL"].index(element)
    j = d["DCNL"].index(solid)
    column = d["A"][i::d["nIC"]]
    limit = trial["dul"][j]
    require(j >= d["nDCs"] and d["ccIC"][i] == "f" and min(column) >= 0
            and column[j] > 0 and 0 < limit < ipm["DUL"][j]
            and 0 < trial["bIC"][i] <= column[j]*limit,
            "Solid bound is not implied by the element inventory")
    upper = trial["dul"].copy()
    upper[j] = ipm["DUL"][j]
    return dict(trial, dul=upper)


def initial_guess(binding, trial, seed):
    """Keep all input axes, constraints, TP and totals from the original trial."""
    d,_ = _table(binding, trial)
    check_node(binding["system"], seed)
    require(seed["NodeStatusCH"] in (2, 6) and seed["NodeHandle"] == trial["NodeHandle"]
            and seed["TK"] == trial["TK"] and seed["P"] == trial["P"]
            and len(seed["xDC"]) == d["nDC"]
            and all(isclose(a,b,rel_tol=1.e-14) for a,b in zip(seed["bIC"],trial["bIC"],strict=True))
            and all(0 <= n <= cap or isclose(n,cap,rel_tol=1.e-14)
                    for n,cap in zip(seed["xDC"],trial["dul"],strict=True)),
            "Initial guess must represent the same inventory within the original limits")
    return dict(trial, **{key:seed[key] for key in
                ("xDC","gam","xPH","omPH","uIC","bSP","bPS","xPA","mPS","vPS","rMB")})


def check_pure_duals(binding, trial, out):
    """Check log10 affinity from dimensionless duals against native omPH."""
    d,_ = _table(binding, trial)
    check_node(binding["system"], out)
    require(out["NodeStatusCH"] in (2,6)
            and all(out[k] == trial[k] for k in ("TK","P","NodeHandle","dt"))
            and all(isclose(a,b,rel_tol=1.e-14) for k in ("bIC","dll","dul")
                    for a,b in zip(out[k],trial[k],strict=True)),
            "Solver changed the finite inventory or bounds")
    result = {}
    for j in range(d["nDCs"],d["nDC"]):
        i = j-d["nDCs"]+1
        label = d["PHNL"][i]
        a = d["A"][j*d["nIC"]:(j+1)*d["nIC"]]
        dual = fsum(x*u for x,u in zip(a,out["uIC"],strict=True))
        om = (dual-d["G0"][j]/(8.31451*out["TK"]))/log(10.)
        n,cap = out["xDC"][j],trial["dul"][j]
        require(0 <= n and (n <= cap or isclose(n,cap,rel_tol=1.e-14))
                and isclose(n,out["xPH"][i],rel_tol=1.e-14), "Invalid pure stock "+label)
        require(abs(out["omPH"][i]-om) < 1.e-7,
                f"Inconsistent native affinity {label}: omPH={out['omPH'][i]}, dual={om}")
        gap = (0. if cap == 0 else max(om,0.) if n == 0 else
               max(-om,0.) if isclose(n,cap,rel_tol=1.e-14) else abs(om))
        result[label] = dict(log10_affinity=om,sign_residual=gap)
    return result
