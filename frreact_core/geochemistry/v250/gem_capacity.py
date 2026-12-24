"""Two reversible pure solids on one wetted support at one tabulated T,P.

At a binding volume limit, each present pure phase has equal omPH / V.
Redistribute the two native upper bounds until this condition holds. Trial
amounts are never edited. The DBR contains both solid and aqueous totals.
"""
import math

import numpy as np
from scipy.optimize import brentq

from .capacity_extension import complete_masks
from .class_precipitation import SharedBodyCapacity
from .gem_system import parse, require, verified
from .gem_amounts import audit_dbr, phase_species


def solve_pair(node, binding, trial, phases, previous_mol, free_m3):
    system, payload = verified(binding)
    require(binding["sha256"]==node.identity["system_sha256"] and
            binding["mode"]==node.mode, "Different native chemistry")
    _, dch = parse(payload["dch"],"dch")
    require(dch["TKval"]==[trial["TK"]] and dch["Pval"]==[trial["P"]],
            "Require a single tabulated support volume at the requested T,P")
    require(len(phases)==len(set(phases))==2, "Specify two different pure solids")
    species = phase_species(binding)
    solids = []
    for name in phases:
        found = [x for x in species if x["phase"]==name]
        require(len(found)==1 and found[0]["phase_class"]=="s", "Pure solid required")
        solids.append(found[0])
    indices = [x["index"] for x in solids]
    owners = [x["phase_index"] for x in solids]
    allowed = set(indices) | {x["index"] for x in species if x["phase_class"]=="a"}
    require(all(x==0 for x in trial["dll"]) and all(
        x>0 if i in allowed else x==0 for i,x in enumerate(trial["dul"])),
        "Unexpected phase permissions or fixed stocks")
    vm = np.array([dch["V0"][j] for j in indices])
    previous = np.asarray(previous_mol,dtype=float)
    require(previous.shape==(2,) and np.isfinite(previous).all() and min(previous)>=0
            and np.isfinite(vm).all() and min(vm)>0 and math.isfinite(free_m3) and free_m3>=0,
            "Invalid previous inventory or available volume")
    capacity = float(free_m3+previous@vm)
    require(math.isfinite(capacity) and all(trial["dul"][i]*v>=capacity for i,v in zip(indices,vm)),
            "A second independent solid cap requires a different active set")
    aqueous = trial["bIC"]
    total = [math.fsum([v]+[s["coefficients"][k]*n for s,n in zip(solids,previous)])
             for k,v in zip(system["components"],aqueous,strict=True)]
    trial = dict(trial,bIC=total)
    shared=complete_masks(SharedBodyCapacity(previous[None,:],
              np.array([[previous*vm,np.zeros(2)]]),np.array([[free_m3,0.]]),
              np.zeros((1,2,2),bool),vm),np.ones((1,1)),np.ones((1,2)))
    eps = 96*np.finfo(float).eps*capacity
    solves=0
    def evaluate(fraction=None, budget=capacity):
        nonlocal solves
        bonds = trial["dul"].copy()
        if fraction is not None:
            for i,bound in zip(indices,budget*np.array([fraction,1.-fraction])/vm):
                bonds[i]=float(bound)
        solves+=1
        out, info = node.solve(dict(trial,dul=bonds),same_domain_guess=False)
        require(out["TK"]==trial["TK"] and out["P"]==trial["P"]
                and out["NodeHandle"]==trial["NodeHandle"] and out["dll"]==trial["dll"]
                and np.allclose(out["dul"],bonds,atol=0,rtol=1e-14)
                and np.allclose(out["bIC"],trial["bIC"],atol=0,rtol=1e-14)
                and all(0<=x and (i in allowed or x==0) for i,x in enumerate(out["xDC"])),
                "Native trial changed input or phase permissions")
        stock = np.array([out["xDC"][i] for i in indices])
        stability = np.array([out["omPH"][j] for j in owners])
        require(np.isfinite(stability).all() and np.isfinite(stock).all(), "Invalid pair")
        # Normalizing to the smaller molar volume makes the residual dimensionless.
        residual = float(min(vm)*(stability[0]/vm[0]-stability[1]/vm[1]))
        return residual,out,stock,stability,info
    parent = node.dump()
    try:
        result = evaluate()
        unconstrained = float(result[2]@vm)
        fraction = None
        if unconstrained>capacity:
            if capacity==0 or evaluate(0.)[0]<=0:
                fraction=0.
            elif evaluate(1.)[0]>=0:
                fraction=1.
            else:
                fraction=brentq(lambda f:evaluate(f)[0],0.,1.,xtol=1e-13,maxiter=80)
            result=evaluate(fraction)
        residual,out,stock,stability,info=result
        released,used,remaining=shared.balance(stock[None,:])
        margin=float(remaining[0,0])
        # Re-solve on the feasible side if DBR decimal serialization rounded
        # a bound outwards. No modification of the result or physical volume.
        if fraction is not None and (margin<0 or capacity<stock@vm):
            residual,out,stock,stability,info=evaluate(fraction,capacity-eps/2)
            released,used,remaining=shared.balance(stock[None,:])
            margin=float(remaining[0,0])
        require(margin>=0 and capacity>=stock@vm and abs(margin-(capacity-stock@vm))<=eps,
                "Common volume mismatch")
        if fraction is not None and capacity>0:
            require(abs(margin)<=eps,"Unfilled active volume")
            price=max(stability/vm)
            require(price>=0 and np.all(abs((price*vm-stability)[stock>0])<=1e-7),
                    "Inconsistent volume shadow prices")
        else:
            price=None
        audit=audit_dbr(binding,out)
        require(all(abs(audit["bIC_minus_species_mol"][k])<=1e-12+1e-11*abs(n)
                    for k,n in zip(system["components"],trial["bIC"],strict=True)),
                "Native species do not close")
        return out,dict(phases=list(phases),volume_m3_mol=vm.tolist(),stock_mol=stock.tolist(),
                previous_mol=previous.tolist(),capacity_m3=capacity,free_before_m3=free_m3,
                aqueous_bIC_mol=aqueous,total_bIC_mol=total,
                unconstrained_m3=unconstrained,released_m3=float(released[0,0]),
                occupied_m3=float(used[0,0]),remaining_m3=margin,
                stability_log10=stability.tolist(),price_log10_mol_m3=None if price is None else float(price),
                first_fraction=fraction,normalized_gap=residual,solves=solves,
                residual_mol=audit["bIC_minus_species_mol"],native=info)
    except BaseException:
        node.load(parent)
        raise
