"""One shared wetted volume, finite pure solids and a single isothermal liquid.

For a common wetted pool, the inequality is linear in final solid moles.
Add lambda * V to the solid chemical potentials in an auxiliary native
problem. The multiplier has units J/m³. It is not a pressure input.
"""
from copy import deepcopy
from math import fsum, log, isfinite
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

from .class_precipitation import SharedBodyCapacity
from .capacity_extension import complete_masks
from .gem_node import GemNode
from .gem_aqueous import build_liquid
from .gem_amounts import audit_dbr
from .gem_finite import check_pure_duals
from . import gem_numerics as controls
from .gem_system import fingerprint, require


class UnresolvedVolume(ValueError):
    """Keep diagnostics separate from the accepted state."""
    def __init__(self, trace):
        self.trace=trace
        super().__init__("Unresolved active volume")


def constrained_table(table,price):
    require(isfinite(price) and price>=0,"Invalid volume multiplier")
    doc=deepcopy(table)
    for row in doc["species"]:
        if row["state"]=="Solid":
            row["G_J_mol"]+=price*row["V_m3_mol"]
    doc["constraint"]=dict(base=fingerprint(table),lambda_J_m3=price)
    return doc


def solve_shared(template,table,fluid,previous,only_dissolve,free_m3,directory,*,
                 background="NaCl",convergence=4.e-11):
    """Independent equilibrium trials. No parent DBR or solid amounts are edited."""
    rows={r["key"]:r for r in table["species"] if r["state"]=="Solid"}
    phases=list(previous)
    require(phases and set(phases)<=set(rows) and set(only_dissolve)<=set(phases),
            "Missing solid or permission")
    stock=np.array([previous[k] for k in phases],dtype=float)
    vm=np.array([rows[k]["V_m3_mol"] for k in phases])
    require(np.isfinite(stock).all() and stock.min()>=0 and np.isfinite(vm).all() and
            vm.min()>0 and isfinite(free_m3) and free_m3>=0 and
            all(previous[k]>0 for k in only_dissolve),"Invalid solid budget")
    bulk=fluid.copy()
    for k,n in previous.items():
        for e,a in rows[k]["atoms"].items():
            if (e!="O" or "O" in fluid) and n:
                bulk[e]=bulk.get(e,0.)+a*n
    size=len(stock)
    shared=complete_masks(SharedBodyCapacity(stock[None,:],
        np.array([[stock*vm,np.zeros_like(vm)]]),np.array([[free_m3,0.]]),
        np.zeros((1,2,size),bool),vm),np.ones((1,1)),np.ones((1,size)))
    limit=free_m3+fsum(stock*vm)
    require(limit>0,"No positive support volume")
    eps=96*np.finfo(float).eps*limit
    trace=[]
    def run(price,path):
        doc=constrained_table(table,price)
        binding=build_liquid(template,path,doc,bulk,phases,background=background,convergence=convergence)
        with GemNode(binding) as node:
            require(hasattr(node.lib,"fr_gem_values"),"Native DBR doubles required")
            q=node.dump()
            for k in only_dissolve:
                q["dul"][node.system["species"].index(rows[k]["label"])]=previous[k]
            out,stats=node.solve(q)
            dual=check_pure_duals(binding,q,out)
            sign=max(d["sign_residual"] for d in dual.values())
            require(sign<controls.AFFINITY,"Pure-phase complementarity failed")
            balances=audit_dbr(binding,out)
            require(all(abs(x)<=1e-12+1e-11*abs(balances["system_mol"][e])
                        for e,x in balances["bIC_minus_species_mol"].items()),"Native mass balance")
            final=np.array([out["xPH"][node.system["phases"].index(rows[k]["label"])] for k in phases])
            released,used,margin=(float(x[0,0]) for x in shared.balance(final[None,:]))
            gap=limit-fsum(vm*final)
            require(abs(margin-gap)<=eps,"Inconsistent volume ledger")
            report=dict(lambda_J_m3=price,remaining_m3=margin,independent_m3=gap,
                        used_m3=used,released_m3=released,max_sign_residual=sign,
                        native=stats,system=binding["sha256"])
            trace.append(report)
            return min(margin,gap),dict(snapshot=node.snapshot(0,"mobile"),trial=q,
                phases=phases,initial_mol=previous,stock_mol=dict(zip(phases,final.tolist())),
                base_table=fingerprint(table),total_mol=bulk,fluid_mol=fluid,
                free_m3=free_m3,capacity_m3=limit,roundoff_m3=eps,volume=report,
                dual=dual,shift_log10={k:price*v/(8.31451*table["T_K"]*log(10.))
                                      for k,v in zip(phases,vm.tolist())})
    def gap(price):
        with TemporaryDirectory() as tmp:
            return run(price,tmp)[0]
    lo=hi=0.
    if gap(0.)<0:
        hi=8.31451*table["T_K"]/max(vm)
        for _ in range(40):
            if gap(hi)>=0:
                break
            lo,hi=hi,2*hi
        else:
            raise ValueError("Unable to bracket the active volume")
        for _ in range(72):
            mid=.5*(lo+hi)
            if not lo<mid<hi:
                break
            residual=gap(mid)
            if residual<0:
                lo=mid
            else:
                hi=mid
                if residual<=eps/2:
                    break
    margin,answer=run(hi,Path(directory))
    if margin<0 or (hi>0 and max(answer["volume"][k] for k in
            ("remaining_m3","independent_m3"))>eps):
        raise UnresolvedVolume(trace)
    answer["trace"]=trace
    return answer
