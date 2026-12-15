"""Analytic volume allocation for three reactors with nested precipitation sites.

The pressure-independent response here is synthetic. The production capacity
solver receives a finite parent stock and a deterministic linear reaction law.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"frreact_core"))
from geochemistry.v250.class_precipitation import SharedBodyCapacity, _solve_shared_capacity


def example():
    # Volume unit 1 pL. Four phases in order: flexible, body only, weak
    # flexible, dissolving parent. Molar volumes in cubic metres per mole.
    unit = 1e-15
    vm = np.array([1., .5, 1., 1.])*1e-4
    stock = np.zeros((3, 4))
    stock[:, 3] = unit/vm[3]
    release = np.zeros((3, 2, 4))
    release[:, :, 3] = unit
    sites = np.broadcast_to([[True,True,True,False],[False,True,False,False]],(3,2,4))
    free = np.array([[4.75,1.75],[1.75,1.25],[1.75,.25]])*unit
    limits = SharedBodyCapacity(stock,release,free,sites,vm)
    parent = stock.copy()

    def trial(target):
        # Each trial starts from the same parent. Dissolution releases
        # 0.25 pL of body space and therefore 0.25 pL of total space.
        volume = np.maximum([2.,1.5,.35]-target[:,:3],0.)
        returned = stock.copy()
        returned[:,3] *= .75
        returned[:,:3] = volume*unit/vm[:3]
        return {"stock_mol":returned}

    first = trial(np.zeros_like(stock))
    result, prices, calls = _solve_shared_capacity(limits,first,trial)
    targets = limits.si_target(prices)
    released, occupied, remaining = limits.balance(result["stock_mol"])
    np.testing.assert_array_equal(parent,stock)
    np.testing.assert_array_equal(result["stock_mol"],trial(targets)["stock_mol"])
    # Compare pL and dimensionless targets, never unscaled microscopic amounts.
    # Tolerances here apply only to the analytic example.
    close = lambda x,y: np.testing.assert_allclose(x,y,atol=1e-7,rtol=0.,equal_nan=False)
    close(prices,[[0.,0.],[1.,0.],[.5,1.5]])
    close(targets,[[0.,0.,0.,0.],[1.,.5,1.,0.],[.5,1.,.5,0.]])
    close(released/unit,np.full((3,2),.25))
    close(occupied/unit,[[3.85,1.5],[2.,1.],[2.,.5]])
    close(remaining/unit,[[1.15,.5],[0.,.5],[0.,0.]])
    close(result["stock_mol"]*vm/unit,[[2.,1.5,.35,.75],[1.,1.,0.,.75],[1.5,.5,0.,.75]])
    if np.any(remaining < -96*np.finfo(float).eps*free):
        raise ValueError("Infeasible final allocation")
    return dict(response="linear synthetic",reactors=["free","total","total_and_body"],
                prices=prices.tolist(),targets=targets.tolist(),replays=calls,
                volumes_pL=(result["stock_mol"]*vm/unit).tolist(),
                remaining_pL=(remaining/unit).tolist())


if __name__=="__main__":
    print(json.dumps(example(),indent=2,allow_nan=False))
