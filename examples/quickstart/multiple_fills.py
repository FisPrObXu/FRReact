"""Analytical checks of site selection, shared volume and class-wise redistribution."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"frreact_core"))
from geochemistry.v250.class_material import MaterialState
from geochemistry.v250.class_precipitation import _solve_shared_capacity
from geochemistry.v250.interface_domains import Layout
from geochemistry.v250.multisite import ReactionOwners

PL = 1.e-15
VM = 1.e-4
MOL = PL/VM


def fixture(free, *, weight=None, priority=None, body=0., film=0., parent=0.):
    """One mobile cell with a pore, any number of cleared fills and an optional film."""
    n = len(free)
    ids = ('2', '3', '1', *map(str, range(4, n+3)), '99')
    phases = ('flexible', 'rock', 'second', 'film', 'parent')
    pore = np.array([[body, 0., *free, film]]) * PL
    volume = pore.copy()
    volume[0, 0] += parent*PL
    initial = np.zeros((*volume.shape, len(phases)))
    initial[0, 0, 4] = parent*MOL
    weights = np.zeros(initial.shape[1:])
    weights[:2, [0, 1, 2]] = 1.
    weights[2:-1, 0] = weights[2:-1, 2] = weight if weight is not None else 1.
    weights[-1, 3] = 1.
    order = np.where(weights > 0, 0, -1)
    order[2:-1, 0] = order[2:-1, 2] = priority if priority is not None else 1
    mat = MaterialState(ids, phases, volume, np.full(len(phases), VM), pore, initial,
                        np.zeros_like(initial), volume.copy(), np.ones_like(weights, bool),
                        np.ones_like(weights, bool), order, weights, (), np.full(len(ids), 3.),
                        np.ones(len(ids)), initial.copy())
    cells = np.arange(int(film > 0))
    layout = Layout(cells, np.ones(len(cells)), np.ones(1+len(cells))*PL, np.ones(len(cells)))
    return ReactionOwners.from_material(mat, layout, '99')


def example():
    rows = []
    def check(name, owners, request, expected):
        shared = owners.shared_body_capacity()
        original = owners.stock().copy()
        returned = np.asarray(request, float)*MOL
        result = owners.redistribute_stock(returned)
        np.testing.assert_array_equal(owners.stock(), original)
        np.testing.assert_allclose(result.sum(axis=(0,1))/MOL, returned.sum(axis=0)/MOL, atol=1e-10, rtol=0)
        actual = result[0].sum(axis=1)/MOL
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        _, _, balance = shared.balance(returned)
        if np.any(balance/PL < -1e-10):
            raise AssertionError('negative remaining shared volume')
        rows.append(dict(case=name, expected_pL=expected, measured_pL=actual.tolist(),
                         max_abs_error_pL=float(np.max(np.abs(actual-expected)))))

    def growth(x):
        return [[x, 0, 0, 0, 0]]

    check('single', fixture([20], body=5), growth(10), [5,0,5,0])
    check('two fills', fixture([20,30,50]), growth(50), [0,0,10,15,25,0])
    check('three fills', fixture([4,8,12,16]), growth(10), [0,0,1,2,3,4,0])
    check('weight', fixture([10,10], weight=[1,3]), growth(8), [0,0,2,6,0])
    check('priority', fixture([10,10], priority=[2,1]), growth(8), [0,0,0,8,0])
    check('saturation', fixture([1,9], weight=[100,1]), growth(6), [0,0,1,5,0])
    owners = fixture([1,3])
    def trial(target):
        return dict(stock_mol=np.array(growth(max(0., 6.-target[0,0])))*MOL)
    limited, _, _ = _solve_shared_capacity(owners.shared_body_capacity(), trial(np.zeros((1,5))), trial)
    check('excess retained in solution', owners, limited['stock_mol']/MOL, [0,0,1,3,0])
    check('competition', fixture([2,4], body=2), [[3,2,3,0,0]], [2,0,2,4,0])
    check('dissolution', fixture([2,4], body=1, parent=3), [[6,3,0,0,1]], [4,0,2,4,0])
    check('separate film', fixture([1,3], film=2), [[4,0,0,0,0],[0,0,0,2,0]], [0,0,1,3,2])
    return rows


if __name__ == '__main__':
    print(json.dumps(example(), indent=2, allow_nan=False))
