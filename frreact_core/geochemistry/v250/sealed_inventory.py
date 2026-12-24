"""Conservative operations on explicitly connected closed water networks."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .g1_transport import WATER_KG_PER_MOL


def diffusion_graph(size, left, right, conductance):
    """Build the symmetric graph Laplacian in m³/s."""
    conductance = np.asarray(conductance, float)
    if np.any(~np.isfinite(conductance) | (conductance <= 0)):
        raise ValueError('Closed diffusion requires finite positive face conductances')
    rows = np.concatenate((left, right, left, right))
    columns = np.concatenate((left, right, right, left))
    weights = np.concatenate((conductance, conductance, -conductance, -conductance))
    return coo_matrix((weights, (rows, columns)), shape=(size, size)).tocsr()


def group_totals(amounts, group, count):
    totals = np.zeros((count, amounts.shape[1]))
    np.add.at(totals, group, amounts)
    return totals


def diffuse(mobile, liquid, graph, seconds):
    """Advance aqueous solutes by implicit diffusion with no solvent flow."""
    if seconds <= 0 or not np.isfinite(seconds):
        raise ValueError('Closed diffusion requires positive finite elapsed time')
    if np.any(~np.isfinite(liquid) | (liquid <= 0)):
        raise ValueError('Closed diffusion requires positive liquid volumes')
    matrix = (diags(liquid) + seconds*graph).tocsc()
    result = mobile.copy()
    result[:,1:] = liquid[:,None]*splu(matrix).solve(mobile[:,1:])
    return result


def baseline(basis, mobile, bound, graph):
    count, group = connected_components(graph, directed=False)
    totals = group_totals(basis.elemental(mobile)[:,1:] + bound, group, count)
    return group, totals


def mixed_mobile(mobile, bound, liquid, group, inventory):
    """Reconstruct mixed aqueous amounts from the original component inventory."""
    count = len(inventory)
    weights = liquid / np.bincount(group, weights=liquid, minlength=count)[group]
    available = inventory - group_totals(bound, group, count)
    floor = 64*np.finfo(float).eps*np.abs(inventory[:,3:])
    if np.any(available[:,3:] < -floor):
        raise ValueError('Bound phases exceed the original connected water inventory')
    available[:,3:] = np.maximum(available[:,3:], 0.)
    result = np.empty_like(mobile)
    result[:,0] = np.bincount(group, weights=mobile[:,0], minlength=count)[group]*weights
    result[:,1:] = available[group]*weights[:,None]
    result[:,1:3] -= result[:,0,None]/WATER_KG_PER_MOL*np.array([2.,1.])
    return result
