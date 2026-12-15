"""Storage boundary and component bookkeeping."""
from dataclasses import replace
import json
from math import fsum
import os
from pathlib import Path

import numpy as np


from geochemistry.v250 import charge_policy, class_charge, directed_faces, interface_storage
from geochemistry.v250.class_hydraulics import ClassFlow
from geochemistry.v250.interface_domains import Layout
from project_results.store import _path_lock

ADVECTIVE_ONLY_STORAGE = 'advective-dose-only/1'


def storage_boundary(data, flow, *, face_conductance=None):
    """Keep Darcy feed; optionally exclude the additional pressure bath."""
    policy = data.get('storage_boundary')
    if policy is None:
        pressure = data['config']['chemistry']['fluids'][data['feed']]['absolute_pressure_Pa']
        recipe = data['vectors'][data['feed']]
    elif policy==ADVECTIVE_ONLY_STORAGE:
        pressure, recipe = None,None
    else:
        raise ValueError('Unknown research storage boundary')
    return interface_storage.storage_edges(flow,pressure is not None,face_conductance=face_conductance),pressure,recipe



def boundary_components(result):
    outward = result.connected_outward_kg > 0.
    return -result.boundary_components_mol[~outward].sum(axis=0), result.boundary_components_mol[outward].sum(axis=0)



