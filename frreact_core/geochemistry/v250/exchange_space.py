"""Single reversible pure phase on one wetted support. Volumes in m³ per cell."""
import numpy as np

from .capacity_extension import complete_masks
from .class_precipitation import SharedBodyCapacity, Limits
from .gem_system import require


class Space:
    def __init__(self, model, cell, prior):
        spec = model["space"]
        vm = np.array([spec["calcite_m3_mol"]], dtype=float)
        initial = model["initial_calcite_mol"][cell]
        self.total = spec["free_m3"][cell] + initial*vm[0]
        self.upper = self.total/vm[0]
        self.spacing = 96*np.finfo(float).eps*self.total
        free = self.total - prior*vm[0]
        require(free >= -self.spacing,"Accepted inventory exceeds the support")
        self.shared = complete_masks(SharedBodyCapacity(
            np.array([[prior]]), np.array([[[prior*vm[0]],[0.]]]),
            np.array([[max(free,0.),0.]]), np.zeros((1,2,1),bool), vm),
            np.ones((1,1)), np.ones((1,1)))

    def limits(self):
        # Empty film list. Native RM uses the coupled volume shadow price.
        return Limits((),(),np.empty(0),np.empty((1,0)),np.empty((1,0)),self.shared)

    def verify(self, stock):
        released, used, left = self.shared.balance(np.array([[stock]]))
        margin = float(left[0,0])
        require(margin >= -self.spacing and
                abs(self.total - stock*self.shared.molar_volume[0] - margin) <= self.spacing,
                "Solid volume infeasible or inconsistent with inherited inventory")
        return dict(free_before_m3=float(self.shared.available_m3[0,0]),
                    released_m3=float(released[0,0]), occupied_m3=float(used[0,0]),
                    remaining_m3=margin, upper_mol=float(self.upper),
                    at_capacity=bool(margin <= np.sqrt(np.finfo(float).eps)*self.total))
