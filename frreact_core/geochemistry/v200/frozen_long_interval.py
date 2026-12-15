"""Certified terminal tail for a long, open, frozen transport interval."""
import numpy as np
from scipy.sparse.linalg import splu


class FrozenLongInterval:
    """Use the same graph when the remaining homogeneous transient is negligible.

    For a Metzler transport generator A, a positive y with -A y >= rate*y
    bounds the homogeneous propagator in the y-weighted infinity norm.
    The outlet uses the time integral of the actual evolving inventory.
    """

    def __init__(self, generator):
        self.operator = generator
        self.lu = splu((-generator).tocsc())
        self.weight = self.lu.solve(np.ones(generator.shape[0]))
        if np.any(~np.isfinite(self.weight) | (self.weight <= 0)):
            raise ValueError('The frozen graph has no positive finite draining-time bound')
        self.decay = float(np.min((-(generator @ self.weight))/self.weight))
        if not np.isfinite(self.decay) or self.decay <= 0:
            raise ValueError('The frozen graph cannot certify terminal decay')

    def integrate(self, c, forcing, dt, outlet_rate, face_rates=None):
        steady = self.lu.solve(forcing)
        initial_deviation = c - steady
        bound = (np.max(np.abs(initial_deviation)/self.weight[:,None],axis=0)
                 * self.weight.max() * np.exp(-self.decay * dt))
        scale = np.maximum(np.max(np.abs(c),axis=0),np.max(np.abs(steady),axis=0))
        if np.any(~np.isfinite(steady)) or np.any(bound > 64 * np.finfo(float).eps * scale):
            return None
        integral = dt*steady + self.lu.solve(initial_deviation)
        outlet = outlet_rate @ integral
        boundary = () if face_rates is None else face_rates @ integral
        return steady, outlet, boundary, float(np.max(bound))
