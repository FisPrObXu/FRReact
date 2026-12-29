"""Plan a CT interval on the exact values of the registered clocks.

Binary64 seconds remain the on-disk and solver interface. Use exact ratios
while comparing bounds, then choose one representable absolute endpoint.
"""
from dataclasses import dataclass
from fractions import Fraction
import math


VERSION = 'ct-step-clock/1'


def _exact(value):
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError('Expected finite nonnegative CT seconds')
    return Fraction(value)


def _floor(value):
    rounded = float(value)
    return math.nextafter(rounded, -math.inf) if rounded > value else rounded


def _ceil(value):
    rounded = float(value)
    return math.nextafter(rounded, math.inf) if rounded < value else rounded


def valid_gap(start, end, minimum, *, strict=False):
    """Passage control requires a full minimum even at registered events."""
    gap = _exact(end) - _exact(start)
    tolerance = 0 if strict else 4 * Fraction(math.ulp(end))
    return gap > 0 and gap >= _exact(minimum) - tolerance


def restored_request(wanted, start, end, measured, limits, *, short_tail=False):
    """Old controllers sometimes copied a measured event tail into next_s.

    Only repair a proposal tied to a verified measurement. Leave the accepted
    time and stored feedback untouched. Never clamp arbitrary user input.
    """
    low, high = limits['minimum_s'], limits['maximum_s']
    if low <= wanted <= high:
        return wanted
    if not (wanted == measured == end-start > 0 and 0 <= start < end):
        raise ValueError('Inconsistent CT restart duration')
    if wanted < low and (short_tail or valid_gap(start, end, low)):
        return low
    if high < wanted <= high + 4*math.ulp(end):
        return high
    raise ValueError('Invalid CT restart proposal')


def capped_end(start, wanted, maximum):
    """Fixed-duration probes have no stage tail to reserve."""
    t, dt, cap = map(_exact, (start, wanted, maximum))
    if not 0 < dt <= cap:
        raise ValueError('Invalid CT step proposal')
    end = min(float(t + dt), _floor(t + cap))
    if end <= start:
        raise ValueError('No representable CT step')
    return end


@dataclass(frozen=True)
class Step:
    start_s: float
    end_s: float
    requested_s: float
    boundary_s: float
    at_cap: bool

    @property
    def duration_s(self):
        return self.end_s - self.start_s

    def receipt(self):
        return dict(version=VERSION, requested_s=self.requested_s, boundary_s=self.boundary_s)


def plan(start, boundary, wanted, limits, *, reserve=True, strict_min=False):
    """Choose the nearest legal end, including the option to finish the stage.

    The feasible set consists of the exact event and an interval leaving
    room for a final step. Only legacy non-aligned runs permit a short tail.
    """
    t, stop, dt, low, high = map(_exact, (start, boundary, wanted,
                                         limits['minimum_s'], limits['maximum_s']))
    if not (t < stop and 0 < low <= dt <= high):
        raise ValueError('Invalid CT step proposal or boundary')
    remaining = stop - t
    # Retain the established tolerance for landing on a registered event.
    # Never extend the upper bound or change the registered event itself.
    tol = 4 * Fraction(math.ulp(boundary))
    if reserve and not valid_gap(start, boundary, limits['minimum_s'], strict=strict_min):
        raise ValueError('Remaining stage interval is shorter than the minimum coupling step')
    cap = _floor(t + high)
    lower = _ceil(t + low)
    upper = min(cap, _floor(stop - low)) if reserve else min(cap, boundary)
    if remaining <= high and (remaining <= dt + tol or lower > upper):
        end = boundary
    elif lower <= upper:
        end = min(upper, max(lower, float(t + dt)))
    else:
        raise ValueError('No representable step can preserve the stage bounds')
    if not start < end <= boundary or end - start > limits['maximum_s']:
        raise ValueError('Unrepresentable CT clock range')
    return Step(start, end, wanted, boundary, end == cap)


def partition(start, end, n):
    """Nest dyadic refinements, retaining all previously selected endpoints."""
    if type(n) is not int or n <= 0 or n & (n-1) or not _exact(start) < _exact(end):
        raise ValueError('Invalid dyadic CT interval')
    points = [start, end]
    while len(points)-1 < n:
        refined = [start]
        for a, b in zip(points, points[1:]):
            mid = float((Fraction(a) + Fraction(b)) / 2)
            if not a < mid < b:
                raise ValueError('CT clock cannot distinguish adjacent nodes')
            refined.extend((mid, b))
        points = refined
    return tuple(points)


def verify(interval, limits):
    """Rebuild the exact scheduling decision from its immutable inputs."""
    record = interval['time_plan']
    step = plan(interval['start_s'], record['boundary_s'], record['requested_s'], limits)
    if (step.receipt() != record or step.end_s != interval['end_s']
            or step.duration_s != interval['duration_s']):
        raise ValueError('Changed CT time plan')
    return step
