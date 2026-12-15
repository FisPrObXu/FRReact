"""Reaction boundaries in elapsed physical time, independent of event rows."""
import math


def validate_period(period_s):
    if type(period_s) not in (int,float) or not math.isfinite(period_s) or not .001<=period_s<=3600.:
        raise ValueError('Reaction update interval must be between 0.001 and 3600 s')
    return float(period_s)


def windows(start_s, end_s, *, period_s=None, event_updates=1):
    if not 0<=start_s<end_s or not math.isfinite(end_s):
        raise ValueError('Invalid event window')
    if period_s is None:
        for index in range(event_updates):
            yield (start_s+(end_s-start_s)*(index/event_updates),
                   start_s+(end_s-start_s)*((index+1)/event_updates))
        return
    period_s=validate_period(period_s)
    # Snap values that are only different due to accumulation or the binary
    # representation of the physical update period.
    tolerance=8*math.ulp(max(end_s,period_s))
    tick=math.floor((start_s+tolerance)/period_s)+1
    left=start_s
    while tick*period_s < end_s-tolerance:
        right=tick*period_s
        yield left,right
        left=right
        tick+=1
    yield left,end_s
