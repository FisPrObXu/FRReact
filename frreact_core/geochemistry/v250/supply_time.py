"""Physical intervals shared by the supply scheduler, submission and native driver."""
import math


def batch_intervals(remaining, target, limit):
    """Schedule full target steps and a final partial step, when there is room."""
    intervals = []
    for _ in range(limit):
        available = remaining - math.fsum(intervals)
        if available <= max(1e-10, 4 * math.ulp(remaining)):
            break
        interval = min(target, available)
        intervals.append(interval)
        if interval == available:
            break
    return intervals


def explicit_intervals(values, duration, count):
    if (not isinstance(values, (list, tuple)) or len(values) != count
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)):
        raise ValueError('耦合步长表须包含指定数量的正有限时间间隔')
    intervals = [float(v) for v in values]
    if not math.isclose(math.fsum(intervals), duration, rel_tol=0, abs_tol=4 * math.ulp(duration)):
        raise ValueError('各耦合步长之和须等于事件历时')
    return intervals
