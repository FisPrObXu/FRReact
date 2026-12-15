"""Numerical colour coordinates for continuous VTK fields. Never change the input."""
from dataclasses import dataclass
import numpy as np


def tick_format(lo: float, hi: float) -> str:
    """Use the shortest common precision that distinguishes neighbouring ticks."""
    ticks = np.linspace(lo, hi, 5)
    for digits in range(4, 18):
        fmt = f"%.{digits}g"
        if len({fmt % t for t in ticks}) == len(ticks):
            return fmt
    return "%.17g"


@dataclass
class DisplayScale:
    values: np.ndarray
    limits: tuple[float, float]
    original: tuple[float, float] | None
    log: bool
    masked: int
    note: str
    constant: bool


def display_scale(array: np.ndarray, log: bool, *, delta: bool = False) -> DisplayScale:
    finite = np.isfinite(array)
    note = ""
    if log and not np.any(finite & (array > 0)):
        note = "无有限正值，已使用线性显示"
        log = False
    valid = (finite & (array > 0)) if log else finite
    count = int(np.count_nonzero(valid))
    if not count:
        return DisplayScale(np.full_like(array, -1., dtype=float), (0., 1.), None,
                            False, array.size, "无有限值", False)
    raw = array[valid]
    bounds = (float(raw.min()), float(raw.max()))
    plotted = np.log10(raw) if log else (raw - bounds[0] if delta else raw)
    lo, hi = float(plotted.min()), float(plotted.max())
    constant = hi == lo
    if constant:
        # Pad only inside the mapper. Do not put fictitious extremes on a legend.
        pad = max(abs(lo) * .01, 1e-12)
        lo, hi = lo - pad, hi + pad
    missing = array.size - count
    if missing:
        values = np.full(array.shape, lo - .1 * (hi - lo))
        values[valid] = plotted
        note += f" · 隐去 {missing} 个" + ("非正或非有限值" if log else "非有限值")
    else:
        values = plotted.reshape(array.shape) if log or delta else array
    return DisplayScale(values, (lo, hi), bounds, log, missing, note, constant)
