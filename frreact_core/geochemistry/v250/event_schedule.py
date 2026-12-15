"""Compact, elapsed-time schedule for repeated hydrothermal boundary conditions."""

import math


def same_conditions(left, right):
    return all(left[key] == right[key] for key in (
        'feed', 'temperature_C', 'absolute_pressure_Pa', 'driving_Pa',
    ))


class CycleSchedule:
    """Index repeated stages without materializing all cycles.

    The supplied stages must have passed the history validator. If adjacent
    identical stages were merged, also join an identical end/start pair so
    a cycle boundary alone cannot introduce a new reaction update.
    """

    def __init__(self, stages, repetitions, *, merge_wrap):
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError('周期重复次数必须是正整数')
        self.stages = tuple(stages)
        self.repetitions = repetitions
        self.offsets = (0., *(math.fsum(event['duration_s'] for event in self.stages[:i])
                              for i in range(1, len(self.stages) + 1)))
        self.period_s = self.offsets[-1]
        try:
            self.end_s = self.period_s * repetitions
        except OverflowError as error:
            raise ValueError('重复历史的总时长超出计时精度') from error
        if (not math.isfinite(self.end_s) or
                min(s['duration_s'] for s in self.stages) <= 2 * math.ulp(self.end_s)):
            raise ValueError('重复历史的总时长无法分辨最短阶段')
        size = len(self.stages)
        self.wrap = repetitions > 1 and merge_wrap and same_conditions(self.stages[-1], self.stages[0])
        self.count = (repetitions * (size - 1) + 1) if self.wrap else repetitions * size

    def info(self):
        return dict(repetitions=self.repetitions, period_s=self.period_s,
                    duration_s=self.end_s, stages_executed=self.count)

    def event_at(self, index):
        """Return (event, elapsed-start, elapsed-end) for a zero-based index."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        size = len(self.stages)
        if self.wrap and size == 1:
            event = dict(self.stages[0], duration_s=self.end_s, cycle_first=1,
                         cycle_last=self.repetitions)
            return event, 0., self.end_s
        if self.wrap and index:
            cycle, within = divmod(index - 1, size - 1)
            within += 1
        else:
            cycle, within = divmod(index, size)
        start = cycle * self.period_s + self.offsets[within]
        next_cycle, next_within = divmod(within + 1, size)
        end_cycle = cycle + next_cycle
        joined = self.wrap and next_cycle and end_cycle < self.repetitions
        if joined:
            next_within = 1
        end = end_cycle * self.period_s + self.offsets[next_within]
        event = dict(self.stages[within], duration_s=end-start,
                     cycle_first=cycle+1, cycle_last=cycle+1+int(joined))
        return event, start, end
