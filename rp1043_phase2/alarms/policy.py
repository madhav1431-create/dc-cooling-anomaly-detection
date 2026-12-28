"""Causal alarm confirmation. One instance per chiller, no test labels or future data."""
from dataclasses import dataclass

import numpy as np


LIMITS = np.array([.8, .8, 3.])  # degrees F, degrees F, refrigeration tons
STRONG = .80


@dataclass(frozen=True)
class Decision:
    score: float
    warning: bool
    changing: bool
    bypass: bool
    count: int
    transition_confirmed: bool
    range_confirmed: bool


class Confirmation:
    """Replay either policy. Keep warning visible even when notification is pending."""

    def __init__(self, threshold, healthy_max, flow_center):
        self.threshold = float(threshold)
        self.healthy_max = float(healthy_max)
        self.center = np.asarray(flow_center, dtype=float).copy()
        if (not 0 <= self.threshold <= self.healthy_max <= 1 or self.center.shape != (2,)
                or not np.isfinite(self.center).all() or np.any(self.center <= 0)):
            raise ValueError("Expected two positive reference flows and ordered score limits")
        self.reset()

    def _clear(self):
        self.count = 0
        self.needed = 1
        self.peak = 0.
        self.confirmed = self.strict = False

    def reset(self):
        self.previous = None
        self._clear()

    def update(self, score, readings, times, run, first_row, segment):
        """Supply one valid, running, nonoverlapping window in targeted.channels.FIELDS order."""
        try:
            x = np.asarray(readings, dtype=np.float32)
            t = np.asarray(times, dtype=float)
            score = float(score)
            if (x.shape != (24, 23) or t.shape != (24,) or not 0 <= score <= 1
                    or not np.isfinite(x).all() or not np.isfinite(t).all()
                    or np.any((np.diff(t) < 5) | (np.diff(t) > 15))
                    or np.any((x[:, 6] < 1) | (x[:, 6] > 200))):
                raise ValueError("Invalid score or input window")
            if self.previous is not None:
                r, row, seg, end, means = self.previous
                if (run != r or first_row != row + 24 or segment != seg or not 5 <= t[0] - end <= 15):
                    self.reset()
            load = (x[:, 0] - x[:, 1]) * x[:, 8] / 24.
            signals = np.column_stack((x[:, 1], x[:, 2], load)).astype(float)
            avg = signals.mean(axis=0)
            changing = bool((signals.std(axis=0) > LIMITS).any() or
                            (self.previous is not None and (abs(avg - means) > LIMITS).any()))
            self.previous = (run, first_row, segment, t[-1], avg)
            flow = (1. - np.min(np.median(x[:, 7:9], axis=0) / self.center) - .03) / .03
            warning = score > self.threshold
            bypass = warning and bool(score >= STRONG or flow > self.threshold)
            if not warning:
                self._clear()
            else:
                if not self.count:
                    self.needed = 3 if changing else 1
                self.count += 1
                self.peak = max(score, self.peak)
                self.confirmed |= bypass or self.count >= self.needed
                self.strict |= bypass or (self.count >= max(2, self.needed)
                                          and self.peak > self.healthy_max)
            return Decision(score, warning, changing, bypass, self.count, self.confirmed, self.strict)
        except Exception:
            self.reset()
            raise


class AlarmDetector:
    """Optional streaming wrapper. No changes to the selected detector or its stored threshold."""

    def __init__(self, healthy_max):
        from targeted.detector import Detector
        self.detector = Detector()
        self.confirmation = Confirmation(self.detector.threshold, healthy_max,
                                         self.detector.refs["center"])

    def reset(self):
        self.detector.reset()
        self.confirmation.reset()

    def update(self, readings, times, run, first_row, segment):
        try:
            args = (readings, times, run, first_row, segment)
            score, _ = self.detector.update(*args)
            return self.confirmation.update(score, *args)
        except Exception:
            self.reset()
            raise
