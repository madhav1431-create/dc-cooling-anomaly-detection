"""Online version of the selected research candidate. One eligible RP-1043 window per call."""
import numpy as np

from improvement.persistence import evidence
from targeted.channels import FIELDS
from targeted.confirm import Followup
from targeted.physics import summary


def _components(state):
    signed, magnitude = np.split(state, 2)
    packed = np.concatenate([signed, abs(signed), magnitude])[None, :]
    return signed, packed


class Detector:
    """Keep a separate instance for each chiller. Validate status before supplying a window."""

    def __init__(self):
        saved = Followup()
        if saved.info["choice"] != "corroborate:0.25":
            raise ValueError("Unexpected fitted detector, check scoring rules")
        self.threshold = saved.threshold
        self.refs, self.models, self.prior, _ = saved.estimators
        self.reset()

    def reset(self):
        self.previous = None
        self.thermal = self.earlier = self.guard = None
        self.smoothed = 0.

    def update(self, readings, times, run, first_row, segment):
        """Return score and alarm for 24 consecutive rows in FIELDS order, times in seconds."""
        try:
            x = np.asarray(readings, dtype=np.float32)
            t = np.asarray(times, dtype=np.float64)
            if (x.shape != (24, len(FIELDS)) or t.shape != (24,) or not np.isfinite(x).all()
                    or not np.isfinite(t).all() or np.any((np.diff(t) < 5) | (np.diff(t) > 15))
                    or np.any((x[:, 6] < 1) | (x[:, 6] > 200))):
                raise ValueError("Expected 24 complete, consecutive samples with valid power")
            if self.previous is not None:
                r, row, seg, end = self.previous
                if (run != r or first_row != row + 24 or segment != seg or not 5 <= t[0] - end <= 15):
                    self.reset()
            score = self._step(x[None, :, :])
            self.previous = (run, first_row, segment, t[-1])
            return score, score > self.threshold
        except Exception:
            self.reset()
            raise

    def _step(self, x):
        stats = summary(x)
        z = self.refs["ref"].transform(stats)[0]
        w = stats["w"][0]
        current = np.r_[z, abs(z)]
        base = self.refs["old"].transform(x[:, :, :9])[0]
        guard = self.refs["guard"].predict_proba(base)[0, 1]
        old = evidence(self.prior[0], {"x": x[:, :, :18]})[0]
        old = np.r_[old, abs(old)]
        if self.previous is None:
            self.thermal, self.earlier, self.guard = current * w, old, guard
        else:
            self.thermal += .12 * w * (current - self.thermal)
            self.earlier = .15 * old + .85 * self.earlier
            self.guard = .15 * guard + .85 * self.guard

        signed, features = _components(self.thermal)
        general = self.models["gen"].predict_proba(features)[0, 1]
        specialist = max(tree.predict_proba(signed[cols][None, :])[0, 1]
                         for cols, _, _, tree in self.models["items"].values())
        ratio = np.median(x[0, :, 7:9], axis=0) / self.refs["center"]
        flow = np.clip((1. - np.min(ratio) - .03) / .03, 0, 1)
        primary = .4 * self.guard + .3 * general + .3 * specialist
        prior_score = self.prior[1].predict_proba(_components(self.earlier)[1])[0, 1]
        self.smoothed = .25 * prior_score + .75 * self.smoothed
        return float(max(primary, flow, .78 * self.smoothed))
