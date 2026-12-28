"""Optional research notifications. The raw warning always remains available."""
from dataclasses import dataclass

from alarms.policy import AlarmDetector, Confirmation, Decision


@dataclass(frozen=True)
class Notification:
    original: Decision
    first_after_reset: bool
    gap_confirmed: bool


class GapPolicy(Confirmation):
    """A gap supplies no reliable before/after comparison. Wait as for a changing load."""

    def reset(self):
        super().reset()
        self.first = True
        self.waiting = False

    def update(self, *args, **kwargs):
        # The parent also calls reset on run, segment, row and timing discontinuities.
        raw = super().update(*args, **kwargs)
        start = self.first
        self.first = False
        if raw.count == 1:
            self.waiting = start or raw.changing
        if raw.bypass or raw.count >= 3 or not raw.warning:
            self.waiting = False
        return Notification(raw, start, raw.warning and not self.waiting)


class GapDetector(AlarmDetector):
    """One instance per machine. The maximum is used only by the optional range comparison."""

    def __init__(self, healthy_max):
        super().__init__(healthy_max)
        self.confirmation = GapPolicy(self.detector.threshold, healthy_max, self.detector.refs["center"])
