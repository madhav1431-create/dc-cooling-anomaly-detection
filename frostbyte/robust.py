"""Post-comparison robustness check. No test labels or score-set statistics at inference."""

import numpy as np

from . import flow
from .flow import check

MODES = ("guarded", "sensitive", "dual", "spread_only", "centered", "robust")
DEFAULT = "robust"


def evidence(s, obj, weight):
    water = s["water"] + weight * obj["water_shift"]
    span = s["span"] + weight * obj["span_shift"]
    return np.minimum(water, span)


def commission(normal, extra, pc):
    obj = flow.commission(normal, extra, pc)
    z = np.vstack([normal, extra[:5]])
    a = flow.predictors(z)
    w = (z[:, 3] - z[:, 2]) - a[:, :4] @ np.array([1.30, 0.05, 0.005, 0.50])
    t = a @ np.array([-2.10, -0.025, 0.045, -0.17, -0.02, -0.55, 1.0])
    # Round normal centers from the original development pool. These are rig-specific.
    obj.update(
        water_shift=float(w.mean() + 1.40),
        span_shift=float(t.mean() - 1.57),
        penalty=float(max(0.0, w.std() + t.std() - 0.23)),
    )
    sc, top, _, s = flow.components(extra[5:], pc[5:], obj)
    adjusted = evidence(s, obj, 1.0)
    limit = float(adjusted[top == 1].max(initial=0.0))
    obj["thresholds"] = dict(
        dual=max(obj["maxima"]["dual"], 0.22),
        spread_only=max(obj["maxima"]["dual"], 0.22 + obj["penalty"]),
        centered=max(limit, 0.21),
        robust=max(limit, 0.21 + obj["penalty"]),
    )
    return obj


def decide(x, p, obj):
    raw, top, s, rules = flow.decisions(x, p, obj)
    old = rules["guarded"]
    ev = {}
    for name, limit in obj["thresholds"].items():
        w = 1.0 if name in ("robust", "centered") else 0.0
        ev[name] = evidence(s, obj, w)
        warning = np.where(top == 1, (ev[name] > limit) | (old & (raw > 1.50)), old)
        if name == "dual":
            check(np.array_equal(warning, rules["dual"]), "Locked rule mismatch")
        rules[name] = warning
    return raw, top, ev, {m: rules[m] for m in MODES}
