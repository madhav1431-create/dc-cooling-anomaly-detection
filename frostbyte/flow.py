"""Temperature evidence for the reduced condenser flow class. All inputs in Celsius."""

import numpy as np

from . import guarded


def check(ok, message):
    if not ok:
        raise ValueError(message)


PRIORITY = "dual"
RULES = [
    "guarded",
    "sensitive",
    "lower",
    "water",
    "fraction",
    "span",
    "discharge",
    "contrast",
    "either",
    "dual",
    "dual_strict",
    "dual_relaxed",
    "add_only",
]


def predictors(x):
    ei, eo, ci, co, te, tc, ts, td = x.T
    return np.column_stack((ei - eo, ei, ci, ts - te, td - tc, ei - te, tc - ci))


def commission(normal, reserve, p):
    check(
        normal.shape == (10, 8) and reserve.shape == (10, 8) and p.shape == (10, 5),
        "Wrong calibration budget",
    )
    guarded.validate(normal)
    guarded.validate(reserve)
    ref, limits = guarded.calibrate(normal, reserve, p)
    h = np.vstack((normal, reserve[:5]))
    center = predictors(h).mean(0)
    obj = dict(ref=ref, limits=limits, center=center)
    # All additional thresholds are set using only the five reserved healthy observations.
    sc, tag, old, evidence = components(reserve[5:], p[5:], obj)
    obj["sensitive"] = max(1.0, float(sc.max()))
    obj["maxima"] = {name: float(val[tag == 1].max(initial=0.0)) for name, val in evidence.items()}
    return obj


def components(x, p, obj):
    guarded.validate(x)
    check(
        p.shape == (len(x), 5)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and (p <= 1 + 1e-12).all()
        and np.allclose(p.sum(1), 1),
        "Invalid forest scores",
    )
    ref = obj["ref"]
    sc, label, old = guarded.predict(x, p, ref, np.asarray(obj["limits"]))
    ei, eo, ci, co, te, tc, ts, td = x.T
    rise = co - ci
    center = obj["center"]
    E, I, J, B, Z, U, T = (predictors(x) - center).T
    # Excess water temperature rise and unexpected high-side temperature span.
    d = guarded.water_error(x, ref)
    v = rise - ref[1][1] - (np.c_[tc - ci, ei, ci] - ref[1][0]) @ ref[1][2]
    refrigerant = T - 2.10 * E - 0.025 * I + 0.045 * J - 0.17 * B - 0.02 * Z - 0.55 * U
    water = d + 0.15 * (p[:, 1] - 0.25)
    load = 0.05 * np.maximum(rise - 4, 0)
    # Rules all use a strict greater-than comparison. Limits for supporting
    # and ablation arms are expressed as margins, except raw evidence.
    high = refrigerant + 0.01
    discharge = Z - 0.30 * (T + J - I + U) - 0.15 * (I - U) - B - 0.50 * E
    scores = dict(
        lower=0.24 * sc,
        water=water - load,
        span=high - load,
        fraction=d / np.maximum(rise, 2.5),
        discharge=d - 0.04 * discharge,
        contrast=d - 0.25 * v,
        either=np.maximum(water, high) - load,
        dual=np.minimum(water, high) - load,
    )
    return sc, label, old, scores


def decisions(x, p, obj):
    raw, labels, old, s = components(x, p, obj)
    flow = labels == 1

    def limit(name, floor):
        return max(floor, obj["maxima"][name])

    anchors = {
        "lower": 0.22,
        "water": 0.22,
        "span": 0.22,
        "fraction": 0.075,
        "discharge": 0.26,
        "contrast": 0.25,
        "either": 0.22,
        "dual": 0.22,
        "dual_strict": 0.24,
        "dual_relaxed": 0.20,
    }
    rules = {"guarded": old, "sensitive": raw > obj["sensitive"]}
    for name, val in anchors.items():
        metric = "dual" if name.startswith("dual") else name
        # Preserve strong v4 flow alerts. Other diagnoses always use v4 guarded.
        confirm = s[metric] > limit(metric, val)
        rules[name] = np.where(flow, confirm | (old & (raw > 1.50)), old)
    rules["add_only"] = old | rules["dual"]
    check(set(rules) == set(RULES), "Missing comparison")
    return raw, labels, s, rules
