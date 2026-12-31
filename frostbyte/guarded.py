"""Temperature residuals, reference fitting and guarded v4 alerts."""

import numpy as np


def validate(x):
    if x.ndim != 2 or x.shape[1] != 8 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Need finite Celsius temperatures in all eight columns")
    if not ((x[:, 0] > x[:, 1]) & (x[:, 3] > x[:, 2]) & (x[:, 5] > x[:, 4])).all():
        raise ValueError("Check water and refrigerant temperature directions")


def split_fit(healthy):
    """Normal temperature response model with slope regularization in kelvin units."""
    ei, eo, ci, co, te, tc, ts, td = healthy.T
    e = ei - eo
    c = co - ci
    params = []
    # Healthy estimates of condenser rise from evaporator load, and
    # condenser and evaporator approaches using their respective spans.
    equations = [
        (np.c_[e, ei, ci, ts - te], c, [1.25, 0.05, 0.0, 0.5], [2.0, 50.0, 50.0, 1.0]),
        (np.c_[tc - ci, ei, ci], c, [0.42, -0.01, 0.02], [10.0, 60.0, 60.0]),
        (np.c_[ei - te, ei, ci], e, [0.54, 0.015, 0.0], [10.0, 60.0, 60.0]),
    ]
    for f, w, b0, penalty in equations:
        z = f - f.mean(0)
        beta = b0 + np.linalg.solve(z.T @ z + np.diag(penalty), z.T @ (w - w.mean() - z @ b0))
        params.append((f.mean(0), w.mean(), beta))
    return params


def stable_fit(healthy):
    """Stronger shrinkage for limited coverage of load and inlet temperatures."""
    ei, eo, ci, co, te, tc, ts, td = healthy.T
    f = np.c_[ei - eo, ei, ci, ts - te]
    w = co - ci
    z = f - f.mean(0)
    b0 = np.array([1.30, 0.05, 0.005, 0.50])
    beta = b0 + np.linalg.solve(
        z.T @ z + np.diag([15.0, 400.0, 400.0, 4.0]), z.T @ (w - w.mean() - z @ b0)
    )
    return [(f.mean(0), w.mean(), beta)] + split_fit(healthy)[1:]


def stable_score(x, p, params):
    validate(x)
    ei, eo, ci, co, te, tc, ts, td = x.T
    e = ei - eo
    c = co - ci
    terms = [
        (np.c_[e, ei, ci, ts - te], c),
        (np.c_[tc - ci, ei, ci], c),
        (np.c_[ei - te, ei, ci], e),
    ]
    d, v, k = [
        w - wc - (f - fc) @ beta for (f, w), (fc, wc, beta) in zip(terms, params, strict=True)
    ]
    # Require independent evaporator evidence. Avoid large negative superheat
    # correction being mistaken for lower evaporator flow on a leak.
    fwe = np.where(k > 0.05, np.maximum(-d / 0.33, k / 0.17), 0)
    signal = np.c_[d / 0.24, fwe, -k / 0.60, -v / 0.39]
    evidence = np.maximum(0, signal) * (0.90 + 0.20 * p[:, 1:])
    top = evidence.argmax(1) + 1
    high = evidence.max(1)
    review = np.where(high > 0.6, top, 0)
    return high, review


def water_error(x, ref):
    ei, eo, ci, co, te, tc, ts, td = x.T
    ctr, bias, beta = ref[0]
    return (co - ci) - bias - (np.c_[ei - eo, ei, ci, ts - te] - ctr) @ beta


def adaptive_calibrate(healthy, extra, prob):
    # Half of the available reserve improves the reference. The rest only sets limits.
    n = len(extra) // 2
    ref = stable_fit(np.vstack((healthy, extra[:n])))
    limits = np.ones(5)
    if len(extra):
        z = water_error(extra[n:], ref)
        # A broad development scale (0.10 K) has the weight of ten pseudo-observations.
        # Use RMS about the healthy model and penalize a positive systematic bias.
        spread = np.sqrt((10 * 0.10**2 + z @ z) / (10 + len(z)))
        limits[1] = max(1.0, (2.5 * spread + max(0.0, z.mean()) * 0.5) / 0.24)
        score, top = stable_score(extra[n:], prob[n:], ref)
        for j in range(1, 5):
            limits[j] = max(limits[j], score[top == j].max(initial=0))
    return ref, limits


def predict(x, p, ref, limits):
    score, label = stable_score(x, p, ref)
    return score, label, score > limits[label]


def calibrate(healthy, extra, prob):
    ref, limits = adaptive_calibrate(healthy, extra, prob)
    # Apply the conservative floor only to the ambiguous condenser flow diagnosis.
    # Preserve the more sensitive rule for the three better-separated classes.
    limits[1] = max(limits[1], 1.15)
    return ref, limits
