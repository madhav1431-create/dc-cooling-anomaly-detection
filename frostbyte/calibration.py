"""Historical v4 calibration comparators. The public scorer uses guarded.py."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from .guarded import split_fit, stable_fit, stable_score, validate

COLS = ["TEI", "TEO", "TCI", "TCO", "TRE", "TRC", "T_suc", "TR_dis"]
NAMES = ["normal", "fwc", "fwe", "rl", "nc"]
BUDGETS = (0, 5, 10, 20, 50, 99, -1)  # -1 = all eligible healthy calibration rows
REPEATS = 10
FLOORS = {
    "total": 0.5,
    "peak": 0.5,
    "head": 0.5,
    "signed": 1.0,
    "guard": 1.4,
    "suction": 1.0,
    "cautious": 1.35,
    "balance": 1.0,
    "strict": 1.20,
}


def equations(x):
    ei, eo, ci, co, te, tc, ts, td = x.T
    e = ei - eo
    c = co - ci
    # Expected condenser rise from evaporator drop and entering-water spread.
    # Two complementary estimates from refrigerant-water temperature spans.
    return [(np.c_[e, ci - ei], c), (np.c_[tc - ci, ei, ci], c), (np.c_[ei - te, ei, ci], e)]


def reference(healthy):
    params = []
    for features, output in equations(healthy):
        ctr = features.mean(0)
        z = features - ctr
        # Weak regularization in kelvin units. Estimate slopes only on this fold.
        beta = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 0.1, z.T @ (output - output.mean()))
        params.append((ctr, output.mean(), beta))
    return params


def residuals(x, params):
    return np.column_stack(
        [
            y - intercept - (z - ctr) @ beta
            for (z, y), (ctr, intercept, beta) in zip(equations(x), params, strict=True)
        ]
    )


def fit_head(x, y):
    validate(x)
    ref = reference(x[y == 0])
    r = residuals(x, ref)
    scale = np.maximum([0.1, 0.065, 0.055], np.std(r[y == 0], axis=0, ddof=1))
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(np.arcsinh(r / scale), y)
    return dict(
        adjust=regularized(x[y == 0]), aux=extra_fit(x[y == 0]), reg=ref, scale=scale, clf=clf
    )


def score(x, p, obj):
    """Return score, candidate diagnosis (including normal), and evidence for each variant."""
    validate(x)
    r = residuals(x, obj["reg"])
    q = obj["clf"].predict_proba(np.arcsinh(r / obj["scale"]))
    blend = 0.5 * p + 0.5 * q
    # Signed, bounded influence of the transferred model. Evidence is not a probability.
    u, v, k = r.T
    strength = np.c_[
        0.5 * (u / 0.45 + v / 0.25), 0.5 * (-u / 0.55 + k / 0.18), -k / 0.75, -v / 0.38
    ]
    evidence = np.maximum(0, strength) * (0.65 + 0.7 * p[:, 1:])
    top = evidence.argmax(1) + 1
    high = evidence.max(1)
    # A lower threshold for a tentative diagnostic hypothesis, separate from alerts.
    review = np.where(high > 0.50, top, 0)
    improved = enhanced(x, p, obj["reg"], obj["aux"])
    bal = balance(x, p, obj["reg"], obj["adjust"])
    return {
        "balance": bal,
        "strict": bal,
        "suction": improved,
        "cautious": improved,
        "total": (1 - p[:, 0], p.argmax(1)),
        "peak": (p[:, 1:].max(1), p.argmax(1)),
        "head": (blend[:, 1:].max(1), blend.argmax(1)),
        "signed": (high, review),
        "guard": (high, review),
    }


def thresholds(scores, orders, method):
    """Rows are calibration orders. Strict > handles ties conservatively."""
    ordered = scores[orders]
    maxima = np.maximum.accumulate(ordered, axis=1)
    floor = FLOORS[method]
    return np.column_stack(
        [
            np.full(len(orders), floor)
            if k == 0
            else np.maximum(floor, maxima[:, k - 1 if k > 0 else -1])
            for k in BUDGETS
        ]
    )


def extra_fit(healthy):
    """Suction superheat adjustment. Estimate slopes on this fit's normals only."""
    ei, eo, ci, co, te, tc, ts, td = healthy.T
    f = np.c_[ei - eo, ei, ci, ts - te]
    w = co - ci
    z = f - f.mean(0)
    beta = np.linalg.lstsq(z, w - w.mean(), rcond=None)[0]
    return f.mean(0), w.mean(), beta


def enhanced(x, p, ref, aux):
    ei, eo, ci, co, te, tc, ts, td = x.T
    f = np.c_[ei - eo, ei, ci, ts - te]
    fc, wc, beta = aux
    d = co - ci - wc - (f - fc) @ beta
    u, v, k = residuals(x, ref).T
    # A leak can have a large negative water residual too.
    # Require same-side evidence for reduced evaporator flow.
    fwe = np.minimum(-d / 0.40, np.maximum(-u / 0.42, k / 0.15))
    signal = np.c_[d / 0.26, fwe, -k / 0.70, -v / 0.39]
    evidence = np.maximum(0, signal) * (0.8 + 0.4 * p[:, 1:])
    top = evidence.argmax(1) + 1
    high = evidence.max(1)
    review = np.where(high > 0.55, top, 0)
    return high, review


def regularized(healthy):
    ei, eo, ci, co, te, tc, ts, td = healthy.T
    f = np.c_[ei - eo, ei, ci, ts - te]
    w = co - ci
    z = f - f.mean(0)
    b0 = np.array([1.2, 0.05, 0.0, 0.5])
    penalty = np.diag([2.0, 50.0, 50.0, 0.75])
    beta = b0 + np.linalg.solve(z.T @ z + penalty, z.T @ (w - w.mean() - z @ b0))
    return f.mean(0), w.mean(), beta


def balance(x, p, ref, aux):
    ei, eo, ci, co, te, tc, ts, td = x.T
    f = np.c_[ei - eo, ei, ci, ts - te]
    fc, wc, beta = aux
    d = co - ci - wc - (f - fc) @ beta
    u, v, k = residuals(x, ref).T
    fwe = np.where(k > 0, -d / 0.38, 0)
    signal = np.c_[d / 0.26, fwe, -k / 0.70, -v / 0.42]
    evidence = np.maximum(0, signal) * (0.9 + 0.2 * p[:, 1:])
    top = evidence.argmax(1) + 1
    high = evidence.max(1)
    review = np.where(high > 0.57, top, 0)
    return high, review


def split_score(x, p, params):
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
    # Protect evaporator warnings against unusually high suction superheat for leaks.
    fwe = np.where(k > 0, np.maximum(-d / 0.34, k / 0.18), 0)
    signal = np.c_[d / 0.235, fwe, -k / 0.60, -v / 0.39]
    evidence = np.maximum(0, signal) * (0.90 + 0.20 * p[:, 1:])
    top = evidence.argmax(1) + 1
    high = evidence.max(1)
    review = np.where(high > 0.56, top, 0)
    return high, review


def corrected_fit(healthy):
    ei, eo, ci, co, te, tc, ts, td = healthy.T
    f = np.c_[ei - eo, ei, ci, ts - te, td - tc]
    w = co - ci
    z = f - f.mean(0)
    # Development-only rounded reference slopes, not material constants.
    b0 = np.array([1.27, 0.05, 0.0, 0.50, 0.025])
    beta = b0 + np.linalg.solve(
        z.T @ z + np.diag([12.0, 400.0, 400.0, 4.0, 30.0]), z.T @ (w - w.mean() - z @ b0)
    )
    return [(f.mean(0), w.mean(), beta)] + split_fit(healthy)[1:]


def corrected_score(x, p, params):
    validate(x)
    ei, eo, ci, co, te, tc, ts, td = x.T
    e = ei - eo
    c = co - ci
    terms = [
        (np.c_[e, ei, ci, ts - te, td - tc], c),
        (np.c_[tc - ci, ei, ci], c),
        (np.c_[ei - te, ei, ci], e),
    ]
    d, v, k = [
        w - wc - (f - fc) @ beta for (f, w), (fc, wc, beta) in zip(terms, params, strict=True)
    ]
    fwe = np.where(k > 0.06, np.maximum(-d / 0.33, k / 0.17), 0)
    signal = np.c_[d / 0.24, fwe, -k / 0.60, -v / 0.39]
    evidence = np.maximum(0, signal) * (0.90 + 0.20 * p[:, 1:])
    top = evidence.argmax(1) + 1
    high = evidence.max(1)
    review = np.where(high > 0.60, top, 0)
    return high, review


# Additional study. The final floor applies only to alarms, never to the review label.
SPLIT_MODELS = {
    "split": (split_fit, split_score, 1.0),
    "stable": (stable_fit, stable_score, 1.0),
    "stable_guard": (stable_fit, stable_score, 1.15),
    "corrected": (corrected_fit, corrected_score, 1.0),
    "corrected_guard": (corrected_fit, corrected_score, 1.15),
}


def commission(healthy_fit, extra, extra_prob, method):
    """Fit the additional normal reference and use separate rows for the cutoff."""
    fitter, score_fn, floor = SPLIT_MODELS[method]
    n = len(extra)
    k = n // 2
    ref = fitter(np.vstack((healthy_fit, extra[:k])))
    scores = score_fn(extra[k:], extra_prob[k:], ref)[0] if n else np.array([])
    return ref, float(scores.max(initial=floor))
