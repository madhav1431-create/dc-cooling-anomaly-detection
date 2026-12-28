"""Directional evidence for sustained undercharge. Input has no outcome or severity."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.covariance import LedoitWolf

from targeted.physics import continuous, summary
from targeted.charge import old_score, smooth
from targeted import combined

NAMES = ("net_superheat", "rise_minus_lift", "sub_minus_suction", "approach",
         "rise", "condensing_pressure", "subcool", "net_plus_approach",
         "sub_plus_net", "sub_plus_approach", "discharge_minus_outlet", "energy_per_ton")


def measurements(x):
    (ei, eo, ci, co, pe, pc, power, fc, fe, sc, ea, ca, te, tc, ss, sd, ts, td,
     wei, weo, wci, wco, amps) = x.astype(float).transpose(2, 0, 1)
    net = sd - ss
    tons = (ei - eo) * fe / 24
    rise = td - ts
    signals = [net, rise - (tc - te), sc - ss, ca, rise, pc, sc, net + ca,
               sc + net, sc + ca, td - co, power / np.maximum(tons, 10)]
    return np.column_stack([np.median(a, axis=1) for a in signals])


def fit_reference(d, stats):
    """Use only healthy training segments. No thresholds estimated on the test conditions."""
    h = d["y"] == 0
    x, y = stats["c"][h], measurements(d["x"][h])
    poly = PolynomialFeatures(3, include_bias=False)
    u = poly.fit_transform(x)
    w = np.sqrt(stats["w"][h])
    reg = Ridge(alpha=.05).fit(u, y, sample_weight=w)
    for _ in range(2):
        err = y - reg.predict(u)
        scale = np.maximum(1e-6, np.median(abs(err - np.median(err, axis=0)), axis=0) * 1.4826)
        weight = w / np.maximum(1, np.median(abs(err) / scale, axis=1))**2
        reg.fit(u, y, sample_weight=weight)
    e = reg.predict(u) - y
    center = np.median(e, axis=0)
    scale = np.maximum(1e-6, 1.4826 * np.median(abs(e - center), axis=0))
    z = ((e - center) / scale).clip(-3, 3)
    # Stable directions based on first-principles signs. Regularize correlated temperatures.
    cols = [0, 2, 3, 4, 5, 6, 10, 11]
    cov = LedoitWolf().fit(z[:, cols]).covariance_
    axis = np.linalg.solve(cov + .35 * np.eye(len(cols)), np.ones(len(cols)))
    axis /= np.sum(abs(axis))
    return poly, reg, center, scale, cols, axis


def raw(reference, x, stats):
    poly, reg, center, scale, cols, axis = reference
    e = reg.predict(poly.transform(stats["c"])) - measurements(x)
    z = ((e - center) / scale).clip(-3, 3)
    net, lift, sc_ss, approach, rise, pressure, subcool, net_ca, sc_net, sc_ca, hot, energy = z.T
    high = ((stats["c"][:, 2] + 1) / 2).clip(0, 1)
    return {
        "net": .5 * net + .5 * lift,
        "thermal": (net + approach + sc_ss + rise) / 4,
        "paired": (sc_net + net_ca + hot) / 3,
        "lift": (lift + rise + hot + net_ca) / 4,
        "load": (1-high)*(.6*sc_ss + .4*net) + high*(.4*approach + .3*rise + .3*pressure),
        "decorrelated": z[:, cols] @ axis,
        "charge": (sc_ss + sc_ca + pressure) / 3,
    }


def persistent(d, evidence, stability):
    """Track a one-sided mean or the weaker of two adjacent deviations. Reset across gaps."""
    keys = list(evidence)
    u = np.column_stack(list(evidence.values()))
    links = continuous(d)
    for rate in (.08, .20, .40):
        for rule in ("average", "adjacent"):
            out = np.zeros_like(u)
            for i in range(len(u)):
                start = not i or not links[i-1]
                value = u[i] if rule == "average" else (np.zeros_like(u[i]) if start else np.minimum(u[i], u[i-1]))
                prev = 0. if start else out[i-1]
                step = rate * np.sqrt(stability[i])
                out[i] = (1 - step) * prev + step * value
            for k, name in enumerate(keys):
                yield f"{name}/{rule}/{rate}", out[:, k]


def previous_score(d, stats, base):
    refs, bank, old = base
    z = refs["ref"].transform(stats)
    main = combined.candidates(bank, d, stats, z, combined.guard_scores(refs, d), .12)["complement"]
    earlier = old_score(*old, d)
    return np.maximum(main, .78 * smooth(earlier, d, .25))


def all_signals(d, stats, reference):
    return dict(persistent(d, raw(reference, d["x"], stats), stats["w"]))


def normalized(score, calibration):
    """Put the specialist's 99th percentile on the same scale as the previous score."""
    mid, width, factor = calibration
    return (score - mid) / width * factor


def combined_score(base, specialist, calibration):
    return np.maximum(base, normalized(specialist, calibration))
