"""Alarm calibration and evaluation for RP-1043. Inputs must be in source order."""
import math

import numpy as np


def cutoff(healthy_scores, target=0.01):
    """Allow at most floor(n * target) alarms with the strict score > cutoff rule."""
    s = np.asarray(healthy_scores, dtype=np.float64)
    if s.ndim != 1 or not len(s) or not np.isfinite(s).all() or not 0 <= target < 1:
        raise ValueError("Expected finite healthy scores and a target in [0, 1)")
    i = len(s) - 1 - math.floor(len(s) * target)
    return float(np.partition(s, i)[i])


def summarize(data, scores, threshold, nominal_seconds=10):
    """Window and run metrics. Count consecutive false alarms once per burst."""
    s = np.asarray(scores, dtype=np.float64)
    y, run, family = data["y"], data["run"], data["family"]
    if not len(y) or s.shape != (len(y),) or not np.isfinite(s).all() or not np.isfinite(threshold):
        raise ValueError("Need one finite score per window and a finite threshold")
    if not np.isin(y, [0, 1]).all() or not np.array_equal(y == 0, family == "normal"):
        raise ValueError("Condition and binary labels disagree")
    healthy = y == 0
    flag = s > threshold
    faults = ~healthy
    tp = int((flag & faults).sum())
    per_fault = {}
    for name in sorted(set(family[faults])):
        ix = family == name
        per_fault[str(name)] = {"windows": int(ix.sum()), "flagged": int(flag[ix].sum()),
                                "recall": float(flag[ix].mean())}
    by_run = {}
    for name in sorted(set(run)):
        ix = run == name
        by_run[str(name)] = {"windows": int(ix.sum()), "flagged": int(flag[ix].sum()),
                             "flagged_fraction": float(flag[ix].mean())}
    results = {"windows": len(y), "by_run": by_run, "by_fault": per_fault}
    if faults.any():
        results["recall"] = tp / int(faults.sum())
        results["macro_recall"] = float(np.mean([r["recall"] for r in per_fault.values()]))
    if not healthy.any():
        # No estimate of false alarms or precision is possible for cf6 alone.
        return results

    fp = flag & healthy
    times = data["time_s"]
    duration = times[:, -1] - times[:, 0] + nominal_seconds
    if not np.isfinite(duration).all() or (duration <= 0).any():
        raise ValueError("Invalid coverage")
    hours = float(duration[healthy].sum() / 3600)
    same = ((run[1:] == run[:-1]) & (np.diff(data["segment"]) == 0)
            & (np.diff(data["row"]) == times.shape[1]))
    bursts = int(fp.sum() - (same & fp[:-1] & fp[1:]).sum())
    results.update(healthy_windows=int(healthy.sum()), false_alarms=int(fp.sum()),
                   false_positive_rate=float(fp[healthy].mean()), healthy_hours=hours,
                   false_alarm_bursts=bursts, bursts_per_healthy_hour=bursts / hours)
    if faults.any():
        results.update(tp=tp, tn=int((healthy & ~flag).sum()), fp=int(fp.sum()),
                       fn=int((faults & ~flag).sum()),
                       precision=tp / int(flag.sum()) if flag.any() else None,
                       f1=2 * tp / int(flag.sum() + faults.sum()))
    return results
