"""Re-evaluate saved detectors without refitting or changing their alarm cutoffs."""
from dataclasses import fields

import numpy as np

from alarms.policy import Confirmation, Decision, LIMITS, STRONG
from dataset import HERE, select
from evaluation import cutoff, summarize
from leakage.validate import OUT, join, inputs
from prepare import digest, write_json
from quality.check_metrics import recalculate, compare
from targeted.channels import load
from targeted.charge import DEST
from targeted.confirm import Followup
from targeted.score import read


SAVE = HERE / "experiments" / "rp1043-alarms"
METHODS = ("warning", "transition_confirmed", "range_confirmed")


def checked_scores(path, data, threshold):
    with np.load(path, allow_pickle=False) as a:
        for k in ("run", "row", "segment", "level_code", "family", "y"):
            np.testing.assert_array_equal(a[k], data[k])
        np.testing.assert_array_equal(a["alarm"], a["score"] > threshold)
        return a["score"]


def record(path, content):
    if path.exists():
        compare(read(path), content, path.name)
    else:
        write_json(path, content)


def episodes(d, mask):
    """Indices of contiguous alert runs. Timings across gaps never share state."""
    ii = np.flatnonzero(mask)
    if not len(ii):
        return []
    i, j = ii[:-1], ii[1:]
    gap = d["time_s"][j, 0] - d["time_s"][i, -1]
    same = ((j == i+1) & (d["run"][i] == d["run"][j]) & (d["row"][j] == d["row"][i]+24)
            & (d["segment"][i] == d["segment"][j]) & (gap >= 5) & (gap <= 15))
    return np.split(ii, np.flatnonzero(~same)+1)


def replay(d, scores, threshold, healthy_max, center):
    policy = Confirmation(threshold, healthy_max, center)
    decisions = [policy.update(*args) for args in zip(scores, d["x"], d["time_s"], d["run"],
                                                       d["row"], d["segment"], strict=True)]
    out = {f.name: np.array([getattr(r, f.name) for r in decisions]) for f in fields(Decision)}
    np.testing.assert_array_equal(out["warning"], scores > threshold)
    # Independent episode calculation checks the streaming confirmation states.
    for method in METHODS[1:]:
        expected = np.zeros(len(scores), bool)
        for ii in episodes(d, out["warning"]):
            n = np.arange(1, len(ii)+1)
            gate = n >= (3 if out["changing"][ii[0]] else 1)
            if method == METHODS[2]:
                gate &= (n >= 2) & (np.maximum.accumulate(scores[ii]) > healthy_max)
            expected[ii] = np.logical_or.accumulate(gate | out["bypass"][ii])
        np.testing.assert_array_equal(out[method], expected)
    return out


def evaluate(name, d, scores, threshold, calibration, center):
    np.testing.assert_allclose(threshold, cutoff(calibration), atol=1e-12, rtol=1e-12)
    maximum = float(max(calibration))
    out = replay(d, scores, threshold, maximum, center)
    target = SAVE / (name + ".npz")
    data = {k: d[k] for k in ("run", "row", "segment", "time_s", "family", "y") if k in d}
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            for k, v in {**data, **out}.items():
                np.testing.assert_array_equal(saved[k], v)
    else:
        np.savez_compressed(target, **data, **out)
    result = dict(threshold=threshold, healthy_max=maximum, flow_center=center.tolist(),
                  rows_sha256=digest(target.read_bytes()), runs={}, metrics={})
    if "y" in d:
        for method in METHODS:
            flags = out[method]
            metrics = summarize(d, flags, .5)
            check = dict(**d, start_s=d["time_s"][:, 0], end_s=d["time_s"][:, -1])
            compare(metrics, recalculate(check, flags), name + "." + method)
            result["metrics"][method] = metrics
    for run in np.unique(d["run"]):
        mask = d["run"] == run
        item = dict(n=int(mask.sum()), changing=int(out["changing"][mask].sum()))
        for method in METHODS:
            active = mask & out[method]
            bursts = episodes(d, active)
            first = np.flatnonzero(active[mask])
            item[method] = dict(flags=int(active.sum()), bursts=len(bursts),
                                first=int(first[0])+1 if len(first) else None,
                                longest=max(map(len, bursts), default=0),
                                changing_windows=int((active & out["changing"]).sum()),
                                changing_starts=sum(int(out["changing"][b[0]]) for b in bursts))
        result["runs"][str(run)] = item
    print(name, "cut", round(threshold, 4), "max", round(maximum, 4), flush=True)
    for r, row in result["runs"].items():
        print(" ", r, row["n"], [(row[k]["flags"], row[k]["bursts"], row[k]["first"]) for k in METHODS])
    return result


def main():
    for manifest, root in ((DEST / "complete.json", DEST), (OUT / "complete.json", HERE)):
        for key, sha in read(manifest).items():
            if digest((root / key).read_bytes()) != sha:
                raise ValueError("Previous experiment changed " + key)
    model = Followup()
    SAVE.mkdir(exist_ok=True)
    parts = {k: load(k) for k in ("train", "validation", "test", "stress", "extra")}
    results = dict(limits=LIMITS.tolist(), strong=STRONG, fixed={}, grouped={},
                   code={p.name: digest(p.read_bytes()) for p in (HERE / "alarms/policy.py", HERE / "alarms/compare.py")})
    center = model.estimators[0]["center"]
    for part in ("validation", "test", "extra", "stress"):
        d = parts[part]
        scores = checked_scores(DEST / "final" / (part+"_scores.npz"), d, model.threshold)
        np.testing.assert_allclose(scores, model.scores(inputs(d)), atol=1e-12, rtol=1e-12)
        if part == "validation":
            calibration = scores[d["y"] == 0]
        results["fixed"][part] = evaluate(part, d, scores, model.threshold, calibration, center)
    with np.load(OUT / "challenge.npz", allow_pickle=False) as a:
        d = {k: a[k] for k in ("x", "run", "segment", "time_s", "row")}
        np.testing.assert_allclose(a["old"], model.scores(inputs(d)), atol=1e-12, rtol=1e-12)
        results["unlabelled"] = evaluate("unlabelled", d, a["old"], model.threshold, calibration, center)

    pool = join([parts[k] for k in ("train", "validation", "test", "stress")])
    seen = set()
    for level, meta in read(OUT / "results.json")["grouped"].items():
        tr, ca, ev = [select(pool, np.isin(pool["run"], meta[k])) for k in ("train", "calibration", "test")]
        a, b, c = [set(x["run"]) for x in (tr, ca, ev)]
        if a & b or a & c or b & c or seen & c or ca["y"].any():
            raise ValueError("Run overlap or contaminated calibration")
        seen |= c
        folder = OUT / ("level_"+level)
        th = meta["previous_threshold"]
        cal = checked_scores(folder / "old_cal_scores.npz", ca, th)
        score = checked_scores(folder / "old_scores.npz", ev, th)
        center = np.median(tr["x"][tr["y"] == 0, :, 7:9], axis=(0, 1))
        results["grouped"][level] = evaluate("level_"+level, ev, score, th, cal, center)
    pooled = {}
    for method in METHODS:
        ms = [fold["metrics"][method] for fold in results["grouped"].values()]
        total = {k: sum(m[k] for m in ms) for k in ("tp", "fn", "fp", "tn", "false_alarm_bursts", "healthy_hours")}
        total["recall"] = total["tp"] / (total["tp"] + total["fn"])
        total["fpr"] = total["fp"] / (total["fp"] + total["tn"])
        pooled[method] = total
    print(pooled)
    results["pooled_grouped"] = pooled
    record(SAVE / "results.json", results)


if __name__ == "__main__":
    main()
