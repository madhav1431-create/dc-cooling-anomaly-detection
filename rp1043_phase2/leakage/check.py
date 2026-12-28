"""Read-only checks on all fixed runs, refits, unseen scenarios and external indicator results."""
from itertools import combinations
from pathlib import Path

import numpy as np

from dataset import HERE, select
from prepare import digest
from quality.check_metrics import META, check, compare, recalculate
from targeted.channels import load
from targeted.charge import DEST
from targeted.score import read
from leakage.validate import OUT, PARTS, Candidate, positions, inputs, join, challenge
from leakage.evaluate_pressure import REPORT, PressureDetector
from leakage.portable import ROOT


def check_scores(folder, part, d, threshold, reported, calibration=False):
    with np.load(folder / f"{part}_scores.npz", allow_pickle=False) as f:
        for k in META:
            np.testing.assert_array_equal(f[k], d[k])
        np.testing.assert_array_equal(f["start_s"], d["time_s"][:, 0])
        np.testing.assert_array_equal(f["end_s"], d["time_s"][:, -1])
        score = f["score"]
        flag = score > threshold
        check(np.isfinite(score).all(), "Nonfinite score")
        np.testing.assert_array_equal(flag, f["alarm"])
        expected = recalculate(f, flag)
    compare(read(folder / f"{part}_metrics.json"), expected, part)
    compare(reported, expected, part)
    if calibration:
        healthy = score[d["y"] == 0]
        target = sorted(healthy, reverse=True)[len(healthy)//100]
        check(np.isclose(target, threshold, atol=1e-11, rtol=1e-11), "Wrong calibration")
        check((healthy > threshold).sum() <= len(healthy)//100, "False alarms exceeded budget")
    return score, flag


def verify_external():
    nist = HERE / "reports/nist_results.json"
    portable = read(ROOT / "portable_results.json")
    lock = ROOT / "portable_lock.json"
    check(digest(lock.read_bytes()) == portable["lock_hash"], "Portable rule changed")
    check(digest((HERE / "leakage/portable.py").read_bytes()) == read(lock)["source_sha256"], "Code change")
    check(digest(nist.read_bytes()) == portable["nist_report_hash"], "NIST report changed")
    for key, value in portable["nist"].items():
        drops = [r["healthy"]["subcooling_f"] - r["undercharge"]["subcooling_f"]
                 for r in read(nist)["pairs"] if int(key) == r["undercharge_pct"]]
        np.testing.assert_allclose(drops, value["drops_f"])
        check(sum(v > read(lock)["threshold"] for v in drops) == value["flagged"], "NIST count")
    seasonal = read(HERE / "reports/seasonal_results.json")
    check(digest((HERE / "leakage/seasonal.py").read_bytes()) == seasonal["code_sha256"], "Seasonal code")
    for k in ("fit", "calibration", "healthy_test", "undercharge_10"):
        results = seasonal["fallback_elapsed_time"][k]
        for metric in ("windows", "flagged", "inside_both_ranges"):
            check(sum(day[metric] for day in results["days"].values()) == results[metric], k + " " + metric)
    print("External indicator checks and sources agree", flush=True)


def main():
    verify_external()
    models = [(OUT, Candidate()), (REPORT, PressureDetector())]
    data = {name: load(name) for name in ("train", *PARTS)}
    pool = join([data[p] for p in ("train", "validation", "test", "stress")])
    fresh, audit = challenge(models[0][1].cfg)
    used = set().union(*(set(d["run"]) for d in data.values()))
    check(not used.intersection(fresh["run"]), "Challenge run reused")
    seen = {digest(x.tobytes()) for d in data.values() for x in d["x"]}
    unseen = {digest(x.tobytes()) for x in fresh["x"]}
    check(not seen & unseen and len(unseen) == len(fresh["x"]), "Repeated challenge window")
    ref = read(OUT / "results.json")
    compare(audit, ref["audit"], "Source recovery")
    count = 0
    for dest, model in models:
        r = read(dest / "results.json")
        for rel, sha in read(dest / "complete.json").items():
            check(digest((HERE / rel).read_bytes()) == sha, "Changed " + rel)
        dev = read(dest.parent / "development.json")
        choices = {k: row["rank"] for k, row in dev.items() if k != "previous" and row["rank"] is not None}
        check(max(choices, key=choices.get) == model.cfg["choice"] and len(choices) == model.cfg["eligible"],
              "Choice no longer matches development")
        for part in PARTS:
            d = data[part]
            s, alarm = check_scores(dest, part, d, model.threshold, r["fixed"][part], part == "validation")
            count += 1
            actual = model.scores(inputs(d))
            np.testing.assert_allclose(s, actual, rtol=1e-11, atol=1e-11)
            np.testing.assert_array_equal(alarm, actual > model.threshold)
            with np.load(DEST / "final" / (part + "_scores.npz"), allow_pickle=False) as f:
                compare(positions(d, f["alarm"], alarm), r["comparison"][part], part)
            if part == "test":
                mask = d["run"] == "rl10"
                for n in (1, 43, 124, int(mask.sum())):
                    x = select(inputs(d), np.flatnonzero(mask)[:n])
                    np.testing.assert_allclose(model.scores(x), s[mask][:n], rtol=1e-11, atol=1e-11)
        with np.load(dest / "challenge.npz", allow_pickle=False) as saved:
            for k in ("run", "row"):
                np.testing.assert_array_equal(saved[k], fresh[k])
            old = model.previous.scores(inputs(fresh))
            new = model.scores(inputs(fresh))
            np.testing.assert_allclose(old, saved["old"], rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(new, saved["new"], rtol=1e-11, atol=1e-11)
            compare(positions(fresh, old > model.previous.threshold, new > model.threshold),
                    r["new_challenges"], "Unseen runs")
        held = set()
        for level, row in r["grouped"].items():
            groups = [set(row[k]) for k in ("train", "calibration", "test")]
            check(all(not a & b for a, b in combinations(groups, 2)), "Overlapping refit")
            check(not held & groups[2], "Repeated held-out run")
            held.update(groups[2])
            train, ca, ev = [select(pool, np.isin(pool["run"], list(g))) for g in groups]
            check(not ca["y"].any() and set(ev["level_code"][ev["y"] == 1]) == {int(level)} and
                  int(level) not in train["level_code"][train["family"] == "rl"], "Level overlap")
            baseline = ref["grouped"][level]
            src = OUT / ("level_" + level)
            folder = dest / src.name
            t = row["threshold"] if dest == OUT else row["calibration_params"]["threshold"]
            old = baseline["previous_threshold"]
            if dest == OUT:
                check_scores(src, "old_cal", ca, old, baseline["old_cal"], True)
                count += 2
            _, prior = check_scores(src, "old", ev, old, baseline["old"])
            check_scores(folder, "cal", ca, t, row["cal"], True)
            _, current = check_scores(folder, "new", ev, t, row["new"])
            count += 2
            compare(positions(ev, prior, current), row["paired"], "Grouped comparison " + level)
        check(len(held) == 17, "Expected twelve distinct controls and five undercharge experiments")
        print(dest.parent.name, "replayed all fixed and challenge windows and verified all refit counts", flush=True)
    print("Verified", count, "score files,", len(seen), "previously used windows and", len(unseen), "new windows.")


if __name__ == "__main__":
    main()
