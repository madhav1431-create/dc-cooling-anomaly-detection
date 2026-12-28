"""Read-only verification of the RP-1043 targeted comparison and follow-up."""
from itertools import combinations

import numpy as np

from dataset import HERE, select
from prepare import digest
from quality.check_metrics import check, compare, recalculate, META
from targeted.channels import ROOT, load, FIELDS
from targeted.charge import DEST, OLD
from targeted.confirm import Followup
from targeted.freeze import rank
from targeted.learn import split_masks
from targeted.score import read, checked

PARTS = ("validation", "test", "extra", "stress")
FIRST = HERE / "experiments/rp1043-mild-v1/lstm_flows_all_pumps_42_final"


def verify_selection(cfg, follow):
    first = {}
    for group in ("local", "combined"):
        scores = read(ROOT / "development" / (group + ".json"))
        first.update({group + "/" + k: rank(row) for k, row in scores.items()})
    passed = {k: v for k, v in first.items() if v is not None}
    compare(passed, cfg["eligible"], "Eligible first-pass models")
    check(len(first) == cfg["settings"] and max(passed, key=passed.get) == cfg["choices"]["primary"]["name"],
          "Unexpected first-pass choice")
    dev = read(DEST / "development.json")
    eligible = {k: r["rank"] for k, r in dev.items() if r["rank"] is not None}
    check(len(eligible) == follow["eligible"] and len(dev) == follow["settings"], "Wrong candidate counts")
    check(max(eligible, key=eligible.get) == follow["choice"], "Unexpected follow-up choice")
    check(follow["choice"] == "corroborate:0.25", "Update independent formula for new choice")
    check(cfg["columns"] == FIELDS, "Wrong channel order")


def verify_arrays(folder, part, d, threshold, report):
    name = f"{folder.name}/{part}"
    base = {key: d[key] for key in META}
    base.update(start_s=d["time_s"][:, 0], end_s=d["time_s"][:, -1])
    with np.load(folder / (part + "_scores.npz"), allow_pickle=False) as stored:
        for field, arr in base.items():
            np.testing.assert_array_equal(stored[field], arr, err_msg=name + " " + field)
        s = stored["score"]
        check(s.shape == d["y"].shape and np.isfinite(s).all(), name + " invalid scores")
        alarm = s > threshold
        np.testing.assert_array_equal(alarm, stored["alarm"], err_msg=name)
        if part == "validation":
            normal = sorted(s[d["y"] == 0], reverse=True)
            check(len(normal) == 422 and abs(threshold - normal[4]) < 1e-12, name + " threshold")
            check(sum(v > threshold for v in normal) <= 4, name + " calibration")
    expected = recalculate(base, alarm)
    compare(read(folder / (part + "_metrics.json")), expected, name)
    compare(report, expected, "Summary " + name)
    return s


def independently_combine(d, older, primary):
    z = 0.
    scores = []
    last = None
    for i, p in enumerate(older):
        key = (d["run"][i], d["segment"][i], int(d["row"][i]))
        if last != key:
            z = 0.
        z = (p + 3 * z) / 4
        scores.append(max(primary[i], .78 * z))
        last = (*key[:2], key[2] + 24)
    return np.asarray(scores)


def paired_results(d, previous, current):
    """Print gained and lost alarms on aligned windows, plus the first retained alarm position."""
    def first(flags):
        indices = np.flatnonzero(flags)
        return int(indices[0]) + 1 if len(indices) else "none"

    for run in np.unique(d["run"]):
        mask = d["run"] == run
        before, after = previous[mask], current[mask]
        gained = int((after & ~before).sum())
        lost = int((before & ~after).sum())
        check(after.sum() - before.sum() == gained - lost, "Paired alarm count mismatch")
        print(f"  {run}: flagged {before.sum()} -> {after.sum()} of {mask.sum()}, "
              f"new {gained}, lost {lost}, first position {first(before)} -> {first(after)}")


def main():
    for root, folder in ((HERE, ROOT), (DEST, DEST)):
        for name, expected in read(folder / "complete.json").items():
            check(digest((root / name).read_bytes()) == expected, "Changed artifact " + name)
    cfg = checked()
    lock = read(DEST / "locked.json")
    verify_selection(cfg, lock)
    model = Followup()
    tr = load("train")
    runs = [set(tr["run"])]
    for i in range(4):
        fit, cal, ev = split_masks(tr, i)
        np.testing.assert_array_equal(np.sum([fit, cal, ev], axis=0), np.ones(len(fit)))
        groups = [set(tr["run"][ix]) for ix in (fit, cal, ev)]
        check(all(a.isdisjoint(b) for a, b in combinations(groups, 2)), "Run split in development")
        check(not tr["y"][cal].any(), "Fault in calibration")
    results = read(ROOT / "comparison.json")
    results["followup"] = read(DEST / "results.json")
    paths = {key: (ROOT / key, item["threshold"]) for key, item in cfg["choices"].items()}
    paths.update(v1=(FIRST, read(FIRST / "settings.json")["threshold"]),
                 v2=(OLD / "primary", read(OLD / "freeze.json")["choices"]["primary"]["threshold"]),
                 followup=(DEST / "final", model.threshold))
    total = 0
    for part in PARTS:
        d = load(part)
        check(all(group.isdisjoint(d["run"]) for group in runs), "Repeated run across partitions")
        runs.append(set(d["run"]))
        saved = {}
        for name, (folder, threshold) in paths.items():
            if name == "v1" and part == "stress":
                folder = OLD / "original_stress"
            saved[name] = verify_arrays(folder, part, d, threshold, results[name][part])
        expected = independently_combine(d, saved["v2"], saved["primary"])
        np.testing.assert_allclose(saved["followup"], expected, rtol=1e-12, atol=1e-12)
        # No condition, severity or outcome is supplied to the detector.
        inputs = {key: d[key] for key in ("x", "run", "row", "segment")}
        replay = model.scores(inputs)
        np.testing.assert_allclose(replay, expected, rtol=1e-11, atol=1e-11)
        np.testing.assert_array_equal(replay > model.threshold, saved["followup"] > model.threshold)
        if part != "validation":
            paired_results(d, saved["v2"] > paths["v2"][1], replay > model.threshold)
        if part == "test":
            for n in (1, 49, 256, 1101):
                prefix = model.scores(select(inputs, slice(0, n)))
                np.testing.assert_allclose(prefix, replay[:n], rtol=1e-11, atol=1e-11)
            for run in np.unique(d["run"]):
                mask = d["run"] == run
                separate = model.scores(select(inputs, mask))
                np.testing.assert_allclose(separate, replay[mask], rtol=1e-11, atol=1e-11)
        total += len(replay)
        print(f"{part} passed for {len(paths)} detectors and {len(replay)} windows", flush=True)
    for name, res in results.items():
        t = res["test"]
        f = t["by_fault"]
        target = [f[k] for k in ("cf", "rl")]
        expected = dict(target_mean=sum(r["recall"] for r in target) / 2,
                        target_flagged=sum(r["flagged"] for r in target),
                        target_total=sum(r["windows"] for r in target),
                        by_family={k: item["flagged"] for k, item in f.items()},
                        all_mean=t["macro_recall"], fp=t["fp"], f1=t["f1"],
                        extra_cf6=res["extra"]["by_fault"]["cf"]["flagged"],
                        stress_fp=res["stress"]["fp"], stress_rl=res["stress"]["tp"])
        compare(res["summary"], expected, name + " summary")
    print(f"Verified {len(paths)*len(PARTS)} score files and replayed {total} follow-up decisions.")


if __name__ == "__main__":
    main()
