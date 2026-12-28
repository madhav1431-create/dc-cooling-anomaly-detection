"""Read-only checks of predictions, held-out experiments and the dashboard.

Run python -B -m diagnosis.audit after exporting the viewer.  No training code,
pickled estimators, dashboard code or third-party metrics libraries are loaded.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/rp1043-diagnosis"
ALARMS = ROOT / "experiments/rp1043-alarms"
VIEWER = ROOT / "dashboard/viewer/dist/runs.json"
NAMES = ("normal", "fwc", "fwe", "rl", "ro", "cf", "nc")
MODELS = ("rf", "extra", "xgb", "lstm")
PARTS = ("validation", "test", "extra", "stress")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def locked_selection(report):
    lock_path = STUDY / "locked.json"
    lock = read(lock_path)
    check(sha256(lock_path.read_bytes()).hexdigest() == report["lock_sha256"], "Lock changed")
    for folder, mapping in ((STUDY, lock["files"]), (ROOT, lock["source"])):
        for name, digest in mapping.items():
            check(sha256((folder / name).read_bytes()).hexdigest() == digest, f"Changed {name}")
    for part in PARTS:
        digest = sha256((STUDY / (part + ".npz")).read_bytes()).hexdigest()
        check(digest == report["score_files"][part], f"Changed {part} predictions")
    same(lock["classes"], NAMES, "Locked class order")
    check(lock["selected"] == report["selected"], "Classifier changed after selection")
    check(lock["threshold"] == .55 and lock["margin"] == .15, "Unexpected rejection rules")
    for part in ("train", "validation"):
        same(lock["splits"][part], report["splits"][part], f"Changed {part} split")
    return lock


def same(actual, expected, label):
    check(np.array_equal(actual, expected), f"{label} mismatch")


def metrics(y, predicted):
    """Recount true-by-predicted cells and average seven one-vs-rest metrics."""
    n = len(NAMES)
    table = Counter(zip(y.tolist(), predicted.tolist(), strict=True))
    confusion = [[table[i, j] for j in range(n)] for i in range(n)]
    precision, recall, f1, per_class = [], [], [], {}
    for i, row in enumerate(confusion):
        true, called, hits = sum(row), sum(r[i] for r in confusion), row[i]
        check(true > 0, f"Missing {NAMES[i]} in seven-class evaluation")
        precision.append(hits / called if called else 0.)
        recall.append(hits / true)
        f1.append(2 * hits / (true + called))
        per_class[NAMES[i]] = dict(correct=hits, support=true, precision=precision[-1],
                                   recall=recall[-1], f1=f1[-1])
    return dict(accuracy=sum(row[i] for i, row in enumerate(confusion)) / len(y),
                precision=math.fsum(precision) / n, recall=math.fsum(recall) / n,
                f1=math.fsum(f1) / n, confusion=confusion, per_class=per_class)


def source_partitions(splits):
    prepared = ROOT / "prepared"
    hashes = read(prepared / "audit.json")["file_hashes"]
    planned = read(ROOT / "protocol.json")["splits"]
    planned["stress"] = ["normal b", "rl40 alt--many unsteady tests"]
    same(sorted(splits), sorted(planned), "Partition names")
    result, seen = {}, set()
    for part, ids in planned.items():
        same(sorted(splits[part]), sorted(ids), f"{part} run list")
        check(not seen.intersection(ids), f"Run shared with {part}")
        seen.update(ids)
        path = prepared / (part + ".npz")
        if part == "stress":
            path = ROOT / "prepared_physics/stress.npz"
            expected = read(path.with_suffix(".json"))["sha256"]
        else:
            expected = hashes[path.name]
        check(sha256(path.read_bytes()).hexdigest() == expected, f"{part} source changed")
        with np.load(path, allow_pickle=False) as source:
            meta = {k:source[k] for k in ("run", "row", "family", "segment", "time_s")}
        same(np.unique(meta["run"]), sorted(ids), f"{part} prepared experiments")
        for name in ids:
            ind = np.flatnonzero(meta["run"] == name)
            check(np.all(np.diff(ind) == 1) and np.all(np.diff(meta["row"][ind]) >= 24)
                  and len(set(meta["family"][ind])) == 1, f"Invalid experiment {name}")
        meta["y"] = np.array([NAMES.index(f) for f in meta["family"]])
        result[part] = meta
    return result


def predictions(report, source):
    selected = report["selected"]
    lock = locked_selection(report)
    check(lock["training_windows"] == len(source["train"]["y"]), "Wrong training count")
    same(report["classes"], NAMES, "Class order")
    check(selected in MODELS, "Unknown classifier")
    validation, results = {}, {}
    for part in PARTS:
        meta = source[part]
        with np.load(STUDY / (part + ".npz"), allow_pickle=False) as a:
            for k in ("run", "row", "segment", "family", "y"):
                same(a[k], meta[k], f"{part} prediction alignment, {k}")
            for model in MODELS:
                p = a[model]
                label = f"{part}/{model}"
                check(p.shape == (len(meta["y"]),len(NAMES)) and np.isfinite(p).all()
                      and np.all((0 <= p) & (p <= 1))
                      and np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5),
                      f"{label} invalid probability matrix")
                if model == selected:
                    results[part] = p
                if part not in ("validation", "test"):
                    continue
                recalc = metrics(meta["y"], p.argmax(axis=1))
                saved = report["metrics"][part][model]
                same(saved["confusion"], recalc["confusion"], label + " confusion matrix")
                for k in ("accuracy", "precision", "recall", "f1"):
                    check(math.isclose(saved[k], recalc[k], abs_tol=1e-10, rel_tol=1e-10),
                          f"{label} wrong {k}")
                for family, values in recalc["per_class"].items():
                    for k, expected in values.items():
                        check(math.isclose(saved["per_class"][family][k], expected,
                                           abs_tol=1e-10, rel_tol=1e-10),
                              f"{label} wrong {family} {k}")
                if part == "validation":
                    same(lock["validation"][model]["confusion"], recalc["confusion"],
                         label + " pre-test confusion matrix")
                    validation[model] = recalc["f1"], recalc["accuracy"]
                print(f"{label}   accuracy {recalc['accuracy']:.4f}   macro F1 {recalc['f1']:.4f}")
    check(validation[selected] == max(validation.values()),
          "Expected highest validation macro F1, accuracy breaking ties")
    return results


def original_alarms(part, meta, threshold):
    with np.load(ALARMS / (part + ".npz"), allow_pickle=False) as f:
        for k in ("run", "row", "family", "segment", "time_s"):
            same(f[k], meta[k], f"{part} old alarm alignment, {k}")
        scores, changing, bypass = f["score"], f["changing"], f["bypass"]
        flags = scores > threshold
        same(f["warning"], flags, f"{part} primary")
    dt = meta["time_s"][1:, 0] - meta["time_s"][:-1, -1]
    resets = np.r_[True, (meta["run"][1:] != meta["run"][:-1]) |
                   (np.diff(meta["row"]) != 24) | (np.diff(meta["segment"]) != 0) |
                   (dt < 5) | (dt > 15)]
    # Work on complete alert episodes, marking only the suffix after confirmation.
    confirmed = np.zeros(len(flags), bool)
    starts = np.flatnonzero(flags & (resets | np.r_[True, ~flags[:-1]]))
    ends = np.flatnonzero(flags & np.r_[resets[1:] | ~flags[1:], True])
    for start, end in zip(starts, ends, strict=True):
        first = start + (2 if resets[start] or changing[start] else 0)
        trips = np.flatnonzero(bypass[start:end+1])
        if len(trips):
            first = min(first, start + int(trips[0]))
        confirmed[first:end+1] = True
    if part != "validation":
        with np.load(ALARMS / "rotation" / (part + ".npz"), allow_pickle=False) as old:
            for k, ref in (("original",flags),("gap",confirmed),("start",resets)):
                same(old[k], ref, f"{part} baseline {k}")
    return dict(score=scores, warning=flags, confirmed=confirmed, restart=resets,
                changing=changing, bypass=bypass)


def check_dashboard(data, selected, source, results):
    check(data["diagnosis"]["selected"] == selected, "Dashboard classifier differs")
    threshold = read(ROOT / "experiments/rp1043-charge-followup/locked.json")["threshold"]
    check(data["threshold"] == threshold, "Dashboard primary cutoff changed")
    runs = data["runs"]
    same(sorted(r["id"] for r in runs), sorted(str(n) for p in PARTS for n in set(source[p]["run"])),
         "Dashboard runs")
    for part in PARTS:
        meta = source[part]
        original = original_alarms(part, meta, threshold)
        windows = []
        for r in runs:
            if r["split"] != part:
                continue
            for j, w in enumerate(r["windows"], start=1):
                i = len(windows)
                check((r["id"],r["family"],w["index"],w["segment"],w["start"],w["end"]) ==
                      (meta["run"][i],meta["family"][i],j,meta["segment"][i],
                       meta["time_s"][i,0],meta["time_s"][i,-1]), f"{part} dashboard alignment {i}")
                windows.append(w)
        for key, old in original.items():
            same([w[key] for w in windows], old, f"{part} dashboard {key}")
        diagnostics = [w["diagnosis"] for w in windows]
        p = results[part]
        np.testing.assert_allclose([x["scores"] for x in diagnostics], p, rtol=0, atol=1e-6)
        top = p.argmax(axis=1)
        same([x["top"] for x in diagnostics], top, f"{part} top class")
        ranked = np.sort(p, axis=1)
        uncertain = (top == 0) | (ranked[:, -1] < .55) | ((ranked[:, -1] - ranked[:, -2]) < .15)
        status = np.select([~original["warning"], ~original["confirmed"], uncertain],
                           ["clear","pending","uncertain"], default="identified")
        same([x["status"] for x in diagnostics], status, f"{part} displayed decision")
        shown = status == "identified"
        correct = int((shown & (top == meta["y"])).sum())
        print(f"{part}   confirmed {int(original['confirmed'].sum())}   "
              f"identified {int(shown.sum())}   correct {correct}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-only", action="store_true", help="Skip the dashboard until exported.")
    args = parser.parse_args()
    report = read(STUDY / "results.json")
    source = source_partitions(report["splits"])
    results = predictions(report, source)
    if not args.predictions_only:
        check_dashboard(read(VIEWER), report["selected"], source, results)
    print("Classification checks passed")


if __name__ == "__main__":
    main()
