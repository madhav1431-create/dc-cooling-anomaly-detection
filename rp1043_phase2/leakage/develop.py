"""Fit, compare on development runs, and freeze before reading evaluation or challenge inputs."""
from pathlib import Path
import joblib
import numpy as np

from dataset import select, HERE
from evaluation import cutoff
from prepare import write_json, digest
from targeted.charge import fit_dev, get_base, DEST
from targeted.channels import load, FIELDS
from targeted.physics import summary, subset
from targeted.learn import split_masks
from leakage.portable import ROOT
from leakage.signals import all_signals, combined_score, fit_reference, previous_score

STUDY = ROOT / "detector"
LOCK = STUDY / "locked.json"
CHALLENGE = ["near normal1", "near normal2", "near normal3", "normal cf3", "normal dpv"]


def calibrate(old, signal):
    mid = float(np.median(signal))
    width = max(cutoff(signal) - mid, 1e-5)
    params = [mid, width, cutoff(old)]
    return params, cutoff(combined_score(old, signal, params))


def grade(d, score, threshold):
    flag = score > threshold
    groups = {str(f): float(flag[d["family"] == f].mean()) for f in np.unique(d["family"])}
    rl = np.flatnonzero(d["family"] == "rl")
    alerts = np.flatnonzero(flag[rl])
    return dict(groups, first=int(alerts[0] + 1) if len(alerts) else len(rl) + 1,
                threshold=float(threshold))


def screen(fit, cal, ev, fs, cs, es, final=False):
    if set(fit["run"]) & (set(cal["run"]) | set(ev["run"])) or cal["y"].any():
        raise ValueError("Training overlap or calibration contains faults")
    base = get_base() if final else fit_dev(fit, fs)
    ref = fit_reference(fit, fs)
    bc = previous_score(cal, cs, base)
    be = previous_score(ev, es, base)
    if final:
        with np.load(DEST / "final/validation_scores.npz", allow_pickle=False) as src:
            np.testing.assert_allclose(src["score"], be, atol=1e-12, rtol=1e-12)
        joblib.dump(ref, STUDY / "reference.joblib", compress=3)
    c = all_signals(cal, cs, ref)
    e = all_signals(ev, es, ref)
    results = {"previous": grade(ev, be, cutoff(bc))}
    for key in c:
        params, threshold = calibrate(bc, c[key])
        score = combined_score(be, e[key], params)
        results[key] = dict(grade(ev, score, threshold), calibration=params)
    return results


def rank(folds, va, prev):
    fp = np.array([f["normal"] for f in folds])
    recall = np.array([f["rl"] for f in folds])
    cf = np.mean([f["cf"] for f in folds])
    if (fp.mean() > .02 or max(fp) > .04 or va["normal"] > .01
            or min(va[k] for k in ("nc", "fwc", "fwe", "ro", "cf")) < .95
            or min(np.mean([f[k] for f in folds]) for k in ("fwc", "fwe", "ro")) < .95
            or cf < prev["cf"] - .025 or va["rl"] < .90):
        return None
    # Prefer consistent lower-severity coverage and fewer healthy alarms.
    return float(.60 * recall.mean() + .20 * recall.min() + .15 * va["rl"] + .05 * cf
                 - 2.0 * fp.mean() - .001 * np.mean([min(f["first"], 20) for f in folds]))


def run():
    STUDY.mkdir(parents=True, exist_ok=False)
    tr, va = load("train"), load("validation")
    ts, vs = summary(tr["x"]), summary(va["x"])
    folds = []
    for i in range(4):
        masks = split_masks(tr, i)
        folds.append(screen(*[select(tr, m) for m in masks], *[subset(ts, m) for m in masks]))
        print("Completed healthy-run rotation", i+1, flush=True)
    healthy = va["y"] == 0
    val = screen(tr, select(va, healthy), va, ts, subset(vs, healthy), vs, True)
    results = {}
    before = {"cf": np.mean([f["previous"]["cf"] for f in folds])}
    for name in val:
        rows = [f[name] for f in folds]
        avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "calibration"}
        results[name] = dict(folds=rows, cv=avg, validation=val[name], rank=rank(rows, val[name], before))
    write_json(STUDY / "development.json", results)
    eligible = {k: v["rank"] for k, v in results.items() if k != "previous" and v["rank"] is not None}
    if not eligible:
        raise ValueError("No model met development safeguards")
    choice = max(eligible, key=eligible.get)
    for k in ["previous", *sorted(eligible, key=eligible.get, reverse=True)[:5]]:
        a = results[k]
        print(k, {t: round(a["cv"][t], 4) for t in ("rl", "cf", "normal", "first")}, a["rank"])
    paths = [STUDY / "development.json", STUDY / "reference.joblib", DEST / "locked.json",
             DEST / "detector.joblib", HERE / "protocol.json", HERE / "leakage/signals.py", Path(__file__),
             HERE / "targeted/charge.py", HERE / "targeted/combined.py", HERE / "targeted/physics.py",
             HERE / "targeted/channels.py", HERE / "improvement/persistence.py", HERE / "improvement/signals.py",
             HERE / "evaluation.py"]
    lock = dict(choice=choice, candidates=len(val)-1, eligible=len(eligible), columns=FIELDS,
                calibration=val[choice]["calibration"], threshold=val[choice]["threshold"],
                challenge=CHALLENGE, held_levels=[10, 20, 30, 40],
                selection="4 rotating pairs, hold 20% fixed, rank and calibrate before scoring",
                hashes={p.relative_to(HERE).as_posix(): digest(p.read_bytes()) for p in paths})
    write_json(LOCK, lock)
    print("Locked", choice, "eligible", len(eligible), "threshold", lock["threshold"])


if __name__ == "__main__":
    run()
