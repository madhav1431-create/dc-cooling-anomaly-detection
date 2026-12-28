"""Read the locked detector and evaluate old and new methods on the same RP-1043 sequences."""
from pathlib import Path
from zipfile import ZipFile
import joblib
import numpy as np

from dataset import CFG, HERE, DATA, select
from evaluation import cutoff
from experiment import record_scores
from prepare import DEFAULT_ZIP, digest, numeric, data_mask, window_index, write_json
from targeted.channels import FIELDS, load
from targeted.physics import summary
from targeted.score import read
from targeted.confirm import Followup
from targeted.charge import DEST, fit_dev
from leakage.develop import STUDY, LOCK, calibrate
from leakage.signals import combined_score, fit_reference, all_signals, previous_score
from leakage.legacy import intact
from workbooks import xlrd

OUT = STUDY / "evaluation"
# Three distinct controls per evaluation group, with the next group used only for calibration.
CONTROLS = [("normal", "normal cf4", "normal cf6"), ("normal r", "normal cf2", "normal eo"),
            ("normal1", "normal r1", "normal nc"), ("normal2", "normal cf", "normal cf5")]
PARTS = ("validation", "test", "extra", "stress")


def checked():
    cfg = read(LOCK)
    for rel, expected in cfg["hashes"].items():
        if digest((HERE / rel).read_bytes()) != expected:
            raise ValueError("Dependency changed " + rel)
    if cfg["columns"] != FIELDS or cfg["choice"] != "load/average/0.08":
        raise ValueError("Unexpected model contract")
    return cfg


def inputs(d):
    return {k: d[k] for k in ("x", "row", "segment", "run")}


def join(pieces):
    return {k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]}


def challenge(cfg):
    """Fresh near-normal and questionable-flow tests. These have no reliable binary target."""
    if digest(DEFAULT_ZIP.read_bytes()) != CFG["archive_sha256"]:
        raise ValueError("Archive mismatch")
    manifest = read(DATA / "runs.json")
    pieces, audit = [], {}
    with ZipFile(DEFAULT_ZIP) as z:
        for name in cfg["challenge"]:
            rec = manifest[name]
            if rec["split"] != "excluded":
                raise ValueError("Unexpected overlap")
            book = xlrd.open_workbook(file_contents=z.read(rec["path"]), on_demand=True)
            try:
                columns = ["Time", "Unit Status", *FIELDS]
                if name == "near normal1":
                    a, audit[name] = intact(book, columns)
                    if audit[name]["rejected_first_rows"] != [1] or audit[name]["anchor_matches"] != 430:
                        raise ValueError("Unexpected legacy workbook changes")
                else:
                    a = numeric(book.sheet_by_name("Complete Data Set"), columns)
                    if name == "near normal2":
                        other, audit[name] = intact(book, columns)
                        np.testing.assert_array_equal(a, other)
            finally:
                book.release_resources()
            ix, seg = window_index(a[:, 0], data_mask(a, CFG), CFG)
            audit.setdefault(name, {}).update(windows=len(ix), eligible=int(data_mask(a, CFG).sum()))
            if not len(ix):
                raise ValueError("No eligible readings " + name)
            pieces.append(dict(x=a[ix, 2:].astype("<f4"), row=ix[:, 0]+2, segment=seg,
                               run=np.full(len(ix), name), time_s=a[ix, 0]))
    return join(pieces), audit


class Candidate:
    def __init__(self):
        self.cfg = checked()
        self.previous = Followup()
        self.threshold = self.cfg["threshold"]
        self.reference = joblib.load(STUDY / "reference.joblib")

    def pair(self, d):
        d = inputs(d)
        stats = summary(d["x"])
        before = previous_score(d, stats, self.previous.estimators[:3])
        evidence = all_signals(d, stats, self.reference)[self.cfg["choice"]]
        return before, combined_score(before, evidence, self.cfg["calibration"])

    def scores(self, d):
        return self.pair(d)[1]


def positions(d, old, new):
    result = {}
    for r in np.unique(d["run"]):
        mask = d["run"] == r
        a, b = old[mask], new[mask]
        first = lambda x: int(np.flatnonzero(x)[0]+1) if x.any() else None
        result[str(r)] = dict(n=len(a), before=int(a.sum()), after=int(b.sum()),
                              gained=int((b & ~a).sum()), lost=int((a & ~b).sum()),
                              first_before=first(a), first_after=first(b))
    return result


def grouped(all_data, cfg, dest):
    """Refit all parameters, including the previous detector. Never fit on the alternate run."""
    pool = join([all_data[k] for k in ("train", "validation", "test", "stress")])
    healthy = np.isin(pool["run"], sum(CONTROLS, ()))
    charge = pool["family"] == "rl"
    # Keep non-charge fault training fixed and never import the other mild test faults.
    other = np.isin(pool["run"], CFG["splits"]["train"]) & (pool["y"] == 1) & ~charge
    results = {}
    for i, level in enumerate(cfg["held_levels"]):
        ca = np.isin(pool["run"], CONTROLS[(i+1) % 4])
        test = np.isin(pool["run"], CONTROLS[i]) | (charge & (pool["level_code"] == level))
        fit = (healthy | other | (charge & np.isin(pool["run"], ["rl10", "rl20", "rl30", "rl40"]))) & ~ca & ~test
        tr, cal, ev = [select(pool, m) for m in (fit, ca, test)]
        ids = [set(d["run"]) for d in (tr, cal, ev)]
        if any(a & b for a, b in [(ids[0], ids[1]), (ids[0], ids[2]), (ids[1], ids[2])]):
            raise ValueError("Repeated experiment in refit")
        if (cal["y"].any() or set(tr["level_code"][tr["family"] == "rl"]) != set(cfg["held_levels"]) - {level}
                or set(ev["level_code"][ev["family"] == "rl"]) != {level}):
            raise ValueError("Charge severity overlap")
        fs = summary(tr["x"])
        base = fit_dev(tr, fs)
        reference = fit_reference(tr, fs)
        def parts(d):
            d = inputs(d)
            s = summary(d["x"])
            return previous_score(d, s, base), all_signals(d, s, reference)[cfg["choice"]]
        before_c, zc = parts(cal)
        params, threshold = calibrate(before_c, zc)
        before, z = parts(ev)
        after = combined_score(before, z, params)
        after_c = combined_score(before_c, zc, params)
        folder = dest / f"level_{level}"
        folder.mkdir()
        old_cut = cutoff(before_c)
        saved = dict(train=sorted(ids[0]), calibration=sorted(ids[1]), test=sorted(ids[2]),
                     previous_threshold=old_cut, threshold=threshold, scale=params,
                     paired=positions(ev, before > old_cut, after > threshold))
        for key, data, s, th in (("old_cal", cal, before_c, old_cut), ("cal", cal, after_c, threshold),
                                 ("old", ev, before, old_cut), ("new", ev, after, threshold)):
            saved[key] = record_scores(folder, key, data, s, th)
        results[str(level)] = saved
        print("Refit", level, saved["paired"][f"rl{level}"], "healthy flags", saved["old"]["fp"],
              saved["new"]["fp"], "of", saved["new"]["healthy_windows"], flush=True)
    return results


def main():
    detector = Candidate()
    cfg = detector.cfg
    data = {k: load(k) for k in ("train", *PARTS)}
    fresh, audit = challenge(cfg)
    if set(fresh["run"]) & set().union(*(set(d["run"]) for d in data.values())):
        raise ValueError("Overlap with fresh challenge")
    OUT.mkdir(exist_ok=False)
    result = {"fixed": {}, "comparison": {}, "lock_sha256": digest(LOCK.read_bytes()), "audit": audit}
    for part in PARTS:
        d = data[part]
        old, new = detector.pair(d)
        with np.load(DEST / "final" / (part + "_scores.npz"), allow_pickle=False) as saved:
            np.testing.assert_allclose(old, saved["score"], rtol=1e-12, atol=1e-12)
            for k in ("run", "row", "segment", "family", "level_code", "y"):
                np.testing.assert_array_equal(d[k], saved[k])
        if part == "validation":
            np.testing.assert_allclose(cutoff(new[d["y"] == 0]), detector.threshold, atol=1e-12, rtol=1e-12)
        result["fixed"][part] = record_scores(OUT, part, d, new, detector.threshold)
        pairs = positions(d, old > detector.previous.threshold, new > detector.threshold)
        result["comparison"][part] = pairs
        print(part, {k: (v["before"], v["after"]) for k, v in pairs.items()}, flush=True)
    old, new = detector.pair(fresh)
    result["new_challenges"] = positions(fresh, old > detector.previous.threshold, new > detector.threshold)
    np.savez_compressed(OUT / "challenge.npz", **fresh, old=old, new=new)
    print("New runs", result["new_challenges"], flush=True)
    result["grouped"] = grouped(data, cfg, OUT)
    write_json(OUT / "results.json", result)
    files = [p for p in OUT.rglob("*") if p.is_file()] + [Path(__file__), LOCK, HERE / "leakage/legacy.py"]
    write_json(OUT / "complete.json", {p.relative_to(HERE).as_posix(): digest(p.read_bytes()) for p in files})


if __name__ == "__main__":
    main()
