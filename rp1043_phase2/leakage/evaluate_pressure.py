"""Check the locked second candidate against the same fixed and refitted base scores."""
from pathlib import Path
import numpy as np
import joblib
from dataset import HERE, select
from experiment import record_scores
from prepare import digest, write_json
from targeted.channels import load, FIELDS
from targeted.confirm import Followup
from targeted.score import read
from targeted.physics import summary
from targeted.charge import DEST
from leakage.pressure import DIR, LOCK, fit, indicators, limits, combine
from leakage.validate import OUT, checked, join, inputs, positions, PARTS

REPORT = DIR / "evaluation"


def verify():
    checked()
    for rel, sha in read(OUT / "complete.json").items():
        if digest((HERE / rel).read_bytes()) != sha:
            raise ValueError("Changed first experiment " + rel)
    cfg = read(LOCK)
    for rel, sha in cfg["hashes"].items():
        if digest((HERE / rel).read_bytes()) != sha:
            raise ValueError("Changed pressure dependency " + rel)
    if cfg["columns"] != FIELDS:
        raise ValueError("Changed inputs")
    return cfg


def signal(ref, d, cfg):
    x = inputs(d)
    return indicators(ref, x, summary(x["x"]))[cfg["choice"].rsplit("/", 1)[0]]


class PressureDetector:
    """Use the same ordered 24-reading windows as the preceding detector."""
    def __init__(self):
        self.cfg = verify()
        self.reference = joblib.load(DIR / "reference.joblib")
        self.previous = Followup()
        self.params = self.cfg["calibration"]
        self.threshold = self.params["threshold"]
        if self.previous.threshold != self.threshold:
            raise ValueError("Expected the previous alarm cutoff")

    def scores(self, d):
        return combine(self.previous.scores(inputs(d)), signal(self.reference, d, self.cfg), self.params)


def refits(data, cfg, prior):
    # The previous experiment already refit every previous detector component in each fold.
    # Reuse those exact held-out scores. Fit the new regression from scratch in that fold.
    pool = join([data[k] for k in ("train", "validation", "test", "stress")])
    result = {}
    for level in cfg["held_levels"]:
        meta = prior["grouped"][str(level)]
        tr, ca, ev = [select(pool, np.isin(pool["run"], meta[k])) for k in ("train", "calibration", "test")]
        if level in tr["level_code"][tr["family"] == "rl"] or ca["y"].any():
            raise ValueError("Fault in calibration or level in training")
        ref = fit(tr, summary(tr["x"]))
        folder = REPORT / f"level_{level}"
        folder.mkdir()
        saved = {k: meta[k] for k in ("train", "calibration", "test")}
        for part, d, old_label in (("cal", ca, "old_cal"), ("new", ev, "old")):
            with np.load(OUT / folder.name / (old_label + "_scores.npz"), allow_pickle=False) as f:
                for field in ("run", "segment", "row", "y", "level_code"):
                    np.testing.assert_array_equal(f[field], d[field])
                old = f["score"]
            z = signal(ref, d, cfg)
            if part == "cal":
                params = limits(old, z, cfg["calibration"]["mixing"])
                if params["threshold"] != meta["previous_threshold"]:
                    raise ValueError("Refit cutoff mismatch")
                saved["calibration_params"] = params
            s = combine(old, z, params)
            saved[part] = record_scores(folder, part, d, s, params["threshold"])
            if part == "new":
                saved["paired"] = positions(d, old > params["threshold"], s > params["threshold"])
        result[str(level)] = saved
        print(level, saved["paired"][f"rl{level}"], "healthy", saved["new"]["fp"], flush=True)
    return result


def main():
    model = PressureDetector()
    prior = read(OUT / "results.json")
    data = {k: load(k) for k in ("train", *PARTS)}
    REPORT.mkdir(exist_ok=False)
    result = dict(fixed={}, comparison={}, lock_sha256=digest(LOCK.read_bytes()))
    for part in PARTS:
        d = data[part]
        with np.load(DEST / "final" / (part + "_scores.npz"), allow_pickle=False) as base:
            old = base["score"]
        s = model.scores(d)
        if np.any(s < old - 1e-12):
            raise ValueError("Non-monotone score")
        if part == "validation":
            np.testing.assert_array_equal((s > model.threshold)[d["y"] == 0], (old > model.threshold)[d["y"] == 0])
        result["fixed"][part] = record_scores(REPORT, part, d, s, model.threshold)
        result["comparison"][part] = positions(d, old > model.threshold, s > model.threshold)
        print(part, {k:(a["before"], a["after"]) for k, a in result["comparison"][part].items()}, flush=True)
    with np.load(OUT / "challenge.npz", allow_pickle=False) as fresh:
        old = fresh["old"]
        new = model.scores(fresh)
        result["new_challenges"] = positions(fresh, old > model.threshold, new > model.threshold)
        np.savez_compressed(REPORT / "challenge.npz", old=old, new=new, run=fresh["run"], row=fresh["row"])
    print("New runs", result["new_challenges"], flush=True)
    result["grouped"] = refits(data, model.cfg, prior)
    write_json(REPORT / "results.json", result)
    files = [p for p in REPORT.rglob("*") if p.is_file()] + [Path(__file__), LOCK]
    write_json(REPORT / "complete.json", {p.relative_to(HERE).as_posix(): digest(p.read_bytes()) for p in files})


if __name__ == "__main__":
    main()
