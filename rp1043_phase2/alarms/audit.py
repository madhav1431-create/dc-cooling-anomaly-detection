"""Verify results against per-window data and independently check startup-aware streaming."""
import numpy as np

from alarms.compare import SAVE, read, record, join, select, OUT, load, digest
from alarms.notifications import GapPolicy
from alarms.robustness import WORK


def main():
    base, new = read(SAVE / "results.json"), read(WORK / "results.json")
    if digest((SAVE/"results.json").read_bytes()) != new["parent_sha256"]:
        raise ValueError("Previous results changed")
    parts = {k:load(k) for k in ("train", "validation", "test", "stress", "extra")}
    pool = join([parts[k] for k in ("train", "validation", "test", "stress")])
    for level, meta in read(OUT / "results.json")["grouped"].items():
        parts["level_"+level] = select(pool, np.isin(pool["run"], meta["test"]))
    with np.load(OUT / "challenge.npz", allow_pickle=False) as a:
        parts["unlabelled"] = {k:a[k] for k in ("run", "x", "row", "segment", "time_s")}
    names = ("warning", "transition_confirmed", "range_confirmed", "gap", "majority", "combined")
    report = {"checked_windows":0, "healthy":{}, "per_run":{}}
    for part, d in parts.items():
        if part in ("train", "validation"):
            continue
        grouped = part.startswith("level_")
        if grouped:
            level = part.split("_")[1]
            prev, rotation = base["grouped"][level], new["grouped"][level]
        else:
            prev = base[part] if part == "unlabelled" else base["fixed"][part]
            rotation = new["fixed"]
        rotated = rotation["evaluation"][part]
        saved = {}
        for path, meta in [(SAVE, prev), (WORK, rotated)]:
            p = path/(part+".npz")
            if digest(p.read_bytes()) != meta["rows_sha256"]:
                raise ValueError("Scores changed " + part)
            with np.load(p, allow_pickle=False) as f:
                saved.update({k:f[k] for k in f.files})
        for k in ("run", "row", "segment", "time_s"):
            np.testing.assert_array_equal(saved[k], d[k])
        policy = GapPolicy(prev["threshold"], prev["healthy_max"], prev["flow_center"])
        for i in range(len(d["run"])):
            decision = policy.update(saved["score"][i], *[d[k][i] for k in ("x","time_s","run","row","segment")])
            if decision.gap_confirmed != saved["gap"][i] or decision.first_after_reset != saved["start"][i]:
                raise ValueError(f"Streaming mismatch at {part}/{i}")
        report["checked_windows"] += len(d["run"])
        votes = np.zeros(len(d["run"]), int)
        for scores, member in zip(saved["scores"], rotation["members"], strict=True):
            a,b,c = set(member["train"]), set(member["calibration"]), set(d["run"])
            if a & b or a & c or b & c:
                raise ValueError("Train, calibration or test overlap")
            votes += scores > member["threshold"]
        np.testing.assert_array_equal(votes, saved["votes"])
        np.testing.assert_array_equal(saved["majority"], (votes*2 > len(rotation["members"])) | saved["bypass"])
        report["per_run"][part] = {}
        for r in np.unique(d["run"]):
            run = d["run"] == r
            row = {"windows":int(run.sum())}
            for k in names:
                flags = saved[k][run]
                count = int(flags.sum())
                bursts = int((flags & (saved["start"][run] | np.r_[True, ~flags[:-1]])).sum())
                expected = (prev["runs"][str(r)][k] if k in names[:3]
                            else rotated["methods"][k]["runs"][str(r)])
                if (count, bursts) != (expected["flags"], expected["bursts"]):
                    raise ValueError("Run total mismatch")
                row[k] = dict(windows=count, episodes=bursts, first=expected["first"])
            report["per_run"][part][str(r)] = row
        if "y" not in d:
            continue
        bucket = report["healthy"].setdefault("grouped" if grouped else part, {})
        for label, scope in (("changing", saved["changing"]),
                             ("start_without_change", saved["start"] & ~saved["changing"]),
                             ("other", ~(saved["changing"] | saved["start"]))):
            mask = scope & (d["y"] == 0)
            row = bucket.setdefault(label, {k:0 for k in ("windows", *names)})
            row["windows"] += int(mask.sum())
            for k in names:
                row[k] += int(saved[k][mask].sum())
    record(WORK/"audit.json", report)
    print(report["checked_windows"], "window decisions checked")
    print(report["healthy"]["grouped"])


if __name__ == "__main__":
    main()
