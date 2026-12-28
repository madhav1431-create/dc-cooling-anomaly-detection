"""Independently audit the 12 saved seed-42 comparisons. Read only, NumPy only."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "prepared"
PROTOCOL = "rp1043-mild-v1"
RESULTS = ROOT / "experiments" / PROTOCOL
META = ("y", "family", "run", "segment", "row", "level_code")


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(actual, expected, label):
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{label} fields differ")
        for key, value in expected.items():
            compare(actual[key], value, f"{label}.{key}")
    elif isinstance(expected, float):
        check(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
              f"{label} got {actual}, expected {expected}")
    else:
        check(actual == expected, f"{label} got {actual}, expected {expected}")


def recalculate(d, flags):
    runs, faults, cm = {}, {}, Counter()
    last, bursts, exposure = None, 0, []
    for i, alarm in enumerate(flags.tolist()):
        run, family = str(d["run"][i]), str(d["family"][i])
        y = int(d["y"][i])
        cm[y, alarm] += 1
        for group, key, metric in ((runs, run, "flagged_fraction"), (faults, family, "recall")):
            if group is faults and not y:
                continue
            rec = group.setdefault(key, {"windows": 0, "flagged": 0})
            rec["windows"] += 1
            rec["flagged"] += int(alarm)
            rec[metric] = rec["flagged"] / rec["windows"]
        if not y:
            exposure.append(float(d["end_s"][i] - d["start_s"][i]) + 10)
        if not y and alarm:
            location = run, int(d["segment"][i]), int(d["row"][i])
            bursts += int(location != last)
            last = run, location[1], location[2] + 24
        else:
            last = None
    tn, fp, fn, tp = (cm[pair] for pair in product((0, 1), repeat=2))
    answer = dict(windows=len(flags), by_run=runs, by_fault=faults)
    if faults:
        answer.update(recall=tp / (tp + fn),
                      macro_recall=math.fsum(f["recall"] for f in faults.values()) / len(faults))
    if exposure:
        hours = math.fsum(exposure) / 3600
        answer.update(healthy_windows=tn + fp, false_alarms=fp, false_positive_rate=fp / (tn + fp),
                      healthy_hours=hours, false_alarm_bursts=bursts, bursts_per_healthy_hour=bursts / hours)
    if faults and exposure:
        answer.update(tn=tn, fp=fp, fn=fn, tp=tp, precision=tp / (tp + fp) if tp + fp else None,
                      f1=2 * tp / (2 * tp + fp + fn))
    return answer


def audit_run(name, sensors, omit, source, cfg, audit_hash):
    tag = f"{name}_{sensors}_{'omit_old_pump' if omit else 'all_pumps'}_42_final"
    folder = RESULTS / tag
    outputs = json.loads((folder / "complete.json").read_bytes())["outputs"]
    detector = "detector.keras" if name.startswith("lstm") else "detector.joblib"
    files = [detector, "settings.json"] + [f"{p}_{tail}" for p in source for tail in ("metrics.json", "scores.npz")]
    for filename in files:
        check(digest(folder / filename) == outputs[filename], f"{tag} checksum failed for {filename}")
    settings = json.loads((folder / "settings.json").read_bytes())
    healthy_only = name in ("lstm_ae", "iforest")
    expected = dict(protocol=PROTOCOL, detector=name, sensors=cfg["features"][:7 if sensors == "core" else 9],
                    omit_old_pump=omit, seed=42, purpose="final", healthy_only=healthy_only,
                    calibration_windows=422, calibration_target=0.01, rule="score > threshold",
                    data_audit_sha256=audit_hash, model_sha256=outputs[detector])
    compare({k: settings[k] for k in expected}, expected, tag)
    threshold = settings["threshold"]
    for part, original in source.items():
        label = f"{tag}/{part}"
        mask = np.ones(len(original["y"]), dtype=bool)
        if part == "validation":
            if healthy_only:
                mask &= original["y"] == 0
            if omit:
                mask &= original["run"] != "fwc30"
        d = {k: arr[mask] for k, arr in original.items()}
        with np.load(folder / f"{part}_scores.npz", allow_pickle=False) as stored:
            for field, values in d.items():
                check(np.array_equal(values, stored[field]), f"{label} source differs for {field}")
            score = stored["score"]
            check(score.shape == d["y"].shape and np.isfinite(score).all(), f"{label} invalid scores")
            flags = score > threshold
            check(np.array_equal(flags, stored["alarm"]), f"{label} invalid alarm decisions")
            if part == "validation":
                calibration = sorted(score[d["y"] == 0].tolist(), reverse=True)
                check(len(calibration) == 422 and threshold == calibration[4], f"{label} cutoff mismatch")
                check(sum(s > threshold for s in calibration) <= 4, f"{label} calibration budget exceeded")
        report = json.loads((folder / f"{part}_metrics.json").read_bytes())
        compare(report, recalculate(d, flags), label)
    print(f"Verified {tag}")


def main():
    audit = json.loads((DATA / "audit.json").read_bytes())
    for filename, checksum in audit["file_hashes"].items():
        check(digest(DATA / filename) == checksum, f"Prepared checksum failed for {filename}")
    cfg = json.loads((DATA / "protocol.json").read_bytes())
    check(cfg["id"] == PROTOCOL and cfg["steps"] == 24 and cfg["nominal_seconds"] == 10, "Wrong protocol")
    source = {}
    for part in ("validation", "test", "extra"):
        with np.load(DATA / f"{part}.npz", allow_pickle=False) as ref:
            d = {k: ref[k] for k in META}
            d["start_s"], d["end_s"] = ref["time_s"][:, 0], ref["time_s"][:, -1]
            check(set(d["run"]) == set(cfg["splits"][part]), f"Unexpected source runs for {part}")
            check(np.bincount(d["y"], minlength=2).tolist() == cfg["expected"][part], f"Unexpected {part} classes")
            source[part] = d
    for sensors, name in product(("core", "flows"), ("rf", "iforest", "lstm", "lstm_ae")):
        for omit in ((False, True) if name in ("rf", "lstm") else (False,)):
            audit_run(name, sensors, omit, source, cfg, digest(DATA / "audit.json"))
    print("All 12 configurations and 36 score files passed independent checks.")


if __name__ == "__main__":
    main()
