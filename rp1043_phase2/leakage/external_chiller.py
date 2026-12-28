"""Apply the retained model and both locked candidates without re-fitting or recalibration."""
import argparse
import json
from pathlib import Path

import numpy as np

from dataset import CFG
from evaluation import summarize
from prepare import data_mask, digest, window_index
from targeted.channels import FIELDS, load


def fingerprints(x):
    # Compare even if the source renamed a run or shifted a window boundary by a few rows.
    return {digest(row.tobytes()) for row in np.ascontiguousarray(x[..., :9], dtype="<f4").reshape(-1, 9)}


def prepare(source, prior):
    if source["columns"].tolist() != FIELDS or source["units"].item() != "RP-1043":
        raise ValueError("Use the exact recorded channel order and RP-1043 units")
    run, x = source["run"], source["x"]
    sec, state, severity = (source[k] for k in ("time_s", "status", "undercharge_pct"))
    if (run.dtype.kind != "U" or run.ndim != 1 or not len(run) or x.shape != (len(run), len(FIELDS))
            or any(v.shape != run.shape for v in (sec, state, severity))
            or not np.isin(severity, [0, 5, 10]).all() or not (severity == 0).any() or not (severity > 0).any()):
        raise ValueError("Supply a healthy run and independent 5% or 10% undercharge runs")
    pieces, observed, levels_seen = [], set(), set()
    for name in np.unique(run):
        rows = np.flatnonzero(run == name)
        level = np.unique(severity[rows])
        if not name.strip() or (np.diff(rows) != 1).any() or len(level) != 1:
            raise ValueError("Use one contiguous recording per run with one known condition")
        raw = np.column_stack((sec[rows], state[rows], x[rows]))
        ix, seg = window_index(raw[:, 0], data_mask(raw, CFG), CFG)
        if not len(ix):
            raise ValueError("No complete eligible windows for " + name)
        values = x[rows[ix]].astype("<f4")
        if not np.isfinite(values).all():
            raise ValueError("Invalid measurements")
        keys = fingerprints(values)
        if keys & prior or keys & observed:
            raise ValueError("Repeated original or cross-run measurements, verify provenance")
        observed.update(keys)
        # A run supplies labels for reporting only. It is never supplied to the estimator as a number.
        levels_seen.add(int(level[0]))
        pieces.append(dict(x=values, time_s=sec[rows[ix]], run=run[rows[ix[:, 0]]], segment=seg,
            row=ix[:, 0]+2, y=np.full(len(ix), int(level[0] > 0)), level_code=np.full(len(ix), int(level[0])),
            family=np.full(len(ix), "rl" if level[0] else "normal")))
    if 0 not in levels_seen or len(levels_seen) < 2:
        raise ValueError("Missing eligible class")
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def evaluate(source_path):
    from leakage.evaluate_pressure import PressureDetector
    from leakage.validate import Candidate, OUT, PARTS, inputs
    prior = set()
    for p in ("train", *PARTS):
        prior.update(fingerprints(load(p)["x"]))
    with np.load(OUT / "challenge.npz", allow_pickle=False) as saved:
        prior.update(fingerprints(saved["x"]))
    with np.load(source_path, allow_pickle=False) as source:
        equipment = str(source["equipment_id"].item()).strip()
        if not equipment or equipment.lower().replace("-", "") in ("rp1043", "1043"):
            raise ValueError("Provide a distinct equipment identifier")
        data = prepare(source, prior)
    experiment = Candidate()
    report = dict(equipment=equipment, sha256=digest(source_path.read_bytes()),
                  units="RP-1043", decision="fixed cutoffs", models={})
    for name, model in [("retained", experiment.previous), ("load", experiment), ("pressure", PressureDetector())]:
        scores = model.scores(inputs(data))
        summary = summarize(data, scores, model.threshold)
        summary["threshold"] = model.threshold
        for run, values in summary["by_run"].items():
            values["undercharge_pct"] = int(data["level_code"][data["run"] == run][0])
        report["models"][name] = summary
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.recordings), indent=2, allow_nan=False))
