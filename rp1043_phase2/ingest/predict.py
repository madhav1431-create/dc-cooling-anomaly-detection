"""Predict on one local recording without using its file name or labels as inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from alarms.notifications import GapPolicy
from dashboard.engine import CHANNELS, _verify_file
from dataset import CFG
from diagnosis.recipe import CLASSES, NAMES, status, validate_prob
from prepare import data_mask, window_index
from targeted.channels import FIELDS

HEADER = ["time_s", "Unit Status"] + [
    f"{k}[{unit.replace('°F', 'degF')}]" for k, _, unit in CHANNELS
]


def read_csv(source):
    """Return an unlabeled model batch and an accounting of rows used, skipped and left over."""
    if not hasattr(source, "read"):
        with Path(source).open("r", encoding="utf-8-sig", newline="") as stream:
            return read_csv(stream)
    if FIELDS != [k for k, _, _ in CHANNELS]:
        raise ValueError("Sensor definitions disagree with the training schema")
    reader = csv.reader(source, strict=True)
    header = next(reader, [])
    if len(header) != len(HEADER) or set(header) != set(HEADER):
        raise ValueError("Expected one column per field with exact units. See --template.")
    order = [header.index(k) for k in HEADER]
    rows = []
    for i, cells in enumerate(reader, start=2):
        if len(cells) != len(order):
            raise ValueError(f"Record {i} has {len(cells)} columns, expected {len(order)}")
        try:
            values = [float(cells[j]) for j in order]
        except ValueError as error:
            raise ValueError(f"Record {i} must contain only numbers") from error
        rows.append(values)
    if not rows:
        raise ValueError("The CSV has no readings")
    samples = np.asarray(rows, dtype=np.float64)
    finite = np.isfinite(samples).all(axis=1)
    if not finite.all():
        raise ValueError(f"Record {2+int((~finite).argmax())} has a non-finite value")
    if np.any(abs(samples[:, 2:]) > np.finfo(np.float32).max):
        raise ValueError("A sensor value exceeds the input data type")
    valid = data_mask(samples, CFG)
    ix, segment = window_index(samples[:, 0], valid, CFG)
    if not len(ix):
        raise ValueError("No complete 24-row running window at 5–15 second intervals")
    d = dict(x=samples[ix, 2:].astype("<f4"), time_s=samples[ix, 0],
             run=np.full(len(ix), "recording"), segment=segment, row=ix[:, 0]+2)
    counts = dict(rows=len(samples), excluded=int((~valid).sum()),
                  unused_tail=int(valid.sum()-ix.size), windows=len(ix),
                  usable_segments=len(np.unique(segment)))
    return d, counts


def _detector():
    """Load trusted project artifacts. Reuse the original validation reference."""
    from targeted.charge import DEST
    from targeted.confirm import Followup

    files = {k.replace("\\", "/"): v for k, v in json.loads((DEST/"complete.json").read_bytes()).items()}
    for name in ("locked.json", "detector.joblib"):
        _verify_file(DEST, files, name)
    detector = Followup()
    if detector.info["choice"] != "corroborate:0.25":
        raise ValueError("Unexpected primary model")
    with np.load(_verify_file(DEST, files, "final/validation_scores.npz"), allow_pickle=False) as f:
        high = f["score"][f["y"] == 0].max()
    policy = GapPolicy(detector.threshold, high, detector.estimators[0]["center"])
    return detector, policy


def classify(d, predict=None, model_name="Extra Trees", decide=None, *, trend=False, filter_trend=True):
    """Use read_csv output. Optional predict(d) returns seven scores per window in CLASSES order."""
    from diagnosis.replay import Diagnosis

    detector, policy = _detector()
    d = {k: d[k] for k in ("x", "time_s", "run", "segment", "row")}
    original = scores = detector.scores(d)
    reason = np.full(len(scores), "", dtype="<U32")
    if trend and filter_trend:
        from early.consistency import CheckedTrend
        scores, _, reason = CheckedTrend().assess(d, original, detector.threshold, detector.estimators[0])
    elif trend:
        from early.guard import GuardedTrend
        scores = GuardedTrend().extend(d, original, detector.threshold, detector.estimators[0]["ref"])
    if predict is None:
        predict = Diagnosis().predict
    if decide is None:
        decide = status
    prob = np.asarray(predict(d), dtype=float)
    validate_prob(prob)
    if len(prob) != len(d["x"]) or len(scores) != len(prob):
        raise ValueError("Window count changed during prediction")
    rows = []
    for i, (score, p) in enumerate(zip(scores, prob, strict=True)):
        x, t, seg, row = d["x"][i], d["time_s"][i], int(d["segment"][i]), int(d["row"][i])
        # A filtered warning clears the sequence. Keep the actual score for the chart and export.
        decision_score = detector.threshold if reason[i] else score
        event = policy.update(decision_score, x, t, str(d["run"][i]), row, seg)
        warning, confirmed = event.original.warning, event.gap_confirmed
        state = decide(p, warning, confirmed)
        name = NAMES[int(p.argmax())]
        rows.append(dict(window=i+1, first_record=row, segment=seg, start_s=t[0], end_s=t[-1],
                         restart=event.first_after_reset, anomaly_score=score, threshold=detector.threshold,
                         warning=warning, confirmed=confirmed, model=model_name, diagnosis_status=state,
                         displayed_fault=name if state == "identified" else "", raw_top_class=name,
                         **{"score_"+k: v for k, v in zip(CLASSES, p, strict=True)}))
        if trend:
            mode = "Thermal trend with consistency check" if filter_trend else "Earlier thermal trend"
            rows[-1].update(primary_mode=mode, original_score=original[i],
                            original_warning=bool(original[i] > detector.threshold),
                            unfiltered_warning=bool(score > detector.threshold),
                            filtered=bool(reason[i]), filter_reason=str(reason[i]),
                            extra_warning=bool(warning and original[i] <= detector.threshold))
    return rows


def export_csv(destination, records):
    """Only write a new file, leaving the source and earlier predictions intact."""
    if not records:
        raise ValueError("No predictions to export")
    path = Path(destination)
    if path.suffix.lower() != ".csv":
        raise ValueError("Choose a new .csv output file")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--template", type=Path, help="Write a header-only input example and exit")
    detectors = parser.add_mutually_exclusive_group()
    detectors.add_argument("--trend", action="store_true", help="Enable experimental thermal trend with consistency checks")
    detectors.add_argument("--unfiltered-trend", action="store_true", help="Reproduce the earlier thermal trend detector")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--specialist", action="store_true", help="Use only the thermal specialist for diagnosis")
    modes.add_argument("--baseline", action="store_true", help="Use only Extra Trees for diagnosis")
    args = parser.parse_args()
    try:
        if args.template is not None:
            if args.input or args.output or args.trend or args.unfiltered_trend or args.specialist or args.baseline or args.template.suffix.lower() != ".csv":
                parser.error("Use --template with just a new .csv path")
            with args.template.open("x", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(HEADER)
            return
        if not args.input or not args.output:
            parser.error("Use an input file and --output predictions.csv")
        d, counts = read_csv(args.input)
        mode = dict(trend=args.trend or args.unfiltered_trend, filter_trend=not args.unfiltered_trend)
        if args.specialist:
            from diagnosis.specialist import Specialist
            records = classify(d, predict=Specialist().predict, model_name="Thermal specialist", **mode)
        elif args.baseline:
            records = classify(d, **mode)
        else:
            from diagnosis.combined import Combined
            records = classify(d, predict=Combined().predict, model_name="Combined", **mode)
        export_csv(args.output, records)
        print(json.dumps(dict(**counts, filtered=sum(bool(r.get("filtered")) for r in records), warnings=sum(r["warning"] for r in records),
                              confirmed=sum(r["confirmed"] for r in records),
                              named=sum(bool(r["displayed_fault"]) for r in records))))
    except (ValueError, OSError, csv.Error) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
