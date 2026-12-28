"""Independently replay the RP-1043 ZIP against the prepared data. Read only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from workbooks import xlrd

HERE = Path(__file__).resolve().parent
FEATURES = "TEI TEO TCI TCO PRE PRC kW FWC FWE".split()
FOLDERS = {
    "Benchmark Tests": "normal",
    "Reduced condenser water flow": "fwc",
    "Reduced evaporator water flow": "fwe",
    "Refrigerant leak": "rl",
    "Refrigerant overcharge": "ro",
    "Condenser fouling": "cf",
    "Non-condensables in refrigerant": "nc",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_run(sheet, cfg, run, record, arrays, events, transitions, fingerprints):
    # A row cursor and a short buffer replace the builder's vectorized boundaries.
    headers = [str(x).strip() for x in sheet.row_values(0)]
    fields = ["Time", "Unit Status", *FEATURES]
    check(all(headers.count(k) == 1 for k in fields), f"{run}: ambiguous fields")
    cols = [headers.index(k) for k in fields]
    expected = np.flatnonzero(arrays["run"] == run)
    family = FOLDERS[Path(record["path"]).parent.name]
    level = 0 if family == "normal" else int(run.removeprefix(family))
    for key, value in (("family", family), ("level_code", level), ("y", int(level > 0))):
        check((arrays[key][expected] == value).all(), f"{run}: incorrect {key}")
    check(record["family"] == family and record["level_code"] == level, f"{run}: label")
    steps = cfg["steps"]
    previous = None
    history = []
    taken = 0
    segment = 0
    raw = sha256()
    stats = Counter(rows=sheet.nrows - 1, windows=0, active_rows=0, eligible=0)
    lo, hi = cfg["power_kw"]
    for j in range(1, sheet.nrows):
        vals = [sheet.cell_value(j, c) if sheet.cell_type(j, c) == xlrd.XL_CELL_NUMBER
                else math.nan for c in cols]
        tm, status, *sensors = vals
        power = sensors[6]
        raw.update(np.asarray(sensors, dtype="<f8").tobytes())
        on = status == cfg["status"]
        good = on and all(map(math.isfinite, vals)) and lo <= power <= hi
        stats["active_rows"] += int(on)
        stats["eligible"] += int(good)
        if previous is not None:
            last_t, last_on, last_good, last_kw, last_status = previous
            if on != last_on:
                kind = "entry" if on else "exit"
                events[kind].append((run, last_kw, power))
                transitions[f"{last_status:g} to {status:g}"] += 1
            if not (good and last_good and cfg["min_dt"] <= tm - last_t <= cfg["max_dt"]):
                history.clear()
                segment += 1
        previous = tm, on, good, power, status
        if not good:
            continue
        history.append((j + 1, tm, sensors))
        if len(history) < steps:
            continue
        at = f"{run} Excel row {history[0][0]}"
        check(taken < len(expected), f"{at}: missing window")
        i = expected[taken]
        start = int(arrays["row"][i])
        check(all(r == start + k for k, (r, _, _) in enumerate(history)), f"{at}: source rows")
        check(arrays["segment"][i] == segment, f"{at}: segment")
        t = np.asarray([h[1] for h in history], dtype="<f8")
        x = np.asarray([h[2] for h in history], dtype="<f4")
        check(t.tobytes() == arrays["time_s"][i].tobytes(), f"{at}: time mismatch")
        check(x.tobytes() == arrays["x"][i].tobytes(), f"{at}: sensor mismatch")
        signature = sha256(x.tobytes()).digest()
        check(signature not in fingerprints, f"{at}: duplicate measurement window")
        fingerprints.add(signature)
        taken += 1
        history.clear()
    stats["windows"] = taken
    stats["unused_tail_rows"] = stats["eligible"] - steps * taken
    check(raw.hexdigest() == record["sensor_sha256"], f"{run}: raw sensor digest")
    check(taken == len(expected) and taken > 0, f"{run}: extra or empty windows")
    for key, count in stats.items():
        check(count == record[key], f"{run}: unexpected {key}")
    return stats


def verify(archive, prepared):
    cfg = read_json(HERE / "protocol.json")
    records = read_json(prepared / "runs.json")
    audit = read_json(prepared / "audit.json")
    check(cfg == read_json(prepared / "protocol.json"), "Protocol differs from build")
    check(cfg["features"] == FEATURES and cfg["steps"] == 24 and cfg["status"] == 20,
          "Only the nine-sensor, 24-sample, code-20 protocol is supported")
    check(sha256(archive.read_bytes()).hexdigest() == cfg["archive_sha256"], "Wrong ZIP")
    parts = cfg["splits"]
    check(set(parts) == {"train", "validation", "test", "extra"}, "Unexpected split")
    selected = [n for names in parts.values() for n in names]
    check(len(selected) == len(set(selected)) == 36, "Missing or overlapping runs")
    check({n for n in records if records[n]["split"] != "excluded"} == set(selected),
          "Manifest differs from protocol")
    for filename in ["runs.json", "protocol.json", *(p + ".npz" for p in parts)]:
        check(sha256((prepared / filename).read_bytes()).hexdigest() == audit["file_hashes"][filename],
              f"{filename}: checksum mismatch")
    fingerprints, events, transitions, totals = set(), defaultdict(list), Counter(), Counter()
    with ZipFile(archive) as z:
        for part, names in parts.items():
            with np.load(prepared / f"{part}.npz", allow_pickle=False) as files:
                a = {k: files[k] for k in files}
            n = len(a["run"])
            check(set(a["run"]) == set(names), f"{part}: foreign or missing run")
            check(a["x"].shape == (n, 24, 9) and a["x"].dtype == "<f4", f"{part}: sensors")
            check(a["time_s"].shape == (n, 24) and a["time_s"].dtype == "<f8", f"{part}: times")
            for key in ["row", "run", "family", "level_code", "y", "segment"]:
                check(a[key].shape == (n,), f"{part}: invalid {key} shape")
            check(np.bincount(a["y"], minlength=2).tolist() == cfg["expected"][part],
                  f"{part}: wrong class counts")
            for run in names:
                record = records[run]
                source = record["path"]
                check(record["split"] == part and Path(source).name == run + ".xls",
                      f"{run}: wrong source or partition")
                book = xlrd.open_workbook(file_contents=z.read(source), on_demand=True)
                try:
                    totals.update(verify_run(book.sheet_by_name("Complete Data Set"), cfg, run,
                                             record, a, events, transitions, fingerprints))
                finally:
                    book.release_resources()
    for field in totals:
        check(totals[field] == audit["totals"][field], f"Audit mismatch for {field}")
    summary = {}
    for kind in ["entry", "exit"]:
        values = events[kind]
        counts = Counter(v[0] for v in values)
        check(set(counts) == set(selected), f"Missing {kind} transitions")
        summary[kind] = {"events": len(values), "runs": len(counts),
                         "multiple_events": {r: v for r, v in counts.items() if v > 1}}
        for pos, label in [(1, "before_kw"), (2, "after_kw")]:
            power = [v[pos] for v in values]
            summary[kind][label] = {"min": min(power), "median": median(power), "max": max(power)}
    return {"verified_runs": len(selected), "totals": dict(totals),
            "timestamps_checked": len(fingerprints) * 24,
            "float32_values_checked": len(fingerprints) * 24 * 9,
            "transitions": dict(transitions), "boundary_power": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parent / "RP-1043" / "ASHRAE RP-1043.zip")
    parser.add_argument("--prepared", type=Path, default=HERE / "prepared")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.prepared), indent=2, allow_nan=False))
