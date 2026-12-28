"""Build a versioned RP-1043 dataset from the original ZIP, without extracting it."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ZIP = HERE.parent / "RP-1043" / "ASHRAE RP-1043.zip"
PROTOCOL = HERE / "protocol.json"
FAMILIES = ("fwc", "fwe", "rl", "ro", "cf", "nc")
EXCLUSION = {
    "normal dpv": "Uncorrected condenser flow",
    "normal b": "Reversed operating sequence",
    "normal cf3": "Reduced flow during a nominal test",
    "defective pilot valve": "Separate pilot-valve condition and uncorrected flow",
    "fwe20fwc20": "Two concurrent faults",
    "nc5": "Some target operating conditions were not reached",
    "modified nc": "Modified operating conditions",
    "fwc20 alt": "Some target operating conditions were not reached",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def condition(run):
    if run.startswith("normal"):
        return "normal", 0
    match = re.fullmatch(r"(fwc|fwe|cf|rl|ro|nc)([0-9]+)", run)
    if not match:
        raise ValueError(f"Unknown fault run {run!r}")
    return match[1], int(match[2])


def exclusion(run):
    if run in EXCLUSION:
        return EXCLUSION[run]
    if run.startswith("near normal"):
        return "Near-normal control with operating deviations"
    if run.startswith("aborted"):
        return "Aborted run"
    if "unsteady" in run:
        return "Unsteady alternate test"
    if run.startswith("eo"):
        return "Excess oil outside the six-family comparison"
    if run.startswith("nc trace"):
        return "Trace nitrogen without fixed comparison level"
    raise ValueError(f"No exclusion reason for {run!r}")


def validate_plan(cfg):
    names = cfg["splits"]
    if set(names) != {"train", "validation", "test", "extra"}:
        raise ValueError("Expected four partitions")
    runs = [name for group in names.values() for name in group]
    if len(runs) != len(set(runs)):
        raise ValueError("Run assigned to more than one group")
    if names["extra"] != ["cf6"]:
        raise ValueError("Reserve cf6 for a separate challenge")
    if set(names["test"]) != {"normal", "normal cf4", "fwc10", "fwe10", "rl10", "ro10", "cf12", "nc1"}:
        raise ValueError("The mild test set changed")
    for part in ("train", "validation", "test"):
        if {condition(n)[0] for n in names[part]} != set(FAMILIES) | {"normal"}:
            raise ValueError(f"Missing condition in {part}")
    if cfg["features"] != ["TEI", "TEO", "TCI", "TCO", "PRE", "PRC", "kW", "FWC", "FWE"]:
        raise ValueError("Review input changes for leakage")
    return {n: p for p, group in names.items() for n in group}


def numeric(sheet, fields):
    from workbooks import xlrd

    header = [str(x).strip() for x in sheet.row_values(0)]
    columns = []
    for field in fields:
        if header.count(field) != 1:
            raise ValueError(f"{field!r} is missing or duplicated on {sheet.name}")
        j = header.index(field)
        cols = zip(sheet.col_values(j, 1), sheet.col_types(j, 1))
        columns.append([v if t == xlrd.XL_CELL_NUMBER else np.nan for v, t in cols])
    return np.asarray(columns, dtype=np.float64).T


def window_index(t, valid, cfg):
    """Keep source order. Reset after each bad row or time break, even between windows."""
    dt = np.diff(t)
    linked = valid[:-1] & valid[1:] & (dt >= cfg["min_dt"]) & (dt <= cfg["max_dt"])
    boundaries = np.r_[0, 1 + np.flatnonzero(~linked), len(t)]
    length = cfg["steps"]
    if length < 2:
        raise ValueError("Windows need at least two samples")
    starts, segments = [], []
    for seg, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        idx = range(int(a), int(b) - length + 1, length)
        starts.extend(idx)
        segments.extend([seg] * len(idx))
    ix = np.asarray(starts, dtype=np.int32)[:, None] + np.arange(length, dtype=np.int32)
    return ix, np.asarray(segments, dtype=np.int32)


def data_mask(samples, cfg):
    power = samples[:, 2 + cfg["features"].index("kW")]
    on = samples[:, 1] == cfg["status"]
    finite = np.isfinite(samples).all(axis=1)
    lo, hi = cfg["power_kw"]
    return on & finite & (power >= lo) & (power <= hi)


def steady_check(steady, windows):
    """Quality check only. Summary rows have no raw timestamps or model role."""
    points = steady[:, 2:6]
    if (steady.shape[0] != 27 or not np.array_equal(steady[:, 0], np.arange(1, 28))
            or not np.isfinite(steady).all()):
        raise ValueError("Incomplete steady-state summary")
    # For each four-temperature reference, find the closest same-run window mean.
    means = windows[:, :, :4].mean(axis=1)
    distances = np.sqrt(((points[:, None] - means[None, :]) ** 2).mean(axis=2)).min(axis=1)
    return {
        "reference_rows": len(steady),
        "reference_status_20": int((steady[:, 1] == 20).sum()),
        "nearest_temperature_rmse_F_median": float(np.median(distances)),
        "nearest_temperature_rmse_F_max": float(distances.max()),
    }


def process(book, run, cfg):
    fields = ["Unit Status", *cfg["features"]]
    series = numeric(book.sheet_by_name("Complete Data Set"), ["Time", *fields])
    steady = numeric(book.sheet_by_name("Steady States"), ["Test", *fields])
    t, status, sensor = series[:, 0], series[:, 1], series[:, 2:]
    dt = np.diff(t)
    valid = data_mask(series, cfg)
    ix, segment = window_index(t, valid, cfg)
    if not len(ix) or not valid[ix].all() or (np.diff(ix.ravel()) <= 0).any():
        raise ValueError(f"No usable data or invalid window boundaries in {run}")
    windows = sensor[ix]
    family, level = condition(run)
    n = len(ix)
    pack = {
        "x": windows.astype("<f4"),
        "y": np.full(n, int(family != "normal"), dtype=np.int8),
        "run": np.full(n, run, dtype="U32"),
        "family": np.full(n, family, dtype="U8"),
        "level_code": np.full(n, level, dtype=np.int16),
        "segment": segment, "row": ix[:, 0] + 2, "time_s": t[ix],
    }
    on = status == cfg["status"]
    kw = sensor[:, cfg["features"].index("kW")]
    info = {
        "family": family, "level_code": level, "rows": len(t),
        "active_rows": int(on.sum()), "eligible": int(valid.sum()), "windows": n,
        "unused_tail_rows": int(valid.sum() - n * cfg["steps"]),
        "duplicate_steps": int((dt == 0).sum()), "backward_steps": int((dt < 0).sum()),
        "intervals_under_5s": int((dt < cfg["min_dt"]).sum()),
        "gaps_over_15s": int((dt > cfg["max_dt"]).sum()), "max_step_s": float(dt.max()),
        "typical_step_s": float(np.median(dt)), "nonfinite_rows": int((~np.isfinite(series).all(axis=1)).sum()),
        "power_below_limit": int((on & (kw < cfg["power_kw"][0])).sum()),
        "power_above_limit": int((on & (kw > cfg["power_kw"][1])).sum()),
        "rejected_power_excel_rows": (np.flatnonzero(on & ~valid) + 2).tolist(),
        "old_pump": run in ("fwc30", "fwc40"),
        "sensor_sha256": digest(sensor.astype("<f8").tobytes()),
        **steady_check(steady, windows),
    }
    return pack, info


def read_log(z):
    from workbooks import xlrd

    doc = xlrd.open_workbook(file_contents=z.read("Chiller Data/read me first.xls"), on_demand=True)
    try:
        sheet = doc.sheet_by_name("Sheet1")
        return {str(sheet.cell_value(i, 0)).strip(): {
            "log_row": i + 1, "date": xlrd.xldate_as_datetime(sheet.cell_value(i, 1), doc.datemode).date().isoformat()
        } for i in range(1, sheet.nrows) if sheet.cell_type(i, 1) in (xlrd.XL_CELL_DATE, xlrd.XL_CELL_NUMBER)}
    finally:
        doc.release_resources()


def prepare(archive, out):
    from workbooks import xlrd

    cfg = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    groups = validate_plan(cfg)
    if out.exists():
        raise FileExistsError(f"Use a fresh output directory. Already present: {out}")
    if digest(archive.read_bytes()) != cfg["archive_sha256"]:
        raise ValueError("Source checksum mismatch. Expected Figshare release v1")
    manifest, fingerprints = {}, set()
    packs = {k: [] for k in cfg["splits"]}
    with ZipFile(archive) as z:
        paths = [p for p in z.namelist() if p.lower().endswith(".xls") and Path(p).name != "read me first.xls"]
        files = {Path(p).stem: p for p in paths}
        log = read_log(z)
        if len(paths) != len(files) or len(files) != 59 or len(log) != 59 or not groups.keys() <= files.keys():
            raise ValueError("Unexpected experimental run inventory")
        for run, path in sorted(files.items()):
            short = run.split("--")[0]
            record = {"path": path, **log[short]}
            manifest[run] = record
            if run not in groups:
                record.update(split="excluded", reason=exclusion(run))
                continue
            group = groups[run]
            book = xlrd.open_workbook(file_contents=z.read(path), on_demand=True)
            try:
                pack, info = process(book, run, cfg)
            finally:
                book.release_resources()
            if info["sensor_sha256"] in fingerprints:
                raise ValueError(f"Repeated measurements in {run}")
            fingerprints.add(info["sensor_sha256"])
            record.update(info, split=group)
            packs[group].append(pack)
    if len({r["log_row"] for r in manifest.values()}) != 59:
        raise ValueError("Run log association is ambiguous")
    counts = {}
    for group, parts in packs.items():
        arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        counts[group] = np.bincount(arrays["y"], minlength=2).tolist()
        if counts[group] != cfg["expected"][group]:
            raise ValueError(f"Recheck counts for {group}: {counts[group]}")
        packs[group] = arrays
    total = Counter()
    for run in groups:
        item = manifest[run]
        total.update({k: v for k, v in item.items() if type(v) is int and k not in ("log_row", "level_code")})
    out.mkdir(parents=True, exist_ok=False)
    file_hashes = {}
    for group, arrays in packs.items():
        path = out / (group + ".npz")
        np.savez_compressed(path, **arrays)
        file_hashes[path.name] = digest(path.read_bytes())
    write_json(out / "runs.json", manifest)
    write_json(out / "protocol.json", cfg)
    for name in ("protocol.json", "runs.json"):
        file_hashes[name] = digest((out / name).read_bytes())
    summary = {"protocol": cfg["id"], "archive_sha256": cfg["archive_sha256"],
               "eligible_runs": len(groups), "excluded_runs": len(files) - len(groups),
               "healthy_and_fault_windows": counts, "totals": dict(total),
               "file_hashes": file_hashes, "xlrd": xlrd.__version__, "numpy": np.__version__}
    write_json(out / "audit.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=HERE / "prepared")
    args = parser.parse_args()
    prepare(args.archive, args.out)
