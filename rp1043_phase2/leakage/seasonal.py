"""Separate, fixed-method external check on one ORNL residential heat pump.

This evaluates a pressure-conditioned liquid-temperature indicator. Neither the
RP-1043 estimator nor its threshold is applied to this air-source system.
Run with python -B -m leakage.seasonal. A repeat verifies the saved JSON.
"""
from datetime import datetime, timedelta
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "reports" / "seasonal_results.json"
FILES = {
    "Baseline": (66511121, 799972, "60ef58d59e128c2d00db1f8044b11594"),
    "UC10": (66511127, 5597981, "e45ccb7354f9fcf694ee9ff6659f1982"),
}
HEADERS = {"A": "Timestamp", "C": "Outdoor air Temperature (C)",
           "Q": "Liquid line Temperature (C)", "S": "Liquid line Pressure (kPa)",
           "T": "On/Off Status"}
EPOCH = datetime(1899, 12, 30)
PLAN = {
    "source": "https://doi.org/10.6084/m9.figshare.32002461.v2",
    "documentation": "https://doi.org/10.1038/s41597-026-08853-1",
    "equipment": "One ORNL residential 3-ton R-410A air-source heat pump in cooling mode",
    "purpose": "Separate test of a thermal indicator. No RP-1043 weights or predictions are used.",
    "inputs": HEADERS,
    "partition": "First two Baseline calendar dates fit, third calibrates, fourth tests healthy. "
                 "UC10 is a separate test. If a baseline part has no complete windows, also report "
                 "a chronological 50/25/25 elapsed-time split as a fallback.",
    "windows": "Skip the first five valid consecutive one-minute ON samples in each uninterrupted "
               "stretch. Take nonoverlapping four-minute means. Reset at day or partition changes, "
               "off, missing sensors and clock gaps. Retain all complete windows.",
    "fit": "Ridge regression of liquid temperature on fit-standardized liquid pressure and "
           "outdoor temperature, their squares and interaction. Penalty 1, unpenalized intercept.",
    "alarm": "Measured minus expected liquid temperature strictly above calibration order statistic "
             "allowing floor(n / 100) alarms. A high residual suggests reduced subcooling.",
    "overlap": "Include all windows. Also show the subset inside the marginal fit ranges of both inputs.",
    "limitations": [
        "This empirical residual is a proxy for subcooling, not an estimate of charge or leak rate.",
        "One test machine, one 10% reduction experiment and one short baseline. Windows within runs are correlated.",
        "The UC10 trial precedes the baseline. This is a retrospective comparison with no forecast claim.",
        "Weather and operating conditions differ between runs. Marginal range overlap need not imply joint support.",
        "The nominal 1% calibration allowance does not guarantee a 1% false-alarm rate on other days.",
    ],
}


def get_workbook(sheet):
    fid, size, checksum = FILES[sheet]
    error = None
    for base in ("https://ndownloader.figshare.com/files/", "https://api.figshare.com/v2/file/download/"):
        try:
            url = base + str(fid)
            with urlopen(url, timeout=75) as stream:
                raw = stream.read(size + 1)
            if len(raw) != size or md5(raw, usedforsecurity=False).hexdigest() != checksum:
                raise ValueError("Unexpected Figshare file size or checksum")
            return raw, dict(file_id=fid, sheet=sheet, bytes=size, md5=checksum, sha256=sha256(raw).hexdigest())
        except (OSError, ValueError) as exc:
            error = exc
    raise RuntimeError("Could not verify " + sheet) from error


def records(raw, sheet):
    # Read the pinned workbook in memory. No extraction, formula execution or link traversal.
    with ZipFile(BytesIO(raw)) as book:
        if len(book.namelist()) != len(set(book.namelist())) or sum(f.file_size for f in book.infolist()) > 40_000_000:
            raise ValueError("Unexpected workbook structure")
        def xml(name):
            data = book.read(name)
            if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
                raise ValueError("Unsupported XML declaration")
            return ET.fromstring(data)
        desc = xml("xl/workbook.xml")
        if any(p.get("date1904", "0") not in ("0", "false") for p in desc.findall(".//{*}workbookPr")):
            raise ValueError("Unexpected date origin")
        sheets = desc.findall(".//{*}sheet")
        if sheets[0].get("name") != sheet:
            raise ValueError("Unexpected sheet")
        rid = next(v for k, v in sheets[0].attrib.items() if k.endswith("}id"))
        link = next(r for r in xml("xl/_rels/workbook.xml.rels") if r.get("Id") == rid)
        if link.get("Target") not in ("worksheets/sheet1.xml", "/xl/worksheets/sheet1.xml"):
            raise ValueError("Unexpected sheet target")
        strings = ["".join(x.itertext()) for x in xml("xl/sharedStrings.xml")]
        rows = xml("xl/worksheets/sheet1.xml").findall(".//{*}sheetData/{*}row")
        results = []
        for index, row in enumerate(rows):
            values = {}
            for cell in row.findall("{*}c"):
                col = cell.get("r").rstrip("0123456789")
                if col not in HEADERS:
                    continue
                if cell.find("{*}f") is not None:
                    raise ValueError("Unexpected formula")
                val = cell.findtext("{*}v")
                if cell.get("t") == "s":
                    val = strings[int(val)]
                if cell.get("t") == "inlineStr":
                    val = "".join(cell.itertext())
                values[col] = val
            if index == 0:
                if values != HEADERS:
                    raise ValueError("Changed column definition")
                continue
            if not values.get("A"):
                if any(values.values()):
                    raise ValueError("Missing timestamp")
                continue
            serial = float(values["A"]) * 1440
            if abs(round(serial) - serial) > 1 / 60:
                raise ValueError("Timestamp off one-minute grid")
            dt = EPOCH + timedelta(minutes=round(serial))
            if results and dt <= results[-1][0]:
                raise ValueError("Unordered or repeated sample")
            def number(key):
                try:
                    return float(values.get(key))
                except (ValueError, TypeError):
                    return np.nan
            results.append((dt, number("T"), number("S"), number("C"), number("Q")))
        return results


def windows(rows):
    counts = {}
    buf, blocks = [], []
    prev, age = None, 0
    for t, on, pressure, air, liquid in rows:
        day = t.date().isoformat()
        c = counts.setdefault(day, dict(samples=0, on=0, invalid_on=0, warmup=0, windows=0))
        c["samples"] += 1
        c["on"] += int(on == 1)
        valid = bool(np.isfinite([pressure, air, liquid]).all())
        c["invalid_on"] += int(on == 1 and not valid)
        if (prev is None or t.date() != prev.date() or t - prev != timedelta(minutes=1)
                or on != 1 or not valid):
            age, buf = 0, []
        prev = t
        if on != 1 or not valid:
            continue
        age += 1
        if age <= 5:
            c["warmup"] += 1
            continue
        buf.append((pressure, air, liquid))
        if len(buf) == 4:
            blocks.append((t, np.mean(buf, axis=0)))
            c["windows"] += 1
            buf = []
    for c in counts.values():
        c["unused_tail"] = c["on"] - c["invalid_on"] - c["warmup"] - 4 * c["windows"]
        if c["unused_tail"] < 0:
            raise ValueError("Overlapping windows")
    return counts, blocks


def design(z):
    p, t = z.T
    return np.column_stack([np.ones(len(z)), p, t, p*p, p*t, t*t])


def evaluate(groups):
    prepared = {k: windows(rows) for k, rows in groups.items()}
    if any(not blocks for _, blocks in prepared.values()):
        return {"status": "No eligible windows for at least one partition",
                "days": {k: counts for k, (counts, _) in prepared.items()}}
    arrays = {k: np.stack([v for _, v in blocks]) for k, (_, blocks) in prepared.items()}
    x = arrays["fit"][:, :2]
    mean, sd = x.mean(axis=0), x.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("Constant training feature")
    mat = design((x-mean)/sd)
    beta = np.linalg.solve(mat.T @ mat + np.diag([0, 1, 1, 1, 1, 1]), mat.T @ arrays["fit"][:, 2])
    def residuals(a):
        return a[:, 2] - design((a[:, :2]-mean)/sd) @ beta
    cal = residuals(arrays["calibration"])
    threshold = float(sorted(cal, reverse=True)[len(cal)//100])
    if (cal > threshold).sum() > len(cal)//100:
        raise ValueError("Calibration failed")
    lo, hi = x.min(axis=0), x.max(axis=0)
    result = {"status": "complete", "model": {"center": mean.tolist(), "scale": sd.tolist(),
              "weights": beta.tolist(), "threshold_deg_C": threshold,
              "fit_pressure_kPa": [lo[0], hi[0]], "fit_outdoor_deg_C": [lo[1], hi[1]]}}
    for name, a in arrays.items():
        counts, blocks = prepared[name]
        scores = residuals(a)
        flags = scores > threshold
        inside = (a[:, :2] >= lo) & (a[:, :2] <= hi)
        ok = inside.all(axis=1)
        for day, count in counts.items():
            ids = np.asarray([t.date().isoformat() == day for t, _ in blocks])
            count["flagged"] = int(flags[ids].sum())
            count["inside_both_ranges"] = int(ok[ids].sum())
        if sum(c["windows"] for c in counts.values()) != len(a):
            raise ValueError("Window accounting failed")
        result[name] = {
            "start": groups[name][0][0].isoformat(), "end": groups[name][-1][0].isoformat(),
            "samples": len(groups[name]), "windows": len(a), "flagged": int(flags.sum()),
            "flagged_fraction": float(flags.mean()), "median_residual_deg_C": float(np.median(scores)),
            "pressure_range_kPa": [float(a[:, 0].min()), float(a[:, 0].max())],
            "outdoor_range_deg_C": [float(a[:, 1].min()), float(a[:, 1].max())],
            "pressure_in_fit_range": int(inside[:, 0].sum()), "outdoor_in_fit_range": int(inside[:, 1].sum()),
            "inside_both_ranges": int(ok.sum()), "flagged_inside_both": int(flags[ok].sum()),
            "rate_inside_both": float(flags[ok].mean()) if ok.any() else None, "days": counts,
        }
    return result


def run():
    report = {"plan": PLAN, "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "files": {}}
    data = {}
    for name in FILES:
        raw, report["files"][name] = get_workbook(name)
        data[name] = records(raw, name)
    base, uc = data["Baseline"], data["UC10"]
    days = sorted({row[0].date() for row in base})
    if len(days) != 4 or not uc[-1][0] < base[0][0]:
        raise ValueError("Changed dates or overlapping source periods")
    def split(cuts):
        first, last = cuts
        return {"fit": [r for r in base if r[0] < first],
                "calibration": [r for r in base if first <= r[0] < last],
                "healthy_test": [r for r in base if r[0] >= last], "undercharge_10": uc}
    primary = split([datetime.combine(d, datetime.min.time()) for d in days[2:]])
    report["calendar_days"] = evaluate(primary)
    if report["calendar_days"]["status"] != "complete":
        elapsed = base[-1][0] - base[0][0] + timedelta(minutes=1)
        report["fallback_elapsed_time"] = evaluate(split([base[0][0] + f*elapsed for f in (.5, .75)]))
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if OUT.exists():
        if json.loads(OUT.read_bytes()) != json.loads(rendered):
            raise ValueError("Replay differs from original report")
    else:
        with OUT.open("x", encoding="utf-8") as output:
            output.write(rendered)
    for item in ("calendar_days", "fallback_elapsed_time"):
        if item in report:
            print(item, report[item]["status"])
            for name in primary:
                if name in report[item]:
                    print(name, {k: v for k, v in report[item][name].items() if k != "days"})


if __name__ == "__main__":
    run()
