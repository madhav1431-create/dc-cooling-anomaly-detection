"""Supplementary check of outlet-temperature changes on a different water-cooled chiller.

Run with python -B -m alarms.ibal from the project root. Input files stay in memory.
The measurements are not labelled as either normal operation or equipment faults.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, pstdev
from urllib.request import Request, urlopen


REPORT = Path(__file__).resolve().parents[1] / "reports" / "ibal_results.json"
SOURCE = ("https://www.nist.gov/el/beed/intelligent-buildings-agents-project/data/"
          "sample-experimental-thermal-storage-data")
BASE = "https://www.nist.gov/system/files/documents/2017/11/09/"
FILES = {
    "scaleddata.csv": (12025914, "13907372096e8a5d494465ee879f1980c3442edb23cea81b83b29630588477ad"),
    "metadata.csv": (28091, "9c4b0e42921b551207afc2538c520901ca1897f32d26288956717f1e84d5012d"),
}
FIELDS = {
    "ch2_e_out_rtd": ("F", "Evaporator outlet glycol temperature, used for the change tag"),
    "ch2_on": ("V", "Binary enable command, used together with electrical power"),
    "ch2_power": ("W", "Chiller electrical input, used to exclude standby"),
    "ch2_c_out_rtd": ("F", "Condenser outlet water temperature, unused"),
    "ch2_f_c": ("gpm", "Condenser flow, unused"),
    "ch2_f_e": ("gpm", "Evaporator flow, unused"),
}
COUNT = 24
LIMIT_F = 0.8
MIN_POWER_W = 1000


def download(name):
    size, expected = FILES[name]
    request = Request(BASE + name, headers={"User-Agent": "Mozilla/5.0 (NIST IBAL data replay)"})
    with urlopen(request, timeout=100) as handle:
        raw = handle.read(size + 1)
    if len(raw) != size or sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected NIST input " + name)
    return csv.DictReader(StringIO(raw.decode("utf-8-sig")))


def read_days():
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows, metadata = pool.map(download, FILES)
    units = {r["measurement_id"]: r["unit_scaled"] for r in metadata}
    for field, (unit, _) in FIELDS.items():
        if units.get(field) != unit or rows.fieldnames.count(field) != 1:
            raise ValueError("Unexpected column or scale " + field)
    if len(rows.fieldnames) != 204 or rows.fieldnames[:2] != ["date", "time"]:
        raise ValueError("NIST source schema changed")
    days = {}
    previous = None
    for r in rows:
        t = datetime.strptime(r["date"].strip() + " " + r["time"].strip(), "%m/%d/%Y %H:%M:%S.%f")
        if previous is not None and t <= previous:
            raise ValueError("Source clocks are not in order")
        previous = t
        fields = [float(r[key]) for key in ("ch2_on", "ch2_power", "ch2_e_out_rtd")]
        if fields[0] not in (0, 1) or not all(map(isfinite, fields)):
            raise ValueError("Invalid status or missing NIST observation")
        days.setdefault(t.date().isoformat(), []).append((t, *fields))
    if {k: len(v) for k, v in days.items()} != {"2017-10-20": 3121, "2017-10-25": 3543}:
        raise ValueError("Unexpected NIST experiment dates or sizes")
    return days


def summarize(rows):
    """Start windows at the first powered sample and reset at each gap or stopped sample."""
    result = dict(observations=len(rows), off=0, standby=0, running=0, starts=0, gaps=0,
                  windows=0, first_windows=0, first_tagged=0, within_only=0, between_only=0,
                  both=0, tagged=0, later_tagged=0, later_windows=0, unused_tail_samples=0)
    last, previous_mean = None, None
    buf = []
    for t, enabled, power, outlet in rows:
        gap = last is not None and (t-last).total_seconds() != 10
        if gap:
            result["gaps"] += 1
        if gap or not enabled or power < MIN_POWER_W:
            result["unused_tail_samples"] += len(buf)
            last, previous_mean = None, None
            buf = []
        if not enabled:
            result["off"] += 1
            continue
        if power < MIN_POWER_W:
            result["standby"] += 1
            continue
        if last is None:
            result["starts"] += 1
        result["running"] += 1
        last = t
        buf.append(outlet)
        if len(buf) < COUNT:
            continue
        current = fmean(buf)
        within = pstdev(buf) > LIMIT_F
        between = previous_mean is not None and abs(current-previous_mean) > LIMIT_F
        tag = within or between
        result["windows"] += 1
        result["first_windows" if previous_mean is None else "later_windows"] += 1
        result["first_tagged" if previous_mean is None else "later_tagged"] += int(tag)
        if tag:
            result["tagged"] += 1
            category = "both" if within and between else ("within_only" if within else "between_only")
            result[category] += 1
        previous_mean, buf = current, []
    result["unused_tail_samples"] += len(buf)
    if (result["windows"]*COUNT + result["unused_tail_samples"] != result["running"]
            or result["off"] + result["standby"] + result["running"] != len(rows)
            or result["first_tagged"] + result["later_tagged"] != result["tagged"]):
        raise ValueError("Counts do not reconcile")
    return result


def evaluate():
    days = read_days()
    by_day = {day: summarize(rows) for day, rows in days.items()}
    totals = {k: sum(row[k] for row in by_day.values()) for k in next(iter(by_day.values()))}
    off = [p for records in days.values() for _, on, p, _ in records if not on]
    running = [p for records in days.values() for _, on, p, _ in records if on and p >= MIN_POWER_W]
    return {
        "source": SOURCE,
        "files": {name: dict(url=BASE + name, bytes=size, sha256=sha) for name, (size, sha) in FILES.items()},
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "equipment": "NIST IBAL water-cooled Chiller 2, 36 kW cooling, R-410A scroll, 30% propylene glycol",
        "experiment": "Ice storage charging over two days with an intervening shutdown",
        "columns": {k: dict(unit=u, use=note) for k, (u, note) in FIELDS.items()},
        "protocol": {
            "clock": "date and time columns in recorded order. Every 10 s. Reset on date change or gap.",
            "eligibility": "ch2_on == 1 and ch2_power >= 1000 W. Reset on all other samples.",
            "observed_maximum_disabled_W": max(off), "observed_minimum_running_W": min(running),
            "windows": "24 nonoverlapping eligible readings per window. A partial tail is discarded.",
            "tag": "Outlet temperature population SD > 0.8 F OR absolute change in consecutive window means > 0.8 F.",
            "starts": "First complete window after each start uses SD alone. First windows are included in total.",
        },
        "by_day": by_day, "total": totals,
        "limits": [
            "A change tag measures temperature movement. It is not a fault prediction.",
            "The tests have no confirmed healthy or undercharge labels. No false alarm or detection rate is estimated.",
            "Required refrigerant-side inputs are missing. No RP-1043 model was run or calibrated on these data.",
            "Two operating days of one ice storage experiment do not provide independent fault replications.",
        ],
    }


def main():
    result = evaluate()
    if REPORT.exists():
        if result != json.loads(REPORT.read_bytes()):
            raise ValueError("Existing NIST report differs")
        print("NIST results verified")
    else:
        with REPORT.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
    print(result["by_day"])
    print(result["total"])


if __name__ == "__main__":
    main()
