"""Independent physical direction check using NISTIR 7350, Appendix D.

Compare each undercharge test with the no-fault test having the same indoor/outdoor
condition ID. The hypotheses and matching keys are fixed here before computing
outcomes. No RP-1043 inputs, learned parameters or alarm cutoffs enter this check.
"""
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

from workbooks import xlrd


SOURCE = "https://www.nist.gov/system/files/documents/2018/07/12/nistir_7350_data_in_appendix_d.xls"
SHA256 = "52b4853c90a3068fae255351269caf0261058f9d6a2b2186921031a23efa80a7"
SIZE = 178688
REPORT = Path(__file__).resolve().parents[1] / "reports" / "nist_results.json"
CONDITIONS = (4, 5, 8, 9)
LEVELS = (10, 20, 30)
INDICATORS = ("subcooling_f", "subcooling_minus_superheat_f")
LABELS = {
    0: "Indoor/outdoor condition #",
    1: "Fault level (%)",
    4: "Indoor Dry-Bulb Temperature (°F):",
    5: "Indoor Dew-Point Temperature (°F):",
    6: "Outdoor Dry-Bulb Temperature (°F):",
    32: "(EVAPORATOR)",
    38: "Exit Superheat (°F):",
    41: "(CONDENSER)",
    47: "Exit Subcooling (°F):",
}


def fetch():
    request = Request(SOURCE, headers={"User-Agent": "Mozilla/5.0 (NISTIR 7350 research replay)"})
    with urlopen(request, timeout=35) as response:
        data = response.read(SIZE + 1)
    if len(data) != SIZE or sha256(data).hexdigest() != SHA256:
        raise ValueError("Appendix D workbook differs from the identified NIST release")
    return data


def read_sheet(sheet, expected):
    """The source has one test per column and a separate design table to the right."""
    for row, label in LABELS.items():
        if sheet.cell_value(row, 0) != label:
            raise ValueError(f"Unexpected label or unit at {sheet.name}!A{row + 1}")
    records = {}
    for col in range(1, sheet.ncols):
        if sheet.cell_value(0, col) == "":
            continue

        def number(row):
            cell = sheet.cell(row, col)
            if cell.ctype != xlrd.XL_CELL_NUMBER or not Decimal(str(cell.value)).is_finite():
                raise ValueError(f"Invalid numeric entry at {sheet.name}, row {row + 1}, column {col + 1}")
            return Decimal(str(cell.value))

        cid, level = number(0), number(1)
        key = int(cid), int(level)
        if key != (cid, level) or key in records or key not in expected:
            raise ValueError(f"Unexpected or repeated {sheet.name} key {cid}, {level}")
        sc, sh = number(47), number(38)
        records[key] = dict(
            source_column=f"{sheet.name}!{xlrd.colname(col)}",
            indoor_dry_bulb_f=float(number(4)),
            indoor_dew_point_f=float(number(5)),
            outdoor_dry_bulb_f=float(number(6)),
            subcooling_f=float(sc), superheat_f=float(sh),
            subcooling_minus_superheat_f=float(sc - sh),
        )
    if set(records) != expected:
        raise ValueError(f"Incomplete {sheet.name} condition and severity grid")
    return records


def summarize(pairs):
    results = {}
    for field in INDICATORS:
        shifts = [p["change_f"][field] for p in pairs]
        results[field] = dict(
            pairs=len(shifts),
            lower=sum(v < 0 for v in shifts),
            tied=sum(v == 0 for v in shifts),
            higher=sum(v > 0 for v in shifts),
            median_change_f=float(median(Decimal(str(x)) for x in shifts)),
        )
    return results


def evaluate(data):
    book = xlrd.open_workbook(file_contents=data, on_demand=True)
    try:
        healthy = read_sheet(book.sheet_by_name("NF"), set(product(range(2, 18), [0])))
        faults = read_sheet(book.sheet_by_name("UC"), set(product(CONDITIONS, LEVELS)))
    finally:
        book.release_resources()
    pairs = []
    for level, cid in product(LEVELS, CONDITIONS):
        nf, uc = healthy[cid, 0], faults[cid, level]
        changes = {k: float(Decimal(str(uc[k])) - Decimal(str(nf[k]))) for k in INDICATORS}
        pairs.append(dict(condition=cid, undercharge_pct=level, healthy=nf, undercharge=uc, change_f=changes))
    return {
        "source": {
            "report": "Kim, Payne, Domanski and Hermes (2006), NISTIR 7350, Appendix D",
            "doi": "https://doi.org/10.6028/NIST.IR.7350",
            "workbook": SOURCE,
            "sha256": SHA256,
            "bytes": SIZE,
            "equipment": "One residential R410A split heat pump with a thermostatic expansion valve, cooling mode",
            "sheets": {"NF": "No fault", "UC": "Refrigerant undercharge"},
            "source_labels_by_excel_row": {str(i + 1): v for i, v in LABELS.items()},
        },
        "protocol": {
            "comparison": "UC minus NF at the same nominal indoor/outdoor condition ID. Negative means lower.",
            "expected": {k: "lower" for k in INDICATORS},
            "condition_ids": list(CONDITIONS),
            "undercharge_pct": list(LEVELS),
            "units": "Degrees Fahrenheit. Superheat, subcooling and changes are temperature differences.",
            "tie": "Exact zero using decimal arithmetic on the reported values. No fitted thresholds.",
        },
        "scope": (
            "Independent check of physical indicator directions on a different heat pump. "
            "The 23-channel chiller detector was not applied. No leak onset, recall or false alarm rate "
            "can be inferred from this check. The four healthy references recur across severities. "
            "The samples are condition summaries from one unit, not independent installations."
        ),
        "by_undercharge_pct": {str(k): summarize([p for p in pairs if p["undercharge_pct"] == k]) for k in LEVELS},
        "all_pairs": summarize(pairs),
        "pairs": pairs,
    }


def main():
    report = evaluate(fetch())
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if REPORT.is_file():
        if json.loads(REPORT.read_bytes()) != report:
            raise ValueError("The existing NIST report differs. Preserving both the inputs and saved report.")
    else:
        with REPORT.open("x", encoding="utf-8") as output:
            output.write(content)
    print(json.dumps(report["by_undercharge_pct"], indent=2))


if __name__ == "__main__":
    main()
