"""Summarize the verified, frozen runs. No fitting, threshold search or score changes."""
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
SOURCE = ROOT / "experiments" / "rp1043-mild-v1"
MODELS = {"lstm": "Supervised LSTM", "lstm_ae": "LSTM autoencoder",
          "rf": "Random Forest", "iforest": "Isolation Forest"}
FAULTS = {"fwc": "Condenser flow", "fwe": "Evaporator flow", "nc": "Non-condensable gas",
          "ro": "Overcharge", "cf": "Fouling", "rl": "Low charge"}


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_bytes())


def row(name, n, omit):
    tag = f"{name}_{'core' if n == 7 else 'flows'}_{'omit_old_pump' if omit else 'all_pumps'}_42_final"
    d = SOURCE / tag
    if not (d / "complete.json").exists():
        raise RuntimeError(f"Missing completed model {tag}")
    settings = read(d, "settings")
    t, v, extra = [read(d, part + "_metrics") for part in ("test", "validation", "extra")]
    with np.load(d / "test_scores.npz", allow_pickle=False) as s:
        auc = float(roc_auc_score(s["y"], s["score"]))
        ap = float(average_precision_score(s["y"], s["score"]))
    if settings["validation_max_abs_reload_error"] != 0 or v["false_alarms"] > 4:
        raise RuntimeError("Review the validation scores")
    t.update(accuracy=(t["tp"] + t["tn"]) / t["windows"], roc_auc=auc, average_precision=ap,
             balanced_accuracy=(t["recall"] + 1 - t["false_positive_rate"]) / 2)
    return {"model": MODELS[name], "id": name, "sensors": n, "omit_old_pump": omit,
            "seed": settings["seed"], "folder": tag, "threshold": settings["threshold"],
            "train_counts": settings["train_counts"], "validation": v, "test": t, "extra": extra}


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def pair(r):
    return f'{r["flagged"]}/{r["windows"]}'


def table(lines, head, rows):
    lines.extend(["", "| " + " | ".join(head) + " |",
                  "|---|" + "---:|" * (len(head)-1)])
    lines.extend("| " + " | ".join(str(x) for x in r) + " |" for r in rows)
    lines.append("")


def main():
    all_rows = [row(m, n, omit) for omit in (False, True) for n in (7, 9)
                for m in MODELS if not omit or m in ("lstm", "rf")]
    main_rows = all_rows[:8]
    by = {(z["id"], z["sensors"], z["omit_old_pump"]): z["test"] for z in all_rows}
    (REPORT / "comparison.json").write_text(
        json.dumps(all_rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    best = max(main_rows, key=lambda z: z["test"]["macro_recall"])
    if (best["id"], best["sensors"]) != ("lstm", 9):
        raise ValueError("Update the interpretation for this new experiment")
    c7, c9 = [by["lstm", n, False] for n in (7, 9)]
    ae7, ae9 = [by["lstm_ae", n, False] for n in (7, 9)]
    diff = lambda a,b: 100 * (a["macro_recall"] - b["macro_recall"])
    lines = [
        "# How well did the four models detect mild chiller faults?",
        "",
        "**RP-1043 • 22 December 2026 • Fixed comparison, seed 42**",
        "",
        f"The **supervised LSTM** led both sensor comparisons. With the seven core sensors its average detection rate across the six fault types was **{pct(c7['macro_recall'])}**. Adding the two water-flow readings raised this to **{pct(c9['macro_recall'])}**, a gain of {diff(c9,c7):.2f} percentage points.",
        "",
        f"With nine sensors the LSTM flagged {c9['tp']:,} of 1,266 fault windows and {c9['fp']} of 423 healthy windows. It missed {c9['fn']} fault windows. Most misses came from low refrigerant charge, condenser fouling and excess charge. It flagged only {pair(c9['by_fault']['rl'])} low-charge windows and {pair(c9['by_fault']['cf'])} fouling windows.",
        "",
        "![Average detection by sensor set and recall for each mild fault](fault_detection.png)",
        "",
        "## Main comparison",
        "",
        "The primary measure gives each fault type equal weight. Overall recall counts all fault windows together. A false alarm means a healthy window was flagged. All eight models saw the same 1,689 test windows from eight held-out experiments.",
    ]
    for n in (7, 9):
        lines.append("### Seven core sensors" if n == 7 else "### Nine sensors including water flow")
        rows = []
        for z in main_rows:
            if z["sensors"] != n:
                continue
            t = z["test"]
            rows.append([z["model"], pct(t["macro_recall"]), pct(t["recall"]), pct(t["precision"]),
                         pct(t["f1"]), f'{t["fp"]}/423', pct(t["false_positive_rate"])])
        table(lines, ["Model", "Mean by fault", "Overall recall", "Precision", "F1", "False alarms", "False alarm rate"], rows)
    lines += [
        f"The supervised LSTM exceeded the healthy-only autoencoder by **{diff(c7,ae7):.2f} percentage points** with seven sensors and **{diff(c9,ae9):.2f} points** with nine. This comparison changes both the learning objective and access to labels.",
        "",
        "The nine-sensor autoencoder caught all 420 reduced-flow windows. It caught just five of the other 846 fault windows. One overall score hides that difference.",
        "",
        "## How many windows each detector caught",
        "",
        "Each cell gives detected windows divided by the number recorded in that fault run. The six columns cover reduced condenser and evaporator water flow, non-condensable gas, refrigerant overcharge, condenser fouling and low refrigerant charge.",
    ]
    table(lines, ["Model · sensors", *FAULTS.values()],
          [[f'{z["model"]} · {z["sensors"]}', *[pair(z["test"]["by_fault"][k]) for k in FAULTS]] for z in main_rows])
    lines += ["## Healthy operation and false alarms", "",
              "Calibration used the fifth-highest score from 422 healthy validation windows. Only scores strictly above the cutoff trigger an alarm. Each configuration flagged four validation windows, within the 1% target. Thresholds use different score scales.",
              "",
              "There were 28.203 hours of observed healthy test coverage. Consecutive alarms count as one burst until an unflagged window, a gap or a new run. Two bursts in this sample do not establish a long-term alarm rate."]
    table(lines, ["Model · sensors", "Cutoff", "Healthy run 1", "Healthy run 2", "Bursts", "Bursts/hour"],
          [[f'{z["model"]} · {z["sensors"]}', f'{z["threshold"]:.7g}', pair(z["test"]["by_run"]["normal"]),
            pair(z["test"]["by_run"]["normal cf4"]), z["test"]["false_alarm_bursts"],
            f'{z["test"]["bursts_per_healthy_hour"]:.3f}'] for z in main_rows])
    lines += ["## Additional test metrics", "",
              "TP and FN count detected and missed fault windows. FP and TN count flagged and correctly cleared healthy windows. ROC AUC and average precision summarize how the scores rank windows across cutoffs. The alarm decisions above use only the frozen validation cutoff."]
    table(lines, ["Model · sensors", "TP", "FN", "FP", "TN", "Accuracy", "Balanced accuracy", "ROC AUC", "Average precision"],
          [[f'{z["model"]} · {z["sensors"]}', *[z["test"][k] for k in ("tp", "fn", "fp", "tn")],
            *[pct(z["test"][k]) for k in ("accuracy", "balanced_accuracy","roc_auc","average_precision")]] for z in main_rows])
    lines += [f"Fault windows make up {1266/1689:.2%} of the test set. A detector that flags everything would reach that same accuracy and trigger on every healthy window. Precision here depends on this unusually high share of fault windows.",
              "", "## Extra fouling challenge", "",
              "The separate 6% fouling run has 208 fault windows and no healthy controls. It contributes only a detection fraction. None of these windows entered the six-fault mean."]
    table(lines, ["Detector", "7 sensors", "9 sensors"],
          [[MODELS[m], *[pair(z["extra"]["by_fault"]["cf"]) for z in main_rows if z["id"] == m]] for m in MODELS])
    lines += ["## Pump sensitivity check", "",
              "We repeated the supervised fits without the old-pump runs fwc40 in training and fwc30 in validation. Test runs stayed fixed. The healthy-only models were already independent of both runs."]
    secondary = []
    for z in all_rows[8:]:
        m, n, t = z["id"], z["sensors"], z["test"]
        base = by[m,n,False]
        secondary.append([f'{z["model"]} · {n}', pct(base["macro_recall"]), pct(t["macro_recall"]),
                          f'{diff(t,base):+.2f}', f'{t["fp"]}/423', pct(t["f1"]), pair(z["extra"]["by_fault"]["cf"])])
    table(lines, ["Model · sensors", "Original mean", "Omitting pump runs", "Change in points", "False alarms", "F1", "Extra fouling"], secondary)
    lines += ["Omitting those runs changes both the pump conditions and the number of examples. The difference cannot be attributed to the pump alone.",
              "", "## Scope and verification", "",
              "- Each test fault comes from one run on a single laboratory chiller. Consecutive windows are correlated. Each label describes the imposed run condition. These results measure detection during a fault and cannot establish early warning or deployment performance.",
              "- The training set contained 1,692 healthy and 2,316 fault windows. The autoencoder and Isolation Forest used healthy windows alone. The supervised LSTM and Random Forest used both classes. All scaling came from healthy training readings.",
              "- All 12 configurations were trained and calibrated before the first holdout score. Reloading the saved models reproduced validation scores exactly. An independent check verified all 36 score files, including source row identity, thresholds and counts.",
              "- The next research priority is to investigate low charge and fouling using training and validation data. Keep this test result as a fixed baseline. Use fresh independent runs to confirm any later improvement.",
              "", "[Research design](../RESEARCH.md) · [Data checks](../DATA_CHECKS.md) · [Complete numerical results](comparison.json) · [Local experiment folders](../experiments/rp1043-mild-v1/)"]
    (REPORT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote comparison.json and RESULTS.md for", len(all_rows), "experiments.")


if __name__ == "__main__":
    main()
