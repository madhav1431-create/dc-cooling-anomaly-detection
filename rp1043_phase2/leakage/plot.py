"""Create a compact comparison using saved RP-1043 results only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def main():
    load = lambda path: json.loads(path.read_bytes())
    studies = [load(EXP / "rp1043-leakage" / name / "evaluation/results.json")
               for name in ("detector", "pressure")]
    fixed = [load(EXP / "rp1043-charge-followup/results.json")] + [s["fixed"] for s in studies]
    n = fixed[0]["test"]["by_run"]["rl10"]["windows"]
    healthy = fixed[0]["test"]["healthy_windows"]
    names = ["Previous detector", "Load-based addition", "Pressure-based addition"]
    ink, muted, teal, orange, pale = "#132e42", "#486174", "#006d66", "#a74918", "#eaf0f4"
    fig = plt.figure(figsize=(11.6, 6.6), facecolor="white")
    def text(x, y, value, size=11, color=ink, bold=False, align="left"):
        fig.text(x, y, value, fontsize=size, color=color, weight="bold" if bold else "normal",
                 ha=align, va="center", fontfamily="DejaVu Sans")
    def bar(x, y, length, height, color):
        fig.add_artist(Rectangle((x, y), length, height, transform=fig.transFigure, color=color, lw=0))
    text(.045, .937, "RP-1043    /    10% REFRIGERANT UNDERCHARGE", 10, teal, True)
    text(.045, .866, "Neither addition caught more mild fault windows", 20, ink, True)
    text(.045, .802, "Main test on the same chiller. Every window covers about four minutes.", 11, muted)
    text(.318, .702, "Fault windows detected", 12, teal, True)
    text(.681, .702, "Healthy windows flagged", 12, orange, True)
    text(.318, .658, f"Higher is better   ·   {n} windows", 10, muted)
    text(.681, .658, f"Lower is better   ·   {healthy} windows", 10, muted)
    for i, r in enumerate(fixed):
        y = .575 - i*.095
        text(.045, y, names[i], 11.5, ink, i == 0)
        a, b = r["test"]["by_run"]["rl10"]["flagged"], r["test"]["fp"]
        for x, w, fraction, value, color in [(.318, .193, a / n, a, teal), (.681, .16, b / healthy, b, orange)]:
            bar(x, y-.013, w, .026, pale)
            bar(x, y-.013, w*fraction, .026, color)
            text(x+w+.012, y, f"{value}  ({fraction:.1%})", 10.5, color, True)
    bar(.045, .32, .91, .002, "#d4dfe6")
    text(.045, .262, "What changed with different training and calibration runs?", 12, ink, True)
    first = studies[0]["grouped"]["10"]
    second = studies[1]["grouped"]["10"]
    counts = [v["by_run"]["rl10"]["flagged"] for v in [first["old"], first["new"], second["new"]]]
    text(.045, .205, f"The three models caught {counts[0]}, {counts[1]} and {counts[2]} of {n} windows in the same order. They flagged {first['old']['fp']}, "
         f"{first['new']['fp']} and {second['new']['fp']} of {first['new']['healthy_windows']} healthy windows.", 10.5, muted)
    text(.045, .128, "Both checks held the single mild run out of fitting. Reusing that run limits what we can conclude on another chiller.", 10, muted)
    text(.045, .081, "Each alarm indicates unusual operation. The experiment log supplies the fault label.", 10, muted)
    fig.savefig(ROOT / "reports/leakage.png", dpi=135, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
