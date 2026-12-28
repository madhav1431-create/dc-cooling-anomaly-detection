"""Recreate the comparison figure and machine-readable summary from the audit."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports"
SOURCE = ROOT / "experiments/rp1043-alarms/rotation/audit.json"
METHODS = {"warning": "Original warnings", "transition_confirmed": "Wait during changes",
           "gap": "Wait after gaps too", "range_confirmed": "Require stronger evidence",
           "majority": "Model vote", "combined": "Vote and wait"}


def main():
    audit = json.loads(SOURCE.read_bytes())
    runs = audit["per_run"]
    rows = {}
    for key in METHODS:
        def combine(parts, predicate, metric="windows"):
            return sum(r[key][metric] for p in parts for name, r in runs[p].items() if predicate(name))
        grouped = [p for p in runs if p.startswith("level_")]
        healthy = lambda n: n.startswith("normal")
        normal = runs["stress"]["normal b"][key]
        test = runs["test"]
        rows[key] = dict(grouped_healthy_flags=combine(grouped, healthy),
                         grouped_healthy_episodes=combine(grouped, healthy, "episodes"),
                         grouped_changing_healthy_flags=audit["healthy"]["grouped"]["changing"][key],
                         grouped_undercharge=combine(grouped, lambda n:n.startswith("rl")),
                         reversed_flags=normal["windows"], reversed_episodes=normal["episodes"],
                         test_healthy_flags=combine(["test"],healthy),
                         test_faults=combine(["test"],lambda n:not healthy(n)),
                         test_undercharge_10=test["rl10"][key]["windows"],
                         test_fouling_12=test["cf12"][key]["windows"],
                         extra_fouling_6=runs["extra"]["cf6"][key]["windows"])
    n = dict(grouped_healthy=2537, grouped_changing_healthy=1054, grouped_undercharge=1049,
             reversed_healthy=213, test_faults=1266, test_healthy=423, test_undercharge_10=211,
             test_fouling_12=209, extra_fouling_6=208)
    out = dict(windows=n, methods=rows, labels=METHODS, healthy_breakdown=audit["healthy"])
    (REPORT / "alarms.json").write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    fig = plt.figure(figsize=(13, 5.8), facecolor="white")
    ink, gray = "#152e40", "#4a6070"
    def text(x, y, label, size, color=ink, **kwargs):
        fig.text(x, y, label, fontsize=size, color=color, va="center", **kwargs)
    text(.032, .925, "Fewer false alarms can mean fewer faults detected", 21, weight="bold")
    text(.033, .851, "RP-1043  /  Each count represents roughly four minutes of chiller operation.", 12, gray)
    panels = [(.269, "Healthy flags", "12 runs  ·  2,537 windows", "grouped_healthy_flags", 270, "#ba582b"),
              (.514, "10% undercharge", "Main test  ·  211 windows", "test_undercharge_10", 85, "#0b7b76"),
              (.759, "12% fouling", "Main test  ·  209 windows", "test_fouling_12", 185, "#0b7b76")]
    for j, (x, title, subtitle, column, limit, color) in enumerate(panels):
        text(x, .735, title, 13.5, weight="bold")
        text(x, .685, subtitle, 10.5, gray)
        ax = fig.add_axes([x,.177,.205,.462])
        ax.set_xlim(0, limit*1.14)
        ax.set_ylim(-.5,5.5)
        ax.axis("off")
        for i, (k, label) in enumerate(METHODS.items()):
            y = 5-i
            if j == 0:
                text(.033,.177+.462*(y+.5)/6,label,11.4, weight="bold" if not i else "normal")
            value = rows[k][column]
            ax.barh(y,limit,height=.39,color="#eaf0f3")
            ax.barh(y,value,height=.39,color=color if i else ink)
            ax.text(value+limit*.027,y,str(value),va="center",color=ink,fontsize=11.5,weight="bold")
        text(x,.133,"Lower is better" if not j else "Higher is better",10.5,color,weight="bold")
    text(.033,.052,"All methods flagged 0 of 423 healthy main-test windows. The left column uses four separate refits on the same chiller.",10.2,gray)
    fig.savefig(REPORT / "alarms.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
