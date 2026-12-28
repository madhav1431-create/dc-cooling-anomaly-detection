"""Static scientific figure for the main runs. Generated only from saved test metrics."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
data = [z for z in json.loads((ROOT / "comparison.json").read_bytes()) if not z["omit_old_pump"]]
ink, soft, teal = "#102E40", "#496273", "#006358"
colors = LinearSegmentedColormap.from_list("capture", ["#EEF4F5", "#C6E7DF", "#7ACAC1", "#238C87", "#005E59"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink})
fig = plt.figure(figsize=(13.6, 8.45), dpi=130, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1360)
ax.set_ylim(845, 0)
ax.axis("off")


def text(x, y, label, size=11, bold=False, c=ink, align="left"):
    ax.text(x, y, label, ha=align, va="center", fontsize=size, linespacing=1.23,
            weight="bold" if bold else "normal", color=c)


text(43, 39, "RP-1043    /    MILD CHILLER FAULTS                                          HELD-OUT TEST    •    1,689 WINDOWS", 10, True, teal)
text(42, 87, "Which faults did each model catch?", 25, True)
text(44, 130, "Each shaded cell shows the share of fault windows detected. The mean gives all six fault types equal weight.", 12, False, soft)
keys = ["fwc", "fwe", "nc", "ro", "cf", "rl"]
headers = ["Condenser\nflow ↓", "Evaporator\nflow ↓", "Gas in\nrefrigerant", "Excess\ncharge", "Condenser\nfouling", "Low\ncharge"]
xs = [330 + i * 126 for i in range(6)]
text(43, 191, "Model", 11, True)
for x, title, key in zip(xs, headers, keys):
    text(x, 182, title, 10.4, True, align="center")
    text(x, 215, f"n = {data[0]['test']['by_fault'][key]['windows']}", 9, c=soft, align="center")
text(1106, 182, "Mean by\nfault", 10.5, True, align="center")
text(1250, 182, "False\nalarms", 10.5, True, align="center")
text(1250, 215, "423 healthy", 9, c=soft, align="center")
for n, top in [(7, 250), (9, 500)]:
    text(44, top, "7 CORE SENSORS" if n == 7 else "9 SENSORS WITH FLOW", 10, True, teal)
    ax.plot([266, 1317], [top, top], lw=0.9, color="#CFDCE0")
    for i, r in enumerate(z for z in data if z["sensors"] == n):
        t, y = r["test"], top + 42 + 51*i
        text(44, y, r["model"], 11.4, i == 0)
        for x, key in zip(xs, keys):
            value = t["by_fault"][key]["recall"]
            ax.add_patch(FancyBboxPatch((x-60.5, y-22.5), 121, 45, boxstyle="round,pad=0,rounding_size=4",
                                        lw=0, facecolor=colors(float(value))))
            text(x, y, f"{value:.1%}", 11.4, value > 0.5, "#FFFFFF" if value > 0.653 else ink, "center")
        text(1106, y, f"{t['macro_recall']:.2%}", 12.2, True, teal if i == 0 else ink, "center")
        text(1250, y, f"{t['fp']}/423", 11.6, False, ink, "center")
ax.plot([44, 1317], [748, 748], lw=0.9, color="#CFDCE0")
text(44, 779, "Each model used the same healthy validation set to set its alarm threshold. Each fault has one test run on one laboratory chiller.", 10.5, c=soft)
text(44, 807, "A window covers roughly four minutes. The separate 6% fouling challenge is excluded from these results.", 10.5, c=soft)
fig.savefig(ROOT / "fault_detection.png", dpi=145)
plt.close(fig)
