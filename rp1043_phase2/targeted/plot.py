"""Regenerate the RP-1043 paired benchmark figure from the saved reports."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def main():
    first = json.loads((EXPERIMENTS / "rp1043-targeted-v3/comparison.json").read_bytes())
    final = json.loads((EXPERIMENTS / "rp1043-charge-followup/results.json").read_bytes())
    old = first["v2"]
    fig = plt.figure(figsize=(11, 6.45), facecolor="white")
    ink, muted, light, teal, gold = "#132E42", "#455F73", "#DDE5EB", "#006D66", "#A04917"
    def text(x, y, s, n=11, c=ink, bold=False, ha="left"):
        fig.text(x, y, s, fontsize=n, color=c, weight="bold" if bold else "normal",
                 ha=ha, va="center", fontfamily="DejaVu Sans")
    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure, color=color, lw=0))
    text(.048, .936, "RP-1043    /    CHILLER FAULT DETECTION", 10, teal, True)
    text(.048, .86, "Most of the gain came from condenser fouling", 21, ink, True)
    text(.048, .795, "Share of four-minute windows flagged during each lab run. Higher is better for these three faults.", 11, muted)
    left, width = .328, .42
    for x, c, name in [(.05, "#8096A9", "Previous model"), (.226, teal, "Follow-up")]:
        rect(x, .715, .014, .018, c)
        text(x+.021, .724, name, 10, muted)
    text(.94, .724, "Windows flagged", 10, muted, True, "right")
    for label, sub, part, fault, y in [
        ("Low refrigerant charge", "10% reduction", "test", "rl", .624),
        ("Condenser fouling", "12% blockage", "test", "cf", .468),
        ("Milder fouling", "6% blockage  ·  extra run", "extra", "cf", .312),
    ]:
        text(.05, y+.013, label, 12, ink, True)
        text(.05, y-.025, sub, 10, muted)
        for trial, dy, color in [(old, .024, "#8096A9"), (final, -.024, teal)]:
            v = trial[part]["by_fault"][fault]
            rect(left, y+dy-.0125, width, .025, "#EEF2F5")
            rect(left, y+dy-.0125, width*v["recall"], .025, color)
            text(.835, y+dy, f'{v["recall"]:.1%}', 11, teal if trial is final else muted, True, "right")
            text(.94, y+dy, f'{v["flagged"]} / {v["windows"]}', 10, ink, False, "right")
    rect(.05, .217, .89, .002, light)
    text(.05, .17, "Healthy windows flagged", 11, gold, True)
    text(.33, .17, f'Main test   {old["test"]["fp"]} → {final["test"]["fp"]} of 423', 11, ink)
    text(.58, .17, f'Reversed schedule   {old["stress"]["fp"]} → {final["stress"]["fp"]} of 213', 11, ink)
    text(.05, .098, "Each fault row represents one previously studied run. Nearby windows are related.", 10, muted)
    text(.05, .059, "The alarm signals a possible fault. These rates measure coverage, not diagnosis or warning time.", 10, muted)
    fig.savefig(ROOT / "reports/targeted.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
