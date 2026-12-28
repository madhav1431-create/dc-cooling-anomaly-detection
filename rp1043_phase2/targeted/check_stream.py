"""Compare window-at-a-time decisions against independently saved batch predictions."""
import numpy as np

from targeted.channels import load
from targeted.charge import DEST
from targeted.detector import Detector


def main():
    model = Detector()
    for part in ("test", "extra", "stress"):
        d = load(part)
        with np.load(DEST / "final" / (part + "_scores.npz"), allow_pickle=False) as stored:
            expected, flags = stored["score"], stored["alarm"]
        for i, (x, t, run, row, seg) in enumerate(zip(*(d[k] for k in ("x", "time_s", "run", "row", "segment")))):
            score, alarm = model.update(x, t, run, row, seg)
            if abs(score - expected[i]) > 1e-11 or alarm != flags[i]:
                raise ValueError(f"{part} window {i} gave {score} instead of {expected[i]}")
        print(f"Streaming replay passed for {len(flags)} {part} windows", flush=True)
    x, t = d["x"][0], d["time_s"][0]
    first = model.update(x, t, "other", 2, 0)
    # Gaps in time or in source rows must not preserve evidence.
    for row, offset, seg in [(26, 500., 0), (74, 740., 0), (98, 980., 1)]:
        if model.update(x, t + offset, "other", row, seg) != first:
            raise ValueError("Expected state reset")
    for bad, times in [(x[:-1], t), (x, t[::-1]), (x * np.nan, t), (np.zeros_like(x), t)]:
        try:
            model.update(bad, times, "other", 122, 1)
        except ValueError:
            if model.previous is not None:
                raise ValueError("Invalid input did not clear the state")
        else:
            raise ValueError("Invalid window was accepted")
    print("Timing, gap, segment, power, shape and missing-data checks passed")


if __name__ == "__main__":
    main()
