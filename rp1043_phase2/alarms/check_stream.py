"""Replay the entire stress set and the beginning of every main test experiment online."""
import numpy as np

from alarms.compare import SAVE, read
from alarms.policy import AlarmDetector
from targeted.channels import load


def main():
    config = read(SAVE / "results.json")
    model = AlarmDetector(config["fixed"]["test"]["healthy_max"])
    for part in ("stress", "test"):
        d = load(part)
        indices = np.arange(len(d["x"])) if part == "stress" else np.concatenate(
            [np.flatnonzero(d["run"] == r)[:12] for r in np.unique(d["run"])])
        with np.load(SAVE / (part+".npz"), allow_pickle=False) as source:
            expected = {k:source[k] for k in source.files}
        for i in indices:
            z = model.update(*[d[k][i] for k in ("x", "time_s", "run", "row", "segment")])
            np.testing.assert_allclose(z.score, expected["score"][i], atol=1e-10, rtol=1e-10)
            for k in z.__dict__:
                if k != "score" and getattr(z, k) != expected[k][i]:
                    raise ValueError(f"Mismatch in {part} at window {i}, field {k}")
        print(part, "online windows verified", len(indices))


if __name__ == "__main__":
    main()
