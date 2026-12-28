"""Training-set sensor ranges and coverage. No access to evaluation partitions."""
import json

import numpy as np

from dataset import CFG, load_split, scaling


def profile():
    data = load_split("train")
    names = CFG["features"]
    mu, sd = scaling(data, "flows")
    healthy = data["x"][data["y"] == 0].astype(np.float64)
    stats = {}
    for j, feature in enumerate(names):
        z = healthy[:, :, j]
        stats[feature] = {"mean": float(mu[j]), "std": float(sd[j]),
                          "p05": float(np.quantile(z, 0.05)), "p95": float(np.quantile(z, 0.95))}
    rows = {}
    for run in sorted(set(data["run"])):
        mask = data["run"] == run
        x = data["x"][mask].astype(np.float64)
        means = x.mean(axis=(0, 1))
        rows[str(run)] = {"windows": int(mask.sum()), "mean": dict(zip(names, means.tolist())),
                          "shift_in_healthy_sd": dict(zip(names, ((means - mu) / sd).tolist()))}
    return {"protocol": CFG["id"], "split": "train", "healthy_readings": int(np.prod(healthy.shape[:2])),
            "healthy_summary": stats, "runs": rows}


if __name__ == "__main__":
    print(json.dumps(profile(), indent=2, allow_nan=False))
