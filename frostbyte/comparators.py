"""Historical snapshot comparators trained before the 50-label warning study."""

import argparse
import io
from pathlib import Path

import numpy as np
import pandas as pd

from .inference import COLUMNS, NAMES, checked_bytes, parse, thermal, traverse

MODELS = ("original", "pooled_temp", "pooled", "trees", "tuned", "scratch")
CAPACITIES = ["Cond_Capacity", "Evap_Capacity"]


def load(name):
    if name not in MODELS:
        raise ValueError("Unknown transfer comparator")
    with np.load(io.BytesIO(checked_bytes("transfer.npz")), allow_pickle=False) as f:
        prefix = name + "__"
        return {k[len(prefix) :]: f[k] for k in f.files if k.startswith(prefix)}


def probabilities(x, name, model):
    ei, eo, ci, co, te, tc, ts, td = x[:, :8].T
    e, c = ei - eo, co - ci
    if name == "original":
        z = np.column_stack(
            [
                x[:, :8],
                e,
                c,
                eo - te,
                tc - co,
                ts - te,
                td - tc,
                tc - te,
                e / np.maximum(ei - te, 1.0),
                c / np.maximum(tc - ci, 1.0),
            ]
        )
    else:
        z = np.arcsinh(np.clip((thermal(x[:, :8]) - model["median"]) / model["scale"], -25, 25))
        if "flow" in model:
            if x.shape[1] != 10 or (x[:, 8:] <= 0).any() or (c <= 0.05).any() or (e <= 0.05).any():
                raise ValueError(
                    "Expected positive capacities and temperature changes above 0.05 K"
                )
            rate = x[:, 8:] / np.column_stack((c, e))
            proxy = np.clip((1 - rate / model["flow"] - 0.03) / 0.03, 0, 1)
            z = np.column_stack((z, 3 * proxy))
    if "roots" in model:
        return traverse(z, model)
    for j in range(3):
        z = z @ model[f"w{j}"] + model[f"b{j}"]
        if j < 2:
            z = np.maximum(z, 0)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def score_csv(data, name):
    model = load(name)
    x = parse(data, COLUMNS + CAPACITIES if "flow" in model else COLUMNS)
    p = probabilities(x, name, model)
    score = 1 - p[:, 0]
    warning = score > float(model["cutoff"])
    top = np.array(NAMES)[p.argmax(1)]
    displayed = np.where(warning, np.where(top == "normal", "uncertain", top), "")
    return pd.DataFrame(
        dict(
            csv_row=np.arange(2, len(x) + 2),
            method=name,
            fault_score=score,
            threshold=float(model["cutoff"]),
            warning=warning,
            top_class=top,
            displayed_class=displayed,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=MODELS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open("rb") as src:
        scores = score_csv(src.read(10 * 1024 * 1024 + 1), args.method)
    scores.to_csv(args.output, mode="x", index=False)
    print(f"Scored {len(scores)} snapshots.")
