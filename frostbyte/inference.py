"""Score independent steady-state snapshots with a frozen, data-only forest."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import guarded, robust

COLUMNS = ["TEI", "TEO", "TCI", "TCO", "TRE", "TRC", "T_suc", "TR_dis"]
NAMES = ["normal", "fwc", "fwe", "rl", "nc"]
FROZEN = Path(__file__).resolve().parent / "frozen"
HASHES = {
    "transfer.npz": "9f7455c47d846adf5ebe3f6677509128dc1330cf89c1e1ab791859be166833e1",
    "forest.npz": "9723d27d230fddc9377f59d5ce89fdd01ee29bb9fee02f1f8d2d1f40cdd5aeea",
    "settings.json": "968bfe4bcf23284103ed9a13e2157eefe10687f9211531cae9f508b9eea4d8fb",
}


def checked_bytes(name):
    data = (FROZEN / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected model digest for {name}. Restore the frozen release.")
    return data


def load():
    with np.load(io.BytesIO(checked_bytes("forest.npz")), allow_pickle=False) as f:
        forest = dict(f)
    config = json.loads(checked_bytes("settings.json"))
    config["ref"] = [(np.array(c), m, np.array(b)) for c, m, b in config["ref"]]
    config["center"] = np.array(config["center"])
    return forest, config


def thermal(x):
    ei, eo, ci, co, te, tc, ts, td = x.T
    e, c = ei - eo, co - ci
    return np.column_stack(
        (
            e / np.maximum(ei - te, 1),
            c / np.maximum(tc - ci, 1),
            (eo - te) / np.maximum(e, 0.5),
            (tc - co) / np.maximum(c, 0.5),
            ts - te,
            td - tc,
            eo - te,
            tc - co,
            (td - ts) / np.maximum(tc - te, 2),
            c / np.maximum(e, 0.5),
        )
    )


def probabilities(x, forest):
    """Follow all trees for each batch. sklearn compares float32 inputs to float64 splits."""
    guarded.validate(x)
    z = (thermal(x) - forest["median"]) / forest["scale"]
    z = np.arcsinh(np.clip(z, -25, 25)).astype(np.float32)
    return traverse(z, forest)


def traverse(z, forest):
    z = np.asarray(z, dtype=np.float32)
    out = np.empty((len(z), 5))
    for start in range(0, len(z), 512):
        block = z[start : start + 512]
        rows = np.arange(len(block))[:, None]
        node = np.broadcast_to(forest["roots"], (len(block), len(forest["roots"])))
        while True:
            feature = forest["feature"][node]
            active = feature >= 0
            if not active.any():
                break
            left = block[rows, np.maximum(feature, 0)] <= forest["threshold"][node]
            nxt = np.where(left, forest["left"][node], forest["right"][node])
            node = np.where(active, nxt, node)
        out[start : start + len(block)] = forest["proba"][node].mean(axis=1)
    return out


def infer(x):
    x = np.asarray(x, dtype=np.float64)
    forest, config = load()
    return robust.decide(x, probabilities(x, forest), config)


def parse(data: bytes, columns=COLUMNS):
    """Read the named temperature columns only. Reject invalid uploads as a whole."""
    if len(data) > 10 * 1024 * 1024:
        raise ValueError("CSV exceeds 10 MB")
    try:
        rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = [h.strip() for h in next(rows, [])]
        if not all(header.count(k) == 1 for k in columns):
            raise ValueError("Need exactly one column for each of " + ", ".join(columns))
        indices = [header.index(k) for k in columns]
        samples = []
        for i, row in enumerate(rows, 2):
            if i > 25001:
                raise ValueError("CSV exceeds 25,000 snapshots")
            if len(row) != len(header):
                raise ValueError(f"CSV record {i} has the wrong number of fields")
            try:
                samples.append([float(row[j]) for j in indices])
            except ValueError as error:
                raise ValueError(f"Missing or non-numeric temperature in record {i}") from error
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Upload a valid UTF-8 comma-separated file") from error
    x = np.asarray(samples, dtype=np.float64)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite readings")
    guarded.validate(x[:, :8])
    return x


def score_csv(data: bytes):
    import pandas as pd

    x = parse(data)
    forest, config = load()
    _, top, evidence, alarms = robust.decide(x, probabilities(x, forest), config)
    both = evidence["robust"] > config["thresholds"]["robust"]
    reason = np.select(
        [top != 1, both, alarms["robust"]],
        ["unchanged", "both temperature checks", "strong previous warning"],
        default="insufficient confirmation",
    )
    return pd.DataFrame(
        dict(
            csv_row=np.arange(2, len(x) + 2),
            diagnosis=np.array(NAMES)[top],
            guarded=alarms["guarded"],
            sensitive=alarms["sensitive"],
            improved=alarms["robust"],
            reason=reason,
        )
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.input.open("rb") as f:
        scores = score_csv(f.read(10 * 1024 * 1024 + 1))
    scores.to_csv(args.output, mode="x", index=False)
    print(f"Scored {len(scores)} snapshots.")
