"""Read verified partitions and create model inputs without using metadata as predictors."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from prepare import PROTOCOL, condition, digest, validate_plan

HERE = Path(__file__).resolve().parent
DATA = HERE / "prepared"
CFG = json.loads(PROTOCOL.read_text(encoding="utf-8"))
GROUPS = validate_plan(CFG)
INPUTS = {"core": CFG["core_count"], "flows": len(CFG["features"])}
HEALTHY_ONLY = {"iforest", "lstm_ae"}


def checked(data, name, audit):
    raw = (data / name).read_bytes()
    if digest(raw) != audit["file_hashes"][name]:
        raise ValueError(f"File has changed since preparation: {name}")
    return raw


def load_split(split, data=DATA):
    if split not in CFG["splits"]:
        raise ValueError("Unknown partition")
    audit = json.loads((data / "audit.json").read_bytes())
    if (audit["archive_sha256"] != CFG["archive_sha256"] or audit["protocol"] != CFG["id"]
            or json.loads(checked(data, "protocol.json", audit)) != CFG):
        raise ValueError("Prepared data and active protocol disagree")
    manifest = json.loads(checked(data, "runs.json", audit))
    with np.load(BytesIO(checked(data, split + ".npz", audit)), allow_pickle=False) as f:
        d = {name: f[name] for name in f.files}
    n, w = sum(CFG["expected"][split]), CFG["steps"]
    if (d["x"].shape != (n, w, len(CFG["features"])) or d["time_s"].shape != (n, w)
            or any(d[k].shape != (n,) for k in ("row", "run", "family", "level_code", "segment", "y"))
            or not np.isfinite(d["x"]).all() or not np.isfinite(d["time_s"]).all()):
        raise ValueError(f"Invalid arrays for {split}")
    if set(d["run"]) != set(CFG["splits"][split]) or np.bincount(d["y"], minlength=2).tolist() != CFG["expected"][split]:
        raise ValueError(f"Unexpected runs or class counts for {split}")
    steps = np.diff(d["time_s"], axis=1)
    if (steps < CFG["min_dt"]).any() or (steps > CFG["max_dt"]).any():
        raise ValueError("Clock break inside a window")
    for run in CFG["splits"][split]:
        ix = np.flatnonzero(d["run"] == run)
        family, level = condition(run)
        if (manifest[run]["split"] != split or manifest[run]["windows"] != len(ix)
                or not (d["family"][ix] == family).all() or not (d["level_code"][ix] == level).all()
                or not (d["y"][ix] == int(family != "normal")).all()
                or (np.diff(ix) != 1).any() or (np.diff(d["row"][ix]) < w).any()
                or (np.diff(d["segment"][ix]) < 0).any()):
            raise ValueError(f"Run identity, order or labels failed for {run}")
        link = np.diff(d["segment"][ix]) == 0
        gap = d["time_s"][ix[1:], 0] - d["time_s"][ix[:-1], -1]
        if (link & ((np.diff(d["row"][ix]) != w) | (gap < CFG["min_dt"]) | (gap > CFG["max_dt"]))).any():
            raise ValueError(f"Hidden break in {run}")
    return d


def select(d, mask):
    return {k: v[mask] for k, v in d.items()}


def development(detector, omit_old_pump=False, data=DATA):
    """Open only the training and validation partitions."""
    train, val = (load_split(name, data) for name in ("train", "validation"))
    if omit_old_pump:
        train = select(train, train["run"] != "fwc40")
        val = select(val, val["run"] != "fwc30")
    if detector in HEALTHY_ONLY:
        train = select(train, train["y"] == 0)
        val = select(val, val["y"] == 0)
    return train, val


def scaling(train, sensors):
    if not set(train["run"]) <= set(CFG["splits"]["train"]):
        raise ValueError("Scaling is limited to training runs")
    x = train["x"][train["y"] == 0, :, :INPUTS[sensors]].astype(np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Missing healthy training observations")
    mu, sd = x.mean(axis=(0, 1)), x.std(axis=(0, 1))
    if (sd <= 0).any():
        raise ValueError("Constant sensor in healthy training data")
    return mu, sd


def transform(d, scale):
    mu, sd = scale
    return ((d["x"][:, :, :len(mu)] - mu) / sd).astype(np.float32)
