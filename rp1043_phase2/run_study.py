"""Train the prespecified configurations, then score the same frozen models on both holdouts."""
import argparse
from argparse import Namespace
import json
import os
from pathlib import Path
import shutil
import time

# Run serially and limit CPU use on the laptop. Set before importing the numerical libraries.
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from dataset import CFG, DATA, HERE, load_split, transform
from experiment import fit_one, preview, record_scores
from models import anomaly_scores
from prepare import digest, write_json

ROOT = HERE / "experiments" / CFG["id"]
GRID = [(name, sensors, omit)
        for omit in (False, True) for sensors in ("core", "flows")
        for name in (("rf", "lstm") if omit else ("rf", "iforest", "lstm_ae", "lstm"))]


def folder(job, purpose):
    name, sensors, omit = job
    pump = "omit_old_pump" if omit else "all_pumps"
    return ROOT / f"{name}_{sensors}_{pump}_42_{purpose}"


def read_completed(path):
    result = json.loads((path / "complete.json").read_bytes())
    for name, fingerprint in result["outputs"].items():
        if digest((path / name).read_bytes()) != fingerprint:
            raise ValueError(f"Changed experiment file {path / name}")
    settings = json.loads((path / "settings.json").read_bytes())
    if settings["data_audit_sha256"] != digest((DATA / "audit.json").read_bytes()):
        raise ValueError("Prepared data changed")
    for name, fingerprint in settings["code_sha256"].items():
        if digest((HERE / name).read_bytes()) != fingerprint:
            raise ValueError(f"Code changed since the experiment started: {name}")
    return settings


def develop():
    for i, job in enumerate(GRID, 1):
        name, sensors, omit = job
        out = folder(job, "development")
        if out.exists():
            read_completed(out)
            continue
        print(f"FIT {i}/{len(GRID)} {out.name}", flush=True)
        if name.startswith("lstm"):
            from tensorflow import keras
            keras.backend.clear_session()
        args = Namespace(model=name, sensors=sensors, omit_old_pump=omit,
                         seed=42, score_holdout=False)
        start = time.monotonic()
        fit_one(args, preview(*job))
        info = read_completed(out)
        print(f"FIT OK {out.name} {time.monotonic()-start:.1f}s, cutoff {info['threshold']:.8g}", flush=True)


def reload_detector(name, path):
    if name.startswith("lstm"):
        from tensorflow import keras, config
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        config.experimental.enable_op_determinism()
        return keras.models.load_model(path, compile=False, safe_mode=True)
    import joblib
    return joblib.load(path)


def evaluate():
    # All runs and thresholds must already exist before any final scoring.
    for job in GRID:
        meta = read_completed(folder(job, "development"))
        if (meta["detector"] != job[0] or meta["omit_old_pump"] != job[2]
                or meta["seed"] != 42 or meta["purpose"] != "development"):
            raise ValueError("Mismatched frozen configuration")
    for i, job in enumerate(GRID, 1):
        name, sensors, omit = job
        dev, out = folder(job, "development"), folder(job, "final")
        if out.exists():
            read_completed(out)
            continue
        print(f"TEST {i}/{len(GRID)} {out.name}", flush=True)
        info = read_completed(dev)
        file = "detector.keras" if name.startswith("lstm") else "detector.joblib"
        if digest((dev / file).read_bytes()) != info["model_sha256"]:
            raise ValueError("Wrong model file")
        model = reload_detector(name, dev / file)
        expected, _, _, _, v, validation = preview(*job)
        if any(info[k] != value for k, value in expected.items()):
            raise ValueError("Training or validation inputs changed")
        pred = anomaly_scores(name, model, v)
        with np.load(dev / "validation_scores.npz", allow_pickle=False) as original:
            np.testing.assert_allclose(pred, original["score"], rtol=1e-6, atol=1e-8)
            np.testing.assert_array_equal(pred > info["threshold"], original["alarm"])
            error = float(np.max(np.abs(pred - original["score"])))
        out.mkdir(parents=True, exist_ok=False)
        for filename in (file, "validation_scores.npz", "validation_metrics.json"):
            shutil.copyfile(dev / filename, out / filename)
        info.update(purpose="final", frozen_from=dev.name, validation_max_abs_reload_error=error)
        write_json(out / "settings.json", info)
        scale = np.asarray(info["mean"]), np.asarray(info["std"])
        for part in ("test", "extra"):
            d = load_split(part)
            scores = anomaly_scores(name, model, transform(d, scale))
            record_scores(out, part, d, scores, info["threshold"])
        write_json(out / "complete.json", {"outputs": {p.name: digest(p.read_bytes())
                                                      for p in out.iterdir() if p.is_file()}})
        read_completed(out)
        print(f"TEST OK {out.name}, maximum validation difference {error:.4g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("train", "test"))
    args = parser.parse_args()
    (develop if args.stage == "train" else evaluate)()
