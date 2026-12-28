"""Preview a comparison, or explicitly opt in to fitting one detector."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from dataset import CFG, DATA, HERE, HEALTHY_ONLY, INPUTS, development, load_split, scaling, transform
from evaluation import cutoff, summarize
from models import DETECTORS, anomaly_scores, build_detector, features_for
from prepare import digest, write_json

EPOCHS = 20
BATCH = 64


def preview(name, sensors, drop_pump=False):
    train, validation = development(name, drop_pump)
    scale = scaling(train, sensors)
    x = transform(train, scale)
    v = transform(validation, scale)
    info = {
        "protocol": CFG["id"], "detector": name, "sensors": CFG["features"][:x.shape[2]],
        "omit_old_pump": drop_pump, "healthy_only": name in HEALTHY_ONLY,
        "train_runs": sorted(set(train["run"].tolist())),
        "validation_runs": sorted(set(validation["run"].tolist())),
        "train_shape": list(features_for(name, x).shape),
        "train_counts": np.bincount(train["y"], minlength=2).tolist(),
        "validation_counts": np.bincount(validation["y"], minlength=2).tolist(),
        "calibration_windows": int((validation["y"] == 0).sum()),
        "mean": scale[0].tolist(), "std": scale[1].tolist(),
    }
    return info, scale, x, train["y"], v, validation


def record_scores(out, part, d, scores, threshold):
    report = summarize(d, scores, threshold, CFG["nominal_seconds"])
    meta = {k: d[k] for k in ("run", "row", "segment", "family", "level_code", "y")}
    np.savez_compressed(out / (part + "_scores.npz"), **meta, score=scores,
                        alarm=scores > threshold, start_s=d["time_s"][:, 0],
                        end_s=d["time_s"][:, -1])
    write_json(out / (part + "_metrics.json"), report)
    return report


def fit_one(args, bundle):
    """Fit with fixed settings. No validation or holdout feedback during fitting."""
    info, scale, x, y, v, validation = bundle
    name = args.model
    variant = "omit_old_pump" if args.omit_old_pump else "all_pumps"
    purpose = "final" if args.score_holdout else "development"
    out = HERE / "experiments" / CFG["id"] / f"{name}_{args.sensors}_{variant}_{args.seed}_{purpose}"
    if out.exists():
        raise FileExistsError(f"An experiment already exists at {out}")
    model = build_detector(name, x.shape[2], seed=args.seed)
    inputs = features_for(name, x)
    out.mkdir(parents=True, exist_ok=False)
    packages = ["numpy", "xlrd"]
    if name in ("lstm", "lstm_ae"):
        from tensorflow import config
        config.experimental.enable_op_determinism()
        target = inputs if name == "lstm_ae" else y[:, None].astype(np.float32)
        history = model.fit(inputs, target, epochs=EPOCHS, batch_size=BATCH, shuffle=True, verbose=2)
        info.update(epochs=EPOCHS, batch_size=BATCH, loss=history.history["loss"])
        path = out / "detector.keras"
        model.save(path)
        packages += ["tensorflow", "keras"]
    else:
        import joblib
        if name == "rf":
            model.fit(inputs, y)
        else:
            model.fit(inputs)
        path = out / "detector.joblib"
        joblib.dump(model, path, compress=3)
        packages += ["scikit-learn", "joblib"]

    scores = anomaly_scores(name, model, v)
    threshold = cutoff(scores[validation["y"] == 0], CFG["calibration_fpr"])
    info.update(seed=args.seed, threshold=threshold, rule="score > threshold",
                calibration_target=CFG["calibration_fpr"], purpose=purpose,
                python=platform.python_version(), packages={p: version(p) for p in packages},
                model_sha256=digest(path.read_bytes()),
                data_audit_sha256=digest((DATA / "audit.json").read_bytes()),
                code_sha256={p.name: digest(p.read_bytes()) for p in sorted(HERE.glob("*.py"))})
    write_json(out / "settings.json", info)
    record_scores(out, "validation", validation, scores, threshold)
    if args.score_holdout:
        for part in ("test", "extra"):
            data = load_split(part)
            s = anomaly_scores(name, model, transform(data, scale))
            record_scores(out, part, data, s, threshold)
    write_json(out / "complete.json", {"outputs": {p.name: digest(p.read_bytes())
                                                  for p in out.iterdir() if p.is_file()}})
    print(f"Saved completed experiment in {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", choices=DETECTORS, default="lstm_ae")
    p.add_argument("--sensors", choices=INPUTS, default="core")
    p.add_argument("--omit-old-pump", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fit", action="store_true", help="Train one model and calibrate on healthy validation")
    p.add_argument("--score-holdout", action="store_true", help="Also score the frozen mild and extra tests")
    args = p.parse_args(argv)
    if args.score_holdout and not args.fit:
        p.error("--score-holdout requires an explicit --fit")
    if not 0 <= args.seed < 2**32:
        p.error("Expected a nonnegative 32-bit seed")
    bundle = preview(args.model, args.sensors, args.omit_old_pump)
    if args.fit:
        fit_one(args, bundle)
    else:
        print(json.dumps({"mode": "preview", **bundle[0]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
