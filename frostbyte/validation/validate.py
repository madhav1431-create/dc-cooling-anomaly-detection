"""Paired warning comparisons and temperature stress tests. No training or tuning."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
DATA_SHA = "5fff4eec0298f8ea0604434974654f6be77f046b1ea2c20533edca82c6894fdb"
LABELS = ["NORMAL", "CONDENSER_FLOW", "EVAPORATOR_FLOW", "REFRIGERANT_LEAK", "NON_CONDENSABLES"]
METHODS = ("guarded", "robust")
TRIALS = 100
NOISE = (0.01, 0.02, 0.05, 0.10, 0.20)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_public(path):
    sys.path.insert(0, str(HERE.parents[1]))
    from frostbyte.inference import COLUMNS, infer

    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == DATA_SHA, "Expected FrostByte 2019 release"
    )
    rows = table(path)
    x = np.array([[float(r[k]) for k in COLUMNS] for r in rows])
    y = np.array([LABELS.index(r["Label"]) for r in rows])
    level = np.array([int(float(r["SL"])) for r in rows])
    groups = 3 * np.argmin(abs(x[:, 0, None] - [5, 10, 15]), axis=1) + np.argmin(
        abs(x[:, 2, None] - [23, 28, 33]), axis=1
    )
    mask = np.isin(groups, [1, 3, 8])
    return infer, tuple(COLUMNS), x[mask], y[mask], level[mask], RESULTS


def valid_rows(x):
    if x.ndim != 2 or x.shape[1] != 8:
        raise ValueError("Expected eight temperature columns")
    return (
        np.isfinite(x).all(axis=1) & (x[:, 0] > x[:, 1]) & (x[:, 3] > x[:, 2]) & (x[:, 5] > x[:, 4])
    )


def classify(infer, x):
    """Never send incomplete rows for inference. Unknown status is -1."""
    valid = valid_rows(x)
    labels = np.full(len(x), -1, dtype=int)
    alarms = {name: np.full(len(x), -1, dtype=int) for name in METHODS}
    if valid.any():
        _, predicted, _, flags = infer(x[valid])
        labels[valid] = predicted
        for name in METHODS:
            alarms[name][valid] = flags[name]
    return valid, labels, alarms


def check_rejection(infer, columns, x):
    checks = []
    for j, column in enumerate(columns):
        for name, value in (("missing", np.nan), ("infinite", np.inf)):
            batch = x[:2].copy()
            batch[0, j] = value
            checks.append((column, name, batch))
    for first, second in ((0, 1), (2, 3), (4, 5)):
        batch = x[:2].copy()
        batch[0, [first, second]] = batch[0, [second, first]]
        checks.append((columns[first], "reversed direction", batch))
    for column, name, batch in checks:
        valid, labels, alarms = classify(infer, batch)
        require(
            valid.tolist() == [False, True]
            and labels[0] == -1
            and all(v[0] == -1 for v in alarms.values()),
            "Abstention failed",
        )
        try:
            infer(batch)
        except ValueError:
            pass
        else:
            raise ValueError(f"Scorer accepted {name} in {column}")
    return len(checks)


def stress_metrics(y, level, valid, labels, alarms):
    """One row per simulation. All rates are fractions."""
    n = len(y)
    valid, labels, alarms = (a.reshape(-1, n) for a in (valid, labels, alarms))
    warn = alarms == 1
    healthy = y == 0
    fault = ~healthy
    mild = (y == 1) & (level == 1)
    healthy_n = valid[:, healthy].sum(axis=1)
    require((healthy_n > 0).all() and (valid[:, mild].sum(axis=1) > 0).all(), "No valid examples")
    fp = warn[:, healthy].sum(axis=1)
    metrics = {
        "coverage": valid.mean(axis=1),
        "false_alarm": fp / healthy_n,
        "fault_recall": warn[:, fault].mean(axis=1),
        "mild_correct": ((labels[:, mild] == 1) & warn[:, mild]).mean(axis=1),
        "mild_coverage": valid[:, mild].mean(axis=1),
        "mild_valid_correct": ((labels[:, mild] == 1) & warn[:, mild]).sum(axis=1)
        / valid[:, mild].sum(axis=1),
        "below_goal": (100 * fp < healthy_n).astype(float),
    }
    return metrics


def simulate(infer, x, y, level, columns):
    require(
        (len(x), int((y == 0).sum()), int(((y == 1) & (level == 1)).sum())) == (1624, 288, 73),
        "Unexpected main split",
    )
    results = []

    def evaluate(kind, sensor, delta, examples):
        valid, labels, alarms = classify(infer, examples.reshape(-1, 8))
        for name, warn in alarms.items():
            metrics = stress_metrics(y, level, valid, labels, warn)
            rates = metrics["false_alarm"]
            correct = metrics["mild_correct"]
            if kind == "clean":
                expected = (2, 1273, 14) if name == "guarded" else (0, 1280, 21)
                actual = (
                    (warn[y == 0] == 1).sum(),
                    (warn[y != 0] == 1).sum(),
                    ((warn == 1) & (labels == 1) & (y == 1) & (level == 1)).sum(),
                )
                require(actual == expected, "Saved example failed replay " + name)
            results.append(
                dict(
                    scenario=kind,
                    sensor=sensor,
                    level=delta,
                    method=name,
                    trials=len(rates),
                    **{k: v.mean() for k, v in metrics.items()},
                    false_alarm_p95=np.quantile(rates, 0.95),
                    mild_correct_p05=np.quantile(correct, 0.05),
                    mild_correct_p95=np.quantile(correct, 0.95),
                )
            )

    evaluate("clean", "all", 0, x)
    # Common random numbers at all levels and for both methods.
    rng = np.random.default_rng(77311)
    errors = rng.normal(size=(TRIALS, *x.shape))
    for std in NOISE:
        evaluate("gaussian_sd_C", "all", std, x + std * errors)
    for channel, label in enumerate((*columns, "all")):
        for shift in (-0.10, 0.10):
            changed = x.copy()
            changed[:, channel if channel < 8 else slice(None)] += shift
            evaluate("constant_offset_C", label, shift, changed)
    drop = rng.random(size=errors.shape)
    for p in (0.01, 0.05):
        evaluate("cell_dropout", "all", p, np.where(drop < p, np.nan, x))
    return results


def paired(results_dir):
    """Pair identical seeds and orderings. Use training seeds as resampling blocks."""
    keyset = {
        (seed, order, method)
        for seed in range(501, 513)
        for order in range(5)
        for method in METHODS
    }
    pooled = {}
    groups = {}
    for name, target in (("fresh_draws", pooled), ("fresh_conditions", groups)):
        for r in table(results_dir / (name + ".csv")):
            if r["method"] not in METHODS or r["design"] != "primary":
                continue
            key = int(r["seed"]), int(r["order"]), r["method"]
            if target is groups:
                key += (int(r["pair"]),)
            require(key not in target, "Duplicate paired result")
            target[key] = r
    require(
        set(pooled) == keyset and set(groups) == {k + (g,) for k in keyset for g in (1, 3, 8)},
        "Incomplete paired results",
    )
    for key, r in pooled.items():
        for k, group_key in (
            ("fp", "fp"),
            ("healthy", "healthy"),
            ("mild_alerts", "hit"),
            ("mild", "mild"),
        ):
            require(
                int(r[k]) == sum(int(groups[key + (g,)][group_key]) for g in (1, 3, 8)),
                "Inlet-group counts disagree",
            )
    rng = np.random.default_rng(3192)
    take = rng.integers(0, 12, size=(20000, 12))
    output = []
    for name, count, denominator in (
        ("mild_correct", "mild_alerts", "mild"),
        ("false_alarm", "fp", "healthy"),
        ("fault_recall", "detected", "faults"),
    ):
        for omit in [None] if name == "fault_recall" else [None, 1, 3, 8]:
            values = []
            for seed in range(501, 513):
                by_order = []
                for order in range(5):
                    by_method = []
                    for method in METHODS:
                        key = seed, order, method
                        r = pooled[key]
                        num, den = int(r[count]), int(r[denominator])
                        if omit is not None:
                            group = groups[key + (omit,)]
                            num -= int(group["hit" if count == "mild_alerts" else count])
                            den -= int(group[denominator])
                        by_method.append(num / den)
                    by_order.append(by_method)
                values.append(by_order)
            arr = np.asarray(values)
            deltas = arr[:, :, 1] - arr[:, :, 0]
            seed_means = deltas.mean(axis=1)
            lower, upper = np.quantile(seed_means[take].mean(axis=1), [0.025, 0.975])
            output.append(
                dict(
                    metric=name,
                    omitted_pair="none" if omit is None else omit,
                    samples_per_draw=den,
                    seeds=len(seed_means),
                    orders=arr.shape[1],
                    guarded=arr[:, :, 0].mean(),
                    robust=arr[:, :, 1].mean(),
                    delta=deltas.mean(),
                    seed_bootstrap_low=lower,
                    seed_bootstrap_high=upper,
                    higher_draws=int((deltas > 0).sum()),
                    equal_draws=int((deltas == 0).sum()),
                    lower_draws=int((deltas < 0).sum()),
                )
            )
    return output


def save(path, rows):
    import io

    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: format(float(value), ".9f")
                if isinstance(value, (float, np.floating))
                else value
                for key, value in row.items()
            }
        )
    data = buf.getvalue().encode()
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(f"Use a new output directory for changed results: {path}")
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study = parser.add_mutually_exclusive_group(required=True)
    study.add_argument("--csv", type=Path, help="Original unmodified FrostByte 2019 CSV")
    parser.add_argument("--output", type=Path, default=HERE)
    study.add_argument("--paired-only", action="store_true", help="Use just the published results")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if not args.paired_only:
        infer, cols, x, y, level, results_dir = load_public(args.csv)
        print("Rejected malformed inputs:", check_rejection(infer, cols, x))
        stress = simulate(infer, x, y, level, cols)
        save(args.output / "stress.csv", stress)
        print("Stress tests:", len(stress))
    else:
        results_dir = RESULTS
    save(args.output / "paired.csv", paired(results_dir))
    print("Verified paired summaries for 12 seeds and five calibration orders each.")


if __name__ == "__main__":
    main()
