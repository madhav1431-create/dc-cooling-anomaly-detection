"""Rebuild the temperature-only forest and replay the paired sampling experiment."""

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.utils.class_weight import compute_sample_weight

from . import inference, robust, snapshot
from .flow import check
from .inference import COLUMNS, NAMES, thermal

CSV_SHA = "5fff4eec0298f8ea0604434974654f6be77f046b1ea2c20533edca82c6894fdb"
TARGET = ["NORMAL", "CONDENSER_FLOW", "EVAPORATOR_FLOW", "REFRIGERANT_LEAK", "NON_CONDENSABLES"]
PRIMARY = ([0, 2, 4, 6], [5, 7], [1, 3, 8])
SEEDS = (42, 17, 83, 5, 13, 29, 47, 61, 73, 97)


def arguments(description, choices):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("study", choices=choices)
    parser.add_argument(
        "--phase",
        type=Path,
        default=Path("rp1043_phase2"),
        help="Trusted RP-1043 source code with prepared physics data",
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="A new directory")
    args = parser.parse_args()
    check(
        hashlib.sha256(args.csv.read_bytes()).hexdigest() == CSV_SHA,
        "Expected the original FrostByte_2019.csv",
    )
    if not (args.phase / "prepared_physics" / "train.npz").is_file():
        parser.error("Prepare RP-1043 training and validation data first")
    sys.path.insert(0, str(args.phase.resolve()))
    if args.out.exists():
        parser.error("Choose a new output directory")
    return args


def target(path):
    x = inference.parse(path.read_bytes())
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([TARGET.index(row["Label"]) for row in rows])
    sl = np.array([int(float(row["SL"])) for row in rows])
    group = 3 * np.argmin(abs(x[:, 0, None] - [5, 10, 15]), axis=1) + np.argmin(
        abs(x[:, 2, None] - [23, 28, 33]), axis=1
    )
    check(len(np.unique(x, axis=0)) == len(x) == 5000, "Check repeated readings")
    return x, y, sl, group


@lru_cache(None)
def source(part="train", capacity=False):
    from improvement.data import FIELDS, load

    d = load(part)
    keep = np.isin(d["family"], NAMES)
    a = d["x"][keep, 12, :].astype(float)
    x = (a[:, [FIELDS.index(k) for k in COLUMNS]] - 32) / 1.8
    if capacity:
        x = np.column_stack((x, a[:, [FIELDS.index(k) for k in ["FWC", "FWE"]]]))
    y = np.array([NAMES.index(k) for k in d["family"][keep]])
    if part == "train":
        check(len(y) == 3166, "Source training set changed")
    return x, y


def save(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source_features():
    x, y = source()
    return transform(x, reference(x[y == 0])), y


def forest(x, y, w, seed):
    return ExtraTreesClassifier(
        n_estimators=160, max_features="sqrt", min_samples_leaf=2, random_state=seed, n_jobs=1
    ).fit(x, y, sample_weight=w)


def split(g, groups):
    out = [np.flatnonzero(np.isin(g, ids)) for ids in groups]
    check(
        all(len(idx) > 0 for idx in out)
        and np.array_equal(np.sort(np.concatenate(out)), np.arange(len(g))),
        "Overlap or missing rows",
    )
    return out


def designs():
    yield "primary", PRIMARY, 42
    for seed in (17, 83):
        yield "seed" + str(seed), PRIMARY, seed
    for j in range(9):
        test = [j]
        cal = [(j + 4) % 9, (j + 8) % 9]
        yield "pair" + str(j), ([i for i in range(9) if i not in test + cal], cal, test), 42
    for kind in ["evap", "cond"]:
        for b in range(3):

            def ix(i, j, orientation=kind):
                return 3 * i + j if orientation == "evap" else i + 3 * j

            test = [ix(b, j) for j in range(3)]
            cal = [ix((b + 1) % 3, b), ix((b + 2) % 3, (b + 1) % 3)]
            yield kind + str(b), ([i for i in range(9) if i not in test + cal], cal, test), 42


def reference(healthy):
    check(healthy.shape[1] == 8 and len(healthy) > 0, "Need healthy temperatures")
    z = thermal(healthy)
    med = np.median(z, axis=0)
    scale = np.maximum(
        1.4826 * np.median(abs(z - med), axis=0),
        [0.03, 0.03, 0.05, 0.05, 0.45, 1.5, 0.45, 0.6, 0.05, 0.08],
    )
    return med, scale


def transform(x, ref):
    check(x.ndim == 2 and x.shape[1] == 8 and np.isfinite(x).all(), "Expected 8 temperatures")
    med, scale = ref
    return np.arcsinh(np.clip((thermal(x) - med) / scale, -25, 25))


def draw(y, pool, seed):
    rng = np.random.default_rng(seed)
    ids = np.concatenate(
        [rng.choice(np.flatnonzero(y[pool] == k), size=40, replace=False) for k in range(5)]
    )
    rng.shuffle(ids)
    return pool[ids]


def take(y, base, k):
    rank = np.zeros(len(base), int)
    for label in range(5):
        rank[y[base] == label] = np.arange(1, 41)
    return base[rank <= k]


def cases():
    for seed in SEEDS:
        yield "primary", seed, PRIMARY
    for fold, groups, _ in designs():
        if fold.startswith(("pair", "evap", "cond")):
            for seed in SEEDS[:3] if fold.startswith("pair") else (42,):
                yield fold, seed, groups


def fit_model(x, y, seed):
    ref = reference(x[y == 0])
    zs, ys = source_features()
    z = transform(x, ref)
    # v3 multiplies by a precomputed ratio. Match the order of operations exactly.
    weights = compute_sample_weight("balanced", ys) * (len(y) / len(ys))
    model = forest(np.vstack((zs, z)), np.r_[ys, y], np.r_[weights, np.ones(len(y))], seed)
    return dict(forest=model, ref=ref)


def measures(data, ids, top, warn, old):
    x, y, sl, g = data
    y, sl, g = y[ids], sl[ids], g[ids]
    h = y == 0
    c = y == 1
    mild = c & (sl == 1)
    named = top == 1
    new = warn & ~old
    lost = old & ~warn
    other = y > 1
    fp = int(warn[h].sum())
    hit = mild & named & warn
    return dict(
        n=len(y),
        healthy=int(h.sum()),
        fp=fp,
        fpr=fp / h.sum(),
        below=int(100 * fp < h.sum()),
        faults=int((~h).sum()),
        detected=int(warn[~h].sum()),
        recall=warn[~h].mean(),
        mild=int(mild.sum()),
        mild_named=int((named & mild).sum()),
        mild_alerts=int(hit.sum()),
        mild_correct=hit.sum() / mild.sum(),
        mild_detected=warn[mild].mean(),
        fwc_alerted=(warn & named)[c].mean(),
        strong_correct=(warn & named)[c & ~mild].mean(),
        other_recall=warn[other].mean(),
        wrong_fwc=int((warn & named & other).sum()),
        extra_wrong=int((new & named & other).sum()),
        added_mild=int((new & mild & named).sum()),
        lost_mild=int((lost & mild & named).sum()),
        lost_strong=int((lost & c & ~mild & named).sum()),
        new_fp=int((new & h).sum()),
        removed_fp=int((lost & h).sum()),
        correct=(warn & (top == y))[~h].mean(),
        worst_pair=max(warn[h & (g == j)].mean() for j in np.unique(g)),
    )


def fresh(data, out):
    x, y, sl, g = data
    pool = defaultdict(list)
    for fold, oldseed, groups in cases():
        if oldseed != 42:
            continue
        design = "primary" if fold == "primary" else fold[:-1]
        train, cal, test = split(g, groups)
        cal = cal[y[cal] == 0]
        for seed in range(501, 513 if design == "primary" else 504):
            check(seed not in SEEDS, "Seed reused")
            ids = take(y, draw(y, train, seed), 10)
            check(len(set(ids)) == 50 and (np.bincount(y[ids]) == 10).all(), "Fit labels")
            check(not set(g[ids]) & set(g[test]) and not set(g[cal]) & set(g[test]), "Overlap")
            model = fit_model(x[ids], y[ids], seed)
            p = model["forest"].predict_proba(transform(x[np.r_[cal, test]], model["ref"]))
            for i in range(5):
                sel = np.random.default_rng([905, seed, i, *groups[2]]).permutation(len(cal))[:10]
                check(
                    len(set(cal[sel])) == 10 and not set(cal[sel]) & set(ids), "Calibration budget"
                )
                obj = robust.commission(x[ids[y[ids] == 0]], x[cal[sel]], p[sel])
                raw, top, s, rules = robust.decide(x[test], p[len(cal) :], obj)
                pool[design, seed, i].append((test, top, np.column_stack(list(rules.values()))))
        print(fold, "done", flush=True)

    rows = []
    pairs = []
    for (design, seed, i), blocks in pool.items():
        idx, top, flags = [np.concatenate(a, axis=0) for a in zip(*blocks)]
        expected = (
            np.flatnonzero(np.isin(g, PRIMARY[2])) if design == "primary" else np.arange(len(x))
        )
        np.testing.assert_array_equal(np.sort(idx), expected)
        old = flags[:, 0]
        for m, w in zip(robust.MODES, flags.T, strict=True):
            if m != "sensitive":
                check(not np.any((w != old) & (top != 1)), "Changed other alerts")
            rows.append(
                dict(
                    design=design, seed=seed, order=i, method=m, **measures(data, idx, top, w, old)
                )
            )
            for j in np.unique(g[idx]):
                mask = g[idx] == j
                he = mask & (y[idx] == 0)
                mi = mask & (y[idx] == 1) & (sl[idx] == 1)
                pairs.append(
                    dict(
                        design=design,
                        seed=seed,
                        order=i,
                        method=m,
                        pair=int(j),
                        healthy=int(he.sum()),
                        fp=int(w[he].sum()),
                        fpr=w[he].mean(),
                        mild=int(mi.sum()),
                        hit=int((w & (top == 1))[mi].sum()),
                    )
                )
    check(len(rows) == 105 * len(robust.MODES), "Missing fresh runs")
    save(out / "fresh_draws.csv", rows)
    save(out / "fresh_conditions.csv", pairs)
    summary = []
    for design in ("primary", "pair", "evap", "cond"):
        for method in robust.MODES:
            a = [r for r in rows if r["method"] == method and r["design"] == design]
            fields = {k: np.mean([r[k] for r in a]) for k in list(a[0])[4:]}
            summary.append(
                dict(
                    design=design,
                    method=method,
                    draws=len(a),
                    **fields,
                    fpr_max=max(r["fpr"] for r in a),
                    pair_max=max(r["worst_pair"] for r in a),
                )
            )
            if method in ("guarded", "robust"):
                print(
                    design,
                    method,
                    *[
                        round(100 * summary[-1][k], 3)
                        for k in ["mild_correct", "fpr", "recall", "below", "fpr_max", "pair_max"]
                    ],
                )
    save(out / "fresh_comparison.csv", summary)


def rebuild(data, out):
    x, y, sl, g = data
    pool, spare, test = split(g, PRIMARY)
    seed = 42
    ids = take(y, draw(y, pool, seed), 10)
    model = fit_model(x[ids], y[ids], seed)
    cal = spare[y[spare] == 0]
    order = np.random.default_rng([2026, seed, 0, *PRIMARY[2]]).permutation(len(cal))
    reserve = x[cal[order[:10]]]
    p = model["forest"].predict_proba(transform(reserve, model["ref"]))
    config = robust.commission(x[ids[y[ids] == 0]], reserve, p)
    arrays = snapshot.pack(model["forest"], model["ref"])
    snapshot.save(out, arrays, config)
    actual = model["forest"].predict_proba(transform(x, model["ref"]))
    np.testing.assert_allclose(actual, inference.probabilities(x, arrays), atol=1e-12, rtol=0)
    _, top, _, rules = robust.decide(x, actual, config)
    _, frozen_top, _, frozen_rules = inference.infer(x)
    np.testing.assert_array_equal(top, frozen_top)
    for key in rules:
        np.testing.assert_array_equal(rules[key], frozen_rules[key])
    rows = [
        dict(method=k, **measures(data, test, top[test], w[test], rules["guarded"][test]))
        for k, w in rules.items()
    ]
    save(out / "saved_run.csv", rows)
    print("Matched all frozen diagnoses and decisions on 5,000 rows.")


if __name__ == "__main__":
    args = arguments(__doc__, ["rebuild", "fresh"])
    data = target(args.csv)
    if args.study == "rebuild":
        rebuild(data, args.out)
    else:
        args.out.mkdir(parents=True)
        fresh(data, args.out)
