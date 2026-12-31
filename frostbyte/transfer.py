"""Source-only, adaptation and label-budget experiments (v1-v3)."""

import copy
import csv
import warnings
from collections import defaultdict
from functools import lru_cache

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

from . import train
from .flow import check
from .inference import COLUMNS, NAMES, thermal
from .train import forest, reference, transform

COLS = COLUMNS + ["Cond_Capacity", "Evap_Capacity"]
METHODS = ("trees", "pooled", "scratch", "tuned", "linear", "frozen_head")
PAIRS = {"pooled": "trees", "tuned": "scratch", "frozen_head": "linear"}
SHOTS = (1, 2, 5, 10, 20, 40)


@lru_cache(None)
def original():
    x, y = train.source()
    val, labels = train.source("validation")
    clf = ExtraTreesClassifier(
        n_estimators=300, max_features="sqrt", min_samples_leaf=3, n_jobs=1, random_state=42
    )
    clf.fit(features(x), y, sample_weight=compute_sample_weight("balanced", y).astype(np.float32))
    scores = 1 - clf.predict_proba(features(val[labels == 0]))[:, 0]
    threshold = np.sort(scores)[-1 - len(scores) // 100]
    return clf, threshold


def transfer(data, out, phase):
    clf, threshold = original()
    x, y = data[:2]
    rows = []
    domains = [("FrostByte", (x, y))]
    if (phase / "prepared_physics" / "test.npz").is_file():
        domains.append(("RP-1043", train.source("test")))
    else:
        print("Source test partition unavailable. Reporting external results only.")
    for name, (a, b) in domains:
        f = summarize(b, clf.predict_proba(features(a)), threshold)
        rows.append(
            dict(
                domain=name,
                cutoff=threshold,
                **{k: v for k, v in f.items() if k not in ("matrix", "by_class")},
            )
        )
    train.save(out / "transfer.csv", rows)


def adaptation(args, data, full):
    x, _ = ingest(args.csv)
    _, y, _, groups = data
    rows = []
    pooled = defaultdict(list)
    for design, split_groups, seed in train.designs():
        train_ids, cal, test = train.split(groups, split_groups)
        obj, _ = fit_adaptation(x[train_ids], y[train_ids], seed)
        for name in obj["models"]:
            p = predict_adaptation(obj, name, x[cal])
            cutoff = (
                original()[1]
                if name in ("original", "coral")
                else calibrated(1 - p[y[cal] == 0, 0])
            )
            prob = predict_adaptation(obj, name, x[test])
            values = summary(y[test], prob, cutoff)
            group = design[:-1] if design.startswith(("pair", "evap", "cond")) else design
            pooled[group, name].append((test, prob, np.full(len(test), cutoff)))
            rows.append(
                dict(
                    fold=design,
                    seed=seed,
                    method=name,
                    cutoff=cutoff,
                    **{k: v for k, v in values.items() if k not in ("matrix", "per_class")},
                )
            )
        if not full:
            break
    train.save(args.out / "adaptation_by_fold.csv", rows)
    rename = {
        "balanced": "balanced_accuracy",
        "macro": "macro_f1",
        "outside_flow_accuracy": "accuracy_excluding_true_flow",
        "warned_and_named": "warned_and_named_correctly",
        "wrong_name": "wrong_fault_name",
    }
    summary_rows = []
    for (group, name), blocks in pooled.items():
        idx, probs, limits = [np.concatenate(col) for col in zip(*blocks, strict=True)]
        if group in ("pair", "evap", "cond"):
            np.testing.assert_array_equal(np.sort(idx), np.arange(len(y)))
        fields = summary(y[idx], probs, limits)
        summary_rows.append(
            dict(
                design=group,
                method=name,
                **{
                    rename.get(k, k): v
                    for k, v in fields.items()
                    if k not in ("matrix", "per_class")
                },
            )
        )
    train.save(args.out / "v2_comparison.csv", summary_rows)


def curves(data, out, full):
    x, y, sl, g = data
    packed = defaultdict(list)
    for tag, seed, groups in train.cases():
        pool, _, test = train.split(g, groups)
        draw = train.draw(y, pool, seed)
        design = "primary" if tag == "primary" else tag[:-1]
        for k in SHOTS:
            idx = train.take(y, draw, k)
            obj = fit(x[idx], y[idx], seed)
            packed[design, seed, k].append((test, predict(obj, x[test])))
        if not full:
            break
    by = defaultdict(list)
    for (design, seed, k), blocks in packed.items():
        idx = np.concatenate([a for a, _ in blocks])
        predictions = np.concatenate([p for _, p in blocks], axis=1)
        expected = (
            np.flatnonzero(np.isin(g, train.PRIMARY[2]))
            if design == "primary"
            else np.arange(len(y))
        )
        np.testing.assert_array_equal(np.sort(idx), expected)
        for method, p in zip(METHODS, predictions, strict=True):
            fields, _ = metrics(y[idx], p, sl[idx])
            by[design, k, method].append(fields)
    results = []
    pairs = []
    for (design, k, method), runs in by.items():
        stats = describe(runs)
        results.append(
            dict(
                design=design,
                labels=k * 5,
                method=method,
                draws=len(runs),
                **{
                    name + "_" + field: val
                    for name, item in stats.items()
                    for field, val in item.items()
                },
            )
        )
        if method in PAIRS:
            baseline = by[design, k, PAIRS[method]]
            diffs = [
                {key: a[key] - b[key] for key in ("accuracy", "macro", "recall", "fpr", "balanced")}
                for a, b in zip(runs, baseline, strict=True)
            ]
            paired = describe(diffs)
            pairs.append(
                dict(
                    design=design,
                    labels=k * 5,
                    source_method=method,
                    local=PAIRS[method],
                    seeds=len(runs),
                    f1_wins=sum(v["macro"] > 1e-12 for v in diffs),
                    **{
                        name + "_" + field: val
                        for name, item in paired.items()
                        for field, val in item.items()
                    },
                )
            )
    train.save(out / "curves.csv", results)
    train.save(out / "paired.csv", pairs)


def features(x):
    check(x.shape[1] == 8 and np.isfinite(x).all(), "Missing inputs")
    ei, eo, ci, co, te, tc, ts, td = x.T
    e, c = ei - eo, co - ci
    return np.column_stack(
        [
            x,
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


def summarize(y, p, threshold):
    pred = p.argmax(axis=1)
    score = 1 - p[:, 0]
    alarm = score > threshold
    healthy = y == 0
    cm = confusion_matrix(y, pred, labels=range(5))
    tp, fp = int(sum(alarm & ~healthy)), int(sum(alarm & healthy))
    tpr, fpr = tp / int(sum(~healthy)), fp / int(sum(healthy))
    return dict(
        rows=len(y),
        healthy=int(healthy.sum()),
        faults=int(sum(~healthy)),
        detected=tp,
        false_warnings=fp,
        recall=tpr,
        false_rate=fpr,
        balanced_accuracy=(tpr + 1 - fpr) / 2,
        auc=float(roc_auc_score(~healthy, score)),
        correct=int(np.trace(cm)),
        accuracy=float(np.trace(cm) / len(y)),
        macro_f1=float(f1_score(y, pred, labels=range(5), average="macro", zero_division=0)),
        matrix=cm.tolist(),
        by_class=[
            dict(
                label=c, n=int(sum(y == i)), flagged=int(sum(alarm[y == i])), correct=int(cm[i, i])
            )
            for i, c in enumerate(NAMES)
        ],
    )


def ingest(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        check(
            rows.fieldnames and all(rows.fieldnames.count(k) == 1 for k in COLS),
            "Missing or repeated channels",
        )
        vals = list(rows)
    check(len(vals) > 0, "No snapshots")
    a = np.array([[float(r[k]) for k in COLS] for r in vals])
    check(np.isfinite(a).all() and np.all(a[:, 8:] > 0), "Invalid reading")
    de = a[:, 0] - a[:, 1]
    dc = a[:, 3] - a[:, 2]
    check(
        np.all(de > 0.05) and np.all(dc > 0.05),
        "Check evaporator and condenser temperature direction",
    )
    # The output has two heat-capacity rates in kW/K, not measured gpm.
    return np.column_stack((a[:, :8], a[:, 8] / dc, a[:, 9] / de)), vals


def calibrated(z):
    # Original quantile convention: strict >, no more than floor(1% of n) allowed.
    return float(max(0.5, np.sort(z)[-1 - len(z) // 100]))


def power(c, p):
    lam, q = np.linalg.eigh(c)
    return (q * np.maximum(lam, 0.00001) ** p) @ q.T


def coral(a, b):
    # Align incoming target snapshots to the frozen source forest in standardized coordinates.
    ma, mb = a.mean(0), b.mean(0)
    sa, sb = np.maximum(a.std(0), 1e-6), np.maximum(b.std(0), 1e-6)

    def cov(x):
        return np.cov(x, rowvar=False) + 0.1 * np.eye(x.shape[1])

    w = power(cov((b - mb) / sb), -0.5) @ power(cov((a - ma) / sa), 0.5)
    return ma, mb, sa, sb, w


def fit_ref(xh):
    z = thermal(xh[:, :8])
    med = np.median(z, axis=0)
    floor = np.array([0.03, 0.03, 0.05, 0.05, 0.45, 1.5, 0.45, 0.6, 0.05, 0.08])
    scale = np.maximum(1.4826 * np.median(abs(z - med), axis=0), floor)
    return med, scale, np.median(xh[:, 8:], axis=0)


def relative(x, ref, temp=False):
    med, scale, flow = ref
    z = np.arcsinh(np.clip((thermal(x[:, :8]) - med) / scale, -25, 25))
    if temp:
        return z
    # Remove small flow changes, saturate at a 6% loss like the original policy.
    evidence = np.clip((1 - x[:, 8:] / flow - 0.03) / 0.03, 0, 1)
    return np.column_stack((z, 3 * evidence))


def net(x, y, seed, initial=None):
    model = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        alpha=0.005,
        learning_rate_init=0.005,
        batch_size=64,
        random_state=seed if initial is None else seed + 100,
        shuffle=True,
        solver="adam",
        warm_start=initial is not None,
        tol=0,
        n_iter_no_change=10000,
        max_iter=1,
    )
    # Carry forward weights only. Starting a new optimizer avoids source momentum.
    if initial is not None:
        model = copy.deepcopy(initial)
        model.warm_start = True
        model.random_state = seed
        if hasattr(model, "_optimizer"):
            del model._optimizer
    weights = compute_sample_weight("balanced", y)
    cycles = 42 if len(x) > 1000 else 68
    rng = np.random.default_rng(seed)
    for epoch in range(cycles):
        ix = rng.permutation(len(y))
        model.partial_fit(x[ix], y[ix], classes=np.arange(5), sample_weight=weights[ix])
    return model


@lru_cache(3)
def source_models(seed):
    s, y = train.source(capacity=True)
    ref = fit_ref(s[y == 0])
    w = compute_sample_weight("balanced", y)
    data = {}
    for temp in (True, False):
        z = relative(s, ref, temp)
        data[temp] = (z, net(z, y, seed), forest(z, y, w, seed))
    return features(s[:, :8]), y, data


def fit_adaptation(pool, y, seed):
    # Training sees adaptation rows only. Target labels used only for sampling and supervised fits.
    rng = np.random.default_rng(seed)
    ids = np.concatenate(
        [rng.choice(np.flatnonzero(y == k), size=40, replace=False) for k in range(5)]
    )
    rng.shuffle(ids)
    u, v = pool[ids], y[ids]
    ref = fit_ref(u[v == 0])
    base, ys, data = source_models(seed)
    orig, _ = original()
    models = {
        "original": orig,
        "coral": orig,
        "threshold_only": orig,
        "healthy_reference": data[False][2],
    }
    for temp in (True, False):
        zs, mlp, _ = data[temp]
        z = relative(u, ref, temp)
        suffix = "_temp" if temp else ""
        wt = np.ones(len(v))
        models["trees" + suffix] = forest(z, v, wt, seed)
        # Equal total domain weight and equal per-class weight within each.
        ws = compute_sample_weight("balanced", ys) * (len(v) / len(ys))
        models["pooled" + suffix] = forest(np.vstack((zs, z)), np.r_[ys, v], np.r_[ws, wt], seed)
        models["scratch" + suffix] = net(z, v, seed)
        models["tuned" + suffix] = net(z, v, seed, mlp)
    return dict(models=models, ref=ref, align=coral(base, features(pool[:, :8]))), ids


def predict_adaptation(obj, k, x):
    if k in ("original", "threshold_only", "coral"):
        z = features(x[:, :8])
        if k == "coral":
            ma, mb, sa, sb, w = obj["align"]
            z = ((z - mb) / sb @ w) * sa + ma
    else:
        z = relative(x, obj["ref"], k.endswith("_temp"))
    clf = obj["models"][k] if "models" in obj else obj["classifier"]
    p = clf.predict_proba(z)
    check(
        np.array_equal(clf.classes_, np.arange(5))
        and np.isfinite(p).all()
        and np.allclose(p.sum(axis=1), 1),
        "Check probability output",
    )
    return p


def summary(y, p, t):
    s = 1 - p[:, 0]
    a = s > t
    top = p.argmax(1)
    h = y == 0
    m = confusion_matrix(y, top, labels=range(5))
    recall = float(a[~h].mean())
    fpr = float(a[h].mean())
    same = top == y
    return dict(
        n=len(y),
        healthy=int(sum(h)),
        faults=int(sum(~h)),
        detected=int(a[~h].sum()),
        false_warnings=int(a[h].sum()),
        fpr=fpr,
        recall=recall,
        balanced=(1 + recall - fpr) / 2,
        accuracy=float(same.mean()),
        macro=float(f1_score(y, top, average="macro", zero_division=0)),
        auc=float(roc_auc_score(~h, s)),
        matrix=m.tolist(),
        warned_and_named=int(sum(same & ~h & a)),
        wrong_name=int(sum(~same & a & (top > 0))),
        outside_flow_accuracy=float(same[np.isin(y, [0, 3, 4])].mean()),
        per_class=[
            dict(
                label=k,
                n=int(sum(y == i)),
                flagged=int(a[y == i].sum()),
                correct=int(m[i, i]),
                both=int((same & a & (y == i)).sum()),
            )
            for i, k in enumerate(NAMES)
        ],
    )


@lru_cache(10)
def pretrain(seed):
    z, y = train.source_features()
    return net(z, y, seed)


def hidden(net, z):
    for w, b in zip(net.coefs_[:-1], net.intercepts_[:-1]):
        z = np.maximum(0, z @ w + b)
    return z


def fit(x, y, seed):
    check(len(np.unique(y)) == 5 and len(x) == len(y), "Training rows")
    ref = reference(x[y == 0])
    z = transform(x, ref)
    zs, ys = train.source_features()
    init = pretrain(seed)
    local = forest(z, y, np.ones(len(y)), seed)
    ws = compute_sample_weight("balanced", ys) * (len(y) / len(ys))
    pooled = forest(np.vstack((zs, z)), np.r_[ys, y], np.r_[ws, np.ones(len(y))], seed)
    with warnings.catch_warnings():
        # sklearn clips batch size 64 to the number of examples in the small tiers.
        warnings.filterwarnings("ignore", message="Got .*batch_size.*")
        scratch = net(z, y, seed)
        tuned = net(z, y, seed, init)

    def head(a):
        return LogisticRegression(C=1.0, max_iter=1000, random_state=seed).fit(a, y)

    return dict(
        ref=ref,
        init=init,
        models={
            "trees": local,
            "pooled": pooled,
            "scratch": scratch,
            "tuned": tuned,
            "linear": head(z),
            "frozen_head": head(hidden(init, z)),
        },
    )


def predict(obj, x):
    z = transform(x, obj["ref"])
    out = []
    for k in METHODS:
        clf = obj["models"][k]
        check(np.array_equal(clf.classes_, np.arange(5)), "Labels changed")
        out.append(clf.predict_proba(hidden(obj["init"], z) if k == "frozen_head" else z))
    p = np.stack(out)
    check(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(-1), 1), "Invalid scores")
    return p


def metrics(y, p, sl):
    guess = p.argmax(1)
    health = y == 0
    alert = (1 - p[:, 0]) > 0.5
    strong = p[:, 1:].max(1) > 0.5
    cm = np.bincount(y * 5 + guess, minlength=25).reshape(5, 5)
    ok = guess == y
    f = 2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))
    info = {
        "macro": float(f.mean()),
        "accuracy": float(ok.mean()),
        "recall": float(alert[~health].mean()),
        "fpr": float(alert[health].mean()),
        "balanced": float((alert[~health].mean() + 1 - alert[health].mean()) / 2),
        "warned_correct": float((alert & ok)[~health].mean()),
        "strong_recall": float(strong[~health].mean()),
        "strong_fpr": float(strong[health].mean()),
        "auc": float(roc_auc_score(~health, 1 - p[:, 0])),
        "tp": int(alert[~health].sum()),
        "fp": int(alert[health].sum()),
        "correct": int(ok.sum()),
    }
    for i, label in enumerate(NAMES):
        info["class_" + label] = float(ok[y == i].mean())
        if i:
            info["mild_" + label] = float(ok[(y == i) & (sl == 1)].mean())
    return info, cm.tolist()


def describe(rows):
    return {
        k: dict(
            mean=float(np.mean(a)),
            sd=float(np.std(a, ddof=1)) if len(a) > 1 else None,
            low=float(min(a)),
            high=float(max(a)),
        )
        for k in rows[0]
        for a in [[r[k] for r in rows]]
    }


if __name__ == "__main__":
    args = train.arguments(__doc__, ["v1", "v2", "v3", "v2-main", "v3-main"])
    args.out.mkdir(parents=True)
    data = train.target(args.csv)
    if args.study == "v1":
        transfer(data, args.out, args.phase)
    elif args.study.startswith("v2"):
        adaptation(args, data, args.study == "v2")
    else:
        curves(data, args.out, args.study == "v3")
