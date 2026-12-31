"""Reproduce historical calibration, rule screening and follow-up experiments."""

from collections import defaultdict

import numpy as np

from . import calibration as det
from . import flow, guarded, robust, train
from .flow import check
from .transfer import calibrated


def predictions(data, full):
    x, y, _, g = data
    for fold, seed, groups in train.cases():
        pool, spare, test = train.split(g, groups)
        cal = spare[y[spare] == 0]
        fit = train.take(y, train.draw(y, pool, seed), 10)
        model = train.fit_model(x[fit], y[fit], seed)
        pred = model["forest"].predict_proba(train.transform(x[np.r_[cal, test]], model["ref"]))
        orders = np.stack(
            [
                np.random.default_rng([2026, seed, i, *groups[2]]).permutation(len(cal))
                for i in range(det.REPEATS)
            ]
        )
        design = fold if fold == "primary" else fold[:-1]
        yield design, fold, seed, fit, cal, test, orders, pred
        if not full:
            break


def calibration(data, out, full):
    x, y, sl, g = data
    merged = defaultdict(list)
    for design, fold, seed, fit, cal, test, orders, p in predictions(data, full):
        h = det.fit_head(x[fit], y[fit])
        scores = det.score(x[np.r_[cal, test]], p, h)
        for name, (raw, top) in scores.items():
            check(np.isfinite(raw).all(), "invalid score")
            t = det.thresholds(raw[: len(cal)], orders, name)
            check((np.diff(t, axis=1) >= 0).all(), "non-nested cutoffs")
            tp, sc = top[len(cal) :], raw[len(cal) :]
            for k, n in enumerate(det.BUDGETS):
                merged[design, seed, name, n].append((test, tp, sc[None, :] > t[:, k, None]))
            if name == "total":
                th = calibrated(raw[: len(cal)])
                merged[design, seed, "legacy", -1].append(
                    (test, tp, np.tile(sc > th, (det.REPEATS, 1)))
                )
        for n in det.BUDGETS:
            count = len(cal) if n < 0 else n
            for name, (_, score_fn, floor) in det.SPLIT_MODELS.items():
                labels, alarms = [], []
                for i, order in enumerate(orders):
                    sel = order[:count]
                    ref, th = det.commission(x[fit[y[fit] == 0]], x[cal[sel]], p[sel], name)
                    sc, guess = score_fn(x[test], p[len(cal) :], ref)
                    flag = sc > th
                    check(
                        np.isfinite(sc).all() and not (flag & (guess == 0)).any(),
                        "Undefined warning",
                    )
                    labels.append(guess)
                    alarms.append(flag)
                merged[design, seed, name, n].append((test, np.stack(labels), np.stack(alarms)))

            for name, calibrate in [
                ("adaptive", guarded.adaptive_calibrate),
                ("guarded", guarded.calibrate),
            ]:
                labels, alarms = [], []
                for order in orders:
                    sel = order[:count]
                    ref, limits = calibrate(x[fit[y[fit] == 0]], x[cal[sel]], p[sel])
                    _, guess, alarm = guarded.predict(x[test], p[len(cal) :], ref, limits)
                    labels.append(guess)
                    alarms.append(alarm)
                merged[design, seed, name, n].append((test, np.stack(labels), np.stack(alarms)))
    by = defaultdict(list)
    for (design, seed, name, n), blocks in merged.items():
        idx = np.concatenate([b[0] for b in blocks])
        expected = (
            np.flatnonzero(np.isin(g, train.PRIMARY[2]))
            if design == "primary"
            else np.arange(len(x))
        )
        np.testing.assert_array_equal(np.sort(idx), expected)
        top = np.concatenate([np.broadcast_to(b[1], b[2].shape) for b in blocks], axis=1)
        alarms = np.concatenate([b[2] for b in blocks], axis=1)
        for i, alarm in enumerate(alarms):
            stats = summarize(data, idx, top[i], alarm)
            by[design, name, n].append(stats)
    rows = []
    for (design, name, n), res in by.items():
        a = {k: np.array([r[k] for r in res]) for k in res[0]}
        v = {k: j.mean() for k, j in a.items()}
        for k in [
            "fpr",
            "recall",
            "mild_sent",
            "fwc_sent",
            "macro",
            "mild_top",
            "fwc_top",
            "worst_pair",
            "review_fpr",
        ]:
            v[k + "_min"] = a[k].min()
            v[k + "_max"] = a[k].max()
        rows.append(
            dict(
                design=design,
                method=name,
                extra=n,
                seeds=len(res) // det.REPEATS,
                share_at_goal=(a["fpr"] <= 0.01).mean(),
                **v,
            )
        )

    train.save(out / "calibration.csv", rows)


def macro(y, p):
    m = np.bincount(y * 5 + p, minlength=25).reshape(5, 5)
    return (2 * np.diag(m) / (m.sum(0) + m.sum(1))).mean()


def summarize(data, idx, guess, alarm):
    x, y, sl, g = data
    y, sl, g = y[idx], sl[idx], g[idx]
    healthy = y == 0
    ok = y == guess
    alertok = ok & alarm
    results = dict(
        fp=int(alarm[healthy].sum()),
        tp=int(alarm[~healthy].sum()),
        fpr=alarm[healthy].mean(),
        recall=alarm[~healthy].mean(),
        review_fpr=(guess[healthy] != 0).mean(),
        review_recall=(guess[~healthy] != 0).mean(),
        accuracy=ok.mean(),
        macro=macro(y, guess),
        warned_correct=alertok[~healthy].mean(),
        worst_pair=max(alarm[(g == i) & healthy].mean() for i in np.unique(g)),
    )
    for suffix, mask in [("top", ok), ("sent", alertok), ("detected", alarm)]:
        vals = []
        for j, name in enumerate(det.NAMES[1:], 1):
            mild = (y == j) & (sl == 1)
            results[name + "_" + suffix] = v = mask[mild].mean()
            vals.append(v)
        results["mild_" + suffix] = np.mean(vals)
    return results


def aggregate(data, out, bucket, methods, prefix):
    logs = []
    pairs = []
    x, y, sl, g = data
    agg = defaultdict(list)
    for (design, seed, i), blocks in bucket.items():
        idx, top, flags = [np.concatenate(a, axis=0) for a in zip(*blocks)]
        expected = (
            np.flatnonzero(np.isin(g, train.PRIMARY[2]))
            if design == "primary"
            else np.arange(len(x))
        )
        np.testing.assert_array_equal(np.sort(idx), expected)
        old = flags[:, methods.index("guarded")]
        for method, warn in zip(methods, flags.T, strict=True):
            if method != "sensitive":
                check(not np.any((warn != old) & (top != 1)), "Other classes changed")
            res = train.measures(data, idx, top, warn, old)
            agg[design, method].append(res)
            meta = dict(design=design, seed=seed, order=i, method=method)
            logs.append(dict(**meta, **res))
            for j in np.unique(g[idx]):
                use = g[idx] == j
                yg = y[idx[use]]
                m = (yg == 1) & (sl[idx[use]] == 1)
                w = warn[use]
                h = yg == 0
                pairs.append(
                    dict(
                        **meta,
                        pair=int(j),
                        healthy=int(h.sum()),
                        fp=int(w[h].sum()),
                        fpr=w[h].mean(),
                        below=int(100 * w[h].sum() < h.sum()),
                        mild=int(m.sum()),
                        hit=int((w & (top[use] == 1))[m].sum()),
                        mild_correct=(w & (top[use] == 1))[m].mean(),
                    )
                )

    summary = []
    for (design, method), items in agg.items():
        refs = agg[design, "guarded"]
        delta = np.array(
            [a["mild_correct"] - b["mild_correct"] for a, b in zip(items, refs, strict=True)]
        )
        avg = {k: np.mean([a[k] for a in items]) for k in items[0]}
        summary.append(
            dict(
                design=design,
                method=method,
                draws=len(items),
                **avg,
                gain=delta.mean(),
                better=int((delta > 0).sum()),
                worse=int((delta < 0).sum()),
                fpr_max=max(a["fpr"] for a in items),
                pair_max=max(a["worst_pair"] for a in items),
                mild_min=min(a["mild_correct"] for a in items),
                mild_max=max(a["mild_correct"] for a in items),
            )
        )
    train.save(out / (prefix + "comparison.csv"), summary)
    train.save(out / (prefix + "draws.csv"), logs)
    train.save(out / (prefix + "conditions.csv"), pairs)
    return summary


def screening(data, out, full):
    x, y, _, _ = data
    first, second = defaultdict(list), defaultdict(list)
    for design, fold, seed, fit, cal, test, orders, p in predictions(data, full):
        healthy = x[fit[y[fit] == 0]]
        for i, order in enumerate(orders):
            sel = order[:10]
            obj = robust.commission(healthy, x[cal[sel]], p[sel])
            for bucket, decide in [(first, flow.decisions), (second, robust.decide)]:
                _, top, _, rules = decide(x[test], p[len(cal) :], obj)
                bucket[design, seed, i].append(
                    (
                        test,
                        top,
                        np.column_stack(
                            [
                                rules[name]
                                for name in (flow.RULES if bucket is first else robust.MODES)
                            ]
                        ),
                    )
                )
    aggregate(data, out, first, flow.RULES, "v5_")
    aggregate(data, out, second, list(robust.MODES), "followup_")


if __name__ == "__main__":
    args = train.arguments(__doc__, ["v4", "v5", "v4-main", "v5-main"])
    args.out.mkdir(parents=True)
    fn = calibration if args.study.startswith("v4") else screening
    fn(train.target(args.csv), args.out, not args.study.endswith("-main"))
