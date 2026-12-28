"""Exploratory follow-up after inspecting gaps. Rotate whole healthy calibration runs."""
import numpy as np

from alarms.compare import SAVE, record, episodes, compare, recalculate
from dataset import HERE, select
from evaluation import cutoff, summarize
from improvement.develop import PAIRS
from leakage.validate import OUT, CONTROLS, join, inputs
from leakage.signals import previous_score
from prepare import digest
from targeted.channels import load
from targeted.charge import fit_dev
from targeted.physics import summary
from targeted.score import read

WORK = SAVE / "rotation"


def start_mask(d):
    dt = d["time_s"][1:, 0] - d["time_s"][:-1, -1]
    return np.r_[True, (d["run"][1:] != d["run"][:-1]) | (np.diff(d["row"]) != 24) |
                 (np.diff(d["segment"]) != 0) | (dt < 5) | (dt > 15)]


def confirm(active, start, changing, bypass):
    """Three hits for a warning that starts while changing or without a previous window."""
    result = np.zeros(len(active), bool)
    count = 0
    for i, flag in enumerate(active):
        if start[i] or not flag:
            count = 0
        if flag:
            if not count:
                pending = bool(start[i] or changing[i])
            count += 1
            pending = pending and count < 3 and not bypass[i]
            result[i] = not pending
    return result


def fit_member(pool, names, evaluations):
    ix = np.isin(pool["run"], names)
    ca, tr = select(pool, ix), select(pool, ~ix)
    if set(ca["run"]) != set(names) or ca["y"].any() or set(ca["run"]) & set(tr["run"]):
        raise ValueError("Unusable calibration group")
    model = fit_dev(tr, summary(tr["x"]))
    def score(d):
        return previous_score(inputs(d), summary(d["x"]), model)
    threshold = cutoff(score(ca))
    return dict(calibration=list(names), train=sorted(map(str, set(tr["run"]))),
                threshold=threshold), {k:score(d) for k, d in evaluations.items()}


def rotation(pool, groups, evaluations, base, label):
    if (set(pool["run"]) & set().union(*(set(d["run"]) for d in evaluations.values()))
            or sorted(sum(map(list, groups), [])) != sorted(set(pool["run"][pool["y"] == 0]))):
        raise ValueError("Check held-out experiments or healthy groups")
    members = [dict(calibration=list(groups[0]), threshold=base["threshold"],
                    train=sorted(map(str, set(pool["run"])-set(groups[0]))))]
    values = {k:[] for k in evaluations}
    for names in groups[1:]:
        print(label, "calibrating on", names, flush=True)
        member, preds = fit_member(pool, names, evaluations)
        members.append(member)
        for k, s in preds.items():
            values[k].append(s)
    answer = dict(members=members, evaluation={})
    for k, d in evaluations.items():
        with np.load(SAVE / (k + ".npz"), allow_pickle=False) as a:
            for col in ("run", "row", "time_s", "segment"):
                np.testing.assert_array_equal(d[col], a[col])
            scores = np.vstack([a["score"], *values[k]])
            votes = (scores > np.array([m["threshold"] for m in members])[:, None]).sum(axis=0)
            majority = (votes > len(members)//2) | a["bypass"]
            start = start_mask(d)
            policies = {
                "original": a["warning"],
                "gap": confirm(a["warning"], start, a["changing"], a["bypass"]),
                "majority": majority,
                "combined": confirm(majority, start, a["changing"], a["bypass"]),
            }
            for flags in policies.values():
                if (a["bypass"] & ~flags).any():
                    raise ValueError("Strong warning suppressed")
        arrays = dict(scores=scores, votes=votes, start=start, **policies)
        dest = WORK / (k + ".npz")
        if dest.exists():
            with np.load(dest, allow_pickle=False) as saved:
                for name, v in arrays.items():
                    np.testing.assert_array_equal(saved[name], v)
        else:
            np.savez_compressed(dest, **arrays)
        measures = {}
        for method, flags in policies.items():
            rows = {}
            for name in np.unique(d["run"]):
                mask = d["run"] == name
                first = np.flatnonzero(flags[mask])
                groups_ = episodes(d, flags & mask)
                rows[str(name)] = dict(n=int(mask.sum()), flags=int(len(first)), bursts=len(groups_),
                                       first=int(first[0]+1) if len(first) else None,
                                       longest=max(map(len, groups_), default=0))
            metrics = {}
            if "y" in d:
                metrics = summarize(d, flags, .5)
                check = dict(**d, start_s=d["time_s"][:, 0], end_s=d["time_s"][:, -1])
                compare(metrics, recalculate(check, flags), k+"."+method)
            measures[method] = dict(runs=rows, metrics=metrics)
        answer["evaluation"][k] = dict(methods=measures, rows_sha256=digest(dest.read_bytes()))
        for run in rows:
            print(k, run, [(v["runs"][run]["flags"], v["runs"][run]["first"]) for v in measures.values()])
    return answer


def main():
    base = read(SAVE / "results.json")
    WORK.mkdir(exist_ok=True)
    parts = {k: load(k) for k in ("train", "validation", "test", "stress", "extra")}
    val = parts["validation"]
    pool = join([parts["train"], select(val, val["y"] == 0)])
    ev = {k: parts[k] for k in ("test", "stress", "extra")}
    with np.load(OUT / "challenge.npz", allow_pickle=False) as a:
        ev["unlabelled"] = {k:a[k] for k in ("run", "x", "time_s", "segment", "row")}
    groups = [tuple(sorted(set(val["run"][val["y"] == 0]))), *PAIRS]
    result = dict(fixed=rotation(pool, groups, ev, base["fixed"]["test"], "fixed"), grouped={},
                  code_sha256=digest((HERE / "alarms/robustness.py").read_bytes()),
                  parent_sha256=digest((SAVE/"results.json").read_bytes()))
    pool = join([parts[k] for k in ("train", "validation", "test", "stress")])
    for level, meta in read(OUT / "results.json")["grouped"].items():
        fit = select(pool, np.isin(pool["run"], meta["train"]+meta["calibration"]))
        test = select(pool, np.isin(pool["run"], meta["test"]))
        groups = [tuple(meta["calibration"])] + [g for g in CONTROLS if set(g) <= set(meta["train"])]
        if len(groups) != 3 or (fit["level_code"][fit["family"] == "rl"] == int(level)).any():
            raise ValueError("Invalid severity holdout")
        result["grouped"][level] = rotation(fit, groups, {"level_"+level:test}, base["grouped"][level], level)
    totals = {}
    for method in ("original", "gap", "majority", "combined"):
        ms = [v["evaluation"]["level_"+k]["methods"][method]["metrics"] for k,v in result["grouped"].items()]
        totals[method] = {field:sum(m[field] for m in ms) for field in ("tp", "tn", "fp", "fn", "false_alarm_bursts")}
    print(totals)
    result["pooled_grouped"] = totals
    record(WORK / "results.json", result)


if __name__ == "__main__":
    main()
