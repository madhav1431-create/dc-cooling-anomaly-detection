"""Second, exploratory experiment. Use pressure-conditioned temperature departures."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from dataset import HERE, select
from evaluation import cutoff
from prepare import digest, write_json
from targeted.channels import load, FIELDS
from targeted.physics import summary, subset, continuous
from targeted.charge import get_base, fit_dev, DEST
from targeted.learn import split_masks
from leakage.develop import grade, rank, CHALLENGE
from leakage.portable import ROOT
from leakage.signals import previous_score

DIR = ROOT / "pressure"
LOCK = DIR / "locked.json"


def arrays(d, stats):
    (ei, eo, ci, co, pe, pc, power, fc, fe, sc, ea, ca, te, tc, ss, sd, ts, td,
     wei, weo, wci, wco, amps) = d["x"].astype(float).transpose(2, 0, 1)
    med = lambda v: np.median(v, axis=1)
    conditions = np.column_stack([stats["c"], med(pc), med(co-ci)])
    # No use of numeric run ID, date, fault, set point or status as predictive features.
    outputs = np.column_stack([med(y) for y in (tc-sc, sc, td, td-ts, sd, sd-ss, sc+sd-ss, ss, td-co)])
    return conditions, outputs


def fit(d, s):
    x, y = arrays(d, s)
    h = d["y"] == 0
    result = {}
    for n in (4, 5):
        scaler = StandardScaler().fit(x[h, :n])
        poly = PolynomialFeatures(2, include_bias=False)
        u = poly.fit_transform(scaler.transform(x[h, :n]))
        w = s["w"][h]
        model = Ridge(alpha=.1).fit(u, y[h], sample_weight=w)
        err = model.predict(u) - y[h]
        loc = np.median(err, axis=0)
        scale = np.maximum(.001, np.median(abs(err-loc), axis=0)*1.4826)
        result[n] = scaler, poly, model, loc, scale
    return result


def indicators(ref, d, s):
    x, y = arrays(d, s)
    links = continuous(d)
    outputs = {}
    for n, (scaler, poly, reg, loc, scale) in ref.items():
        expected = reg.predict(poly.transform(scaler.transform(x[:, :n])))
        z = ((expected - y - loc)/scale).clip(-3, 3)
        liquid, sc, discharge, rise, dis_sh, net, joint, suction, hot = z.T
        # A liquid-line anomaly may reverse with charge severity in the RP-1043 training runs.
        series = {
            "superheat": net,
            "coupled": .50*net + .25*joint + .25*rise,
            "compressor": (discharge + hot + dis_sh + net)/4,
            "liquid": -liquid,
            "deviation": .5*net + .25*rise + .25*(abs(liquid)-.7),
            "contrast": .5*net + .25*joint - .25*suction,
        }
        u = np.column_stack(list(series.values()))
        for rate in (.06, .15, .30):
            state = np.zeros_like(u)
            for i in range(len(u)):
                old = 0. if not i or not links[i-1] else state[i-1]
                state[i] = old + rate * s["w"][i] * (u[i]-old)
            for j, key in enumerate(series):
                outputs[f"{n}/{key}/{rate}"] = state[:, j]
    return outputs


def limits(old, evidence, mode):
    """Reserve the whole previous alarm budget. Require stronger independent evidence for extras."""
    base = cutoff(old)
    med = float(np.median(evidence))
    high = max(1e-6, float(max(evidence))-med)
    return dict(threshold=base, center=med, high=high, mixing=mode)


def combine(old, evidence, params):
    t = params["threshold"]
    a = params["mixing"]
    # Combined score is at most t whenever old <= t and the new signal <= its calibration maximum.
    z = (evidence-params["center"])/params["high"]
    return np.maximum(old, a*old + (1.-a)*t*z)


def fold(tr, ca, ev, ts, cs, es, save=False):
    if set(tr["run"]) & (set(ca["run"]) | set(ev["run"])) or ca["y"].any():
        raise ValueError("Training overlap or fault during calibration")
    ref = fit(tr, ts)
    base = get_base() if save else fit_dev(tr, ts)
    bc = previous_score(ca, cs, base)
    be = previous_score(ev, es, base)
    if save:
        joblib.dump(ref, DIR / "reference.joblib", compress=3)
        with np.load(DEST / "final/validation_scores.npz") as old:
            np.testing.assert_allclose(old["score"], be, atol=1e-12, rtol=1e-12)
    c, e = indicators(ref, ca, cs), indicators(ref, ev, es)
    output = {"previous": grade(ev, be, cutoff(bc))}
    for key in c:
        for weight in (0., .5):
            params = limits(bc, c[key], weight)
            name = f"{key}/{weight}"
            new = combine(be, e[key], params)
            np.testing.assert_array_equal(combine(bc, c[key], params) > params["threshold"], bc > params["threshold"])
            output[name] = dict(grade(ev, new, params["threshold"]), params=params)
    return output


def develop():
    DIR.mkdir(exist_ok=False, parents=True)
    tr, va = load("train"), load("validation")
    ts, vs = summary(tr["x"]), summary(va["x"])
    checks = []
    for i in range(4):
        masks = split_masks(tr, i)
        checks.append(fold(*[select(tr, m) for m in masks], *[subset(ts, m) for m in masks]))
        print("Rotation", i+1, flush=True)
    h = va["y"] == 0
    val = fold(tr, select(va, h), va, ts, subset(vs, h), vs, True)
    before = {"cf": np.mean([r["previous"]["cf"] for r in checks])}
    dev = {}
    for name, v in val.items():
        rows = [r[name] for r in checks]
        avg = {k: float(np.mean([f[k] for f in rows])) for k in rows[0] if k != "params"}
        dev[name] = dict(cv=avg, validation=v, folds=rows, rank=rank(rows, v, before))
    write_json(DIR / "development.json", dev)
    ranks = {k: r["rank"] for k, r in dev.items() if k != "previous" and r["rank"] is not None}
    if not ranks:
        raise ValueError("No candidate passed the safeguards")
    selected = max(ranks, key=ranks.get)
    for k in ["previous", *sorted(ranks, key=ranks.get, reverse=True)[:4]]:
        print(k, {key: round(dev[k]["cv"][key], 4) for key in ("rl","normal","first")}, dev[k]["rank"])
    files = [DIR / "development.json", DIR / "reference.joblib", Path(__file__), HERE / "leakage/develop.py",
             HERE / "leakage/signals.py", HERE / "leakage/validate.py", ROOT / "detector/locked.json", DEST / "locked.json", DEST / "detector.joblib"]
    write_json(LOCK, dict(choice=selected, calibration=val[selected]["params"], columns=FIELDS,
                   challenge=CHALLENGE, held_levels=[10,20,30,40], candidates=len(dev)-1, eligible=len(ranks),
                   purpose="exploratory pressure-conditioned comparison after previous benchmark",
                   hashes={p.relative_to(HERE).as_posix(): digest(p.read_bytes()) for p in files}))
    print("Selected", selected, len(ranks), "eligible")


if __name__ == "__main__":
    develop()
