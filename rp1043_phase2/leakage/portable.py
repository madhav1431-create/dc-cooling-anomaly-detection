"""A separate one-indicator test transferable between matched equipment operating points."""
import json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from dataset import HERE
from prepare import digest, write_json
from targeted.channels import load
from targeted.physics import summary
from evaluation import cutoff

ROOT = HERE / "experiments/rp1043-leakage"
LOCK = ROOT / "portable_lock.json"


def values(d):
    a = summary(d["x"])
    return a["c"], a["v"][:, a["names"].index("subcool")]


def freeze():
    if LOCK.exists() or (HERE / "reports/nist_results.json").exists():
        raise FileExistsError("Use the existing portable cut-off")
    ROOT.mkdir(exist_ok=True)
    tr, va = load("train"), load("validation")
    x, y = values(tr)
    h = tr["y"] == 0
    basis = PolynomialFeatures(3, include_bias=False)
    ref = Ridge(alpha=.05).fit(basis.fit_transform(x[h]), y[h])
    cx, cy = values(va)
    healthy = va["y"] == 0
    scores = ref.predict(basis.transform(cx[healthy])) - cy[healthy]
    value = cutoff(scores)
    assert value > 0 and len(scores) == 422
    write_json(LOCK, dict(rule="reference subcooling minus measured subcooling (degrees F) > threshold",
        threshold=value, healthy_calibration=int(len(scores)), alarms=int(sum(scores > value)),
        healthy_fit=int(h.sum()), coefficients=ref.coef_.tolist(), intercept=float(ref.intercept_),
        source_sha256=digest(__import__("pathlib").Path(__file__).read_bytes()),
        external="NISTIR 7350 Appendix D, UC against paired NF, each of 4 conditions per severity",
        external_reference="Condition-matched healthy measurement replaces the chiller reference regression.",
        interpretation="Sensitivity of a standalone subcooling rule only. No independent negatives or full-model test."))
    print("Locked portable rule at", value, "degrees F")


def evaluate():
    from pathlib import Path
    lock = json.loads(LOCK.read_bytes())
    if digest(Path(__file__).read_bytes()) != lock["source_sha256"]:
        raise ValueError("Rule has changed")
    out = ROOT / "portable_results.json"
    if out.exists():
        raise FileExistsError(out)
    raw = HERE / "reports/nist_results.json"
    pairs = json.loads(raw.read_bytes())["pairs"]
    if len(pairs) != 12 or {(p["condition"], p["undercharge_pct"]) for p in pairs} != {
            (c, lev) for c in (4, 5, 8, 9) for lev in (10, 20, 30)}:
        raise ValueError("Unexpected NIST pairs")
    results = {}
    for level in (10, 20, 30):
        drops = [p["healthy"]["subcooling_f"] - p["undercharge"]["subcooling_f"]
                 for p in pairs if p["undercharge_pct"] == level]
        assert np.isfinite(drops).all()
        results[str(level)] = dict(drops_f=drops, flagged=sum(x > lock["threshold"] for x in drops), n=len(drops))
    d = load("test")
    x, y = values(d)
    baseline = PolynomialFeatures(3, include_bias=False).fit_transform(x) @ lock["coefficients"] + lock["intercept"]
    flags = baseline - y > lock["threshold"]
    metrics = {key: dict(flagged=int(flags[d["family"] == key].sum()), n=int((d["family"] == key).sum()))
               for key in ("normal", "rl")}
    write_json(out, dict(nist=results, rp1043=metrics, threshold_f=lock["threshold"],
                         nist_report_hash=digest(raw.read_bytes()), lock_hash=digest(LOCK.read_bytes())))
    print(results, metrics)


if __name__ == "__main__":
    import sys
    {"freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
