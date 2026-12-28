"""Run selection on development runs only. Never opens the old test, extra or stress data."""
import json
from pathlib import Path

import joblib
import numpy as np

from dataset import select, HERE
from evaluation import cutoff, summarize
from prepare import write_json
from improvement.data import load, FROZEN
from improvement.signals import WEAK, causal, predict_all, train_models

DEV = FROZEN.parent / "development"
PAIRS = [("normal1","normal cf5"), ("normal2","normal r1"),
         ("normal cf","normal nc"), ("normal cf6","normal eo")]
LOW = ("rl20", "ro20", "cf20", "fwc20", "fwe20")
ALPHAS = (1.0,0.35,0.15)


def fold(d, i):
    cal, control = PAIRS[i], PAIRS[(i+1)%len(PAIRS)]
    test = np.isin(d["run"], (*LOW,*control))
    calibration = np.isin(d["run"],cal)
    train = ~(calibration | test)
    return select(d,train), select(d,calibration), select(d,test)


def variants(bundle,d):
    scores = predict_all(bundle,d["x"])
    return {f"{k}_{a}": causal(d, v, a) for k,v in scores.items() for a in ALPHAS}


def validation_checks(fitter, train, calibration, check):
    tr = set(train["run"])
    if tr & (set(calibration["run"])|set(check["run"])):
        raise ValueError("Overlap with model fit")
    if np.any(calibration["y"]):
        raise ValueError("Only healthy sequences can set the cutoff")
    model = fitter(train)
    cs, es = variants(model,calibration), variants(model,check)
    out = {}
    for key, value in es.items():
        th = cutoff(cs[key])
        results = summarize(check,value,th)
        out[key] = {f:float(v["recall"]) for f,v in results["by_fault"].items()}
        out[key].update(fpr=results["false_positive_rate"], threshold=th,
                        false_alarms=results["false_alarms"])
    return model,out


def train_all():
    if FROZEN.exists():
        raise FileExistsError("Study already frozen")
    train, val = load("train"), load("validation")
    DEV.mkdir(exist_ok=False,parents=True)
    results = {}
    for expanded in (False,True):
        label = "thermal" if expanded else "nine"
        def fit(d):
            return train_models(d, expanded)
        folds = []
        for i in range(len(PAIRS)):
            print("Blocked training check",label,i+1,flush=True)
            _, record = validation_checks(fit,*fold(train,i))
            folds.append(record)
        model, rec = validation_checks(fit, train, select(val,val["y"]==0), val)
        joblib.dump(model,DEV / (label+".joblib"), compress=3)
        for k,r in rec.items():
            avg = {t: float(np.mean([f[k][t] for f in folds]))
                   for t in (*LOW_FAMILIES,"fpr")}
            results[label+"_"+k] = dict(internal=avg, validation=r, folds=[f[k] for f in folds])
        write_json(DEV/"candidates.json",results)
    for k,r in results.items():
        f,v = r["internal"],r["validation"]
        print(k,*["%.1f"%(100*z[t]) for z in (f,v) for t in ("rl","ro","cf","fpr")])
    print("Development comparison complete.",flush=True)


LOW_FAMILIES = (*WEAK,"fwc","fwe")
if __name__ == "__main__":
    train_all()
