"""Test persistence of signed physical deviations before applying a detector."""
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.covariance import LedoitWolf

from dataset import select
from evaluation import cutoff, summarize
from improvement.signals import BASIC, THERMAL, Reference, causal, med_scale
from improvement.develop import DEV, LOW_FAMILIES, fold, PAIRS
from improvement.data import load, FROZEN
from prepare import write_json

COLUMNS = BASIC + THERMAL
SELECT = [COLUMNS.index(k) for k in ("PRC","FWC","FWE","kW","cw_rise","balance",
          "TRC_sub","TEA","TCA","T_suc","Tsh_dis","liquid_approach","subcool_effectiveness",
          "excess_subcooling","condenser_lmtd")]
MEMORY = (0.35,0.15)


def evidence(ref,d):
    _,z = ref.transform(d["x"])
    return np.clip(z[:,SELECT], -4, 4)


def features(z, d, alpha):
    sm = causal(d,z,alpha)
    return np.column_stack([sm, abs(sm), causal(d,abs(z),alpha)])


def fit_bank(tr):
    h = tr["y"]==0
    ref = Reference(True).fit(tr["x"][h])
    z = evidence(ref,tr)
    bank = {}
    for alpha in MEMORY:
        x = features(z,tr,alpha)
        # There are multiple timescales in these runs. Keep complete source sequences in every split.
        models = {
            "ridge":LogisticRegression(C=0.2,class_weight="balanced",max_iter=1000,random_state=42),
            "trees":ExtraTreesClassifier(n_estimators=160, min_samples_leaf=4, max_features=0.5,
                                          random_state=42,class_weight="balanced",n_jobs=1),
            "network":MLPClassifier(hidden_layer_sizes=(24,8), alpha=0.5,solver="lbfgs",max_iter=600,
                                    random_state=42),
        }
        for model in models.values():
            model.fit(x,tr["y"])
        # One healthy reference detector, with regularized correlations, for subtle unseen shifts.
        models["novelty"] = LedoitWolf().fit(x[h,:len(SELECT)])
        bank[alpha] = models
    return dict(ref=ref, bank=bank)


def predict(bank, d):
    z = evidence(bank["ref"],d)
    result = {}
    for alpha, models in bank["bank"].items():
        x = features(z,d,alpha)
        score = {k: model.predict_proba(x)[:,1] for k,model in models.items() if k!="novelty"}
        score["average"] = np.mean(list(score.values()),axis=0)
        score["novelty"] = models["novelty"].mahalanobis(x[:,:len(SELECT)])
        for name,s in score.items():
            result[f"smooth_{name}_{alpha}"] = s
    return result


def scores(tr, ca, ev):
    if set(tr["run"]) & (set(ca["run"]) | set(ev["run"])) or ca["y"].any():
        raise ValueError("Invalid development partition")
    bank = fit_bank(tr)
    cal = predict(bank, ca)
    out = {}
    for key,s in predict(bank,ev).items():
        th = cutoff(cal[key])
        r = summarize(ev,s,th)
        out[key] = {f:v["recall"] for f,v in r["by_fault"].items()}
        out[key].update(fpr=r["false_positive_rate"], threshold=th, false_alarms=r["false_alarms"])
    return bank,out


def main():
    if FROZEN.exists() or (DEV/"smooth.joblib").exists():
        raise FileExistsError("Existing results")
    tr, va = load("train"),load("validation")
    folds = [scores(*fold(tr,i))[1] for i in range(len(PAIRS))]
    bank, full = scores(tr,select(va,va["y"]==0),va)
    joblib.dump(bank, DEV/"smooth.joblib",compress=3)
    results = {}
    for k,r in full.items():
        avg = {t:float(np.mean([f[k][t] for f in folds])) for t in (*LOW_FAMILIES,"fpr")}
        results[k] = dict(internal=avg,validation=r,folds=[f[k] for f in folds])
        print(k,*["%.1f"%(100*z[t]) for z in (avg,r) for t in ("rl","ro","cf","fpr","fwc","fwe")])
    write_json(DEV/"smooth.json",results)


if __name__=="__main__":
    main()
