"""Train and screen fault detectors without opening the comparison partitions."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

from dataset import select
from evaluation import cutoff, summarize
from improvement.develop import PAIRS, LOW
from prepare import write_json
from targeted.channels import load, ROOT, LOCK
from targeted.physics import Healthy, track, subset, summary

DEV=ROOT/"development"
FOCUS=("rl","cf")
RATES=(.12,.25,.45)
THERMAL=["LMTDc","subcool_eff","UA_balance","UA_water","TCA","TRC","PRC","TRC","subcool",
         "rise","tons_per_rise","kW_per_ton","discharge_sh","suction_sh","liquid_delta",
         "approach_minus_sc","conductance","sub_plus_dis","suction_delta","sub_minus_sh",
         "discharge_eff","cond_eff","TEA","FWC","FWE"]
SPECIAL={"rl":["subcool","suction_sh","discharge_sh","sub_minus_sh","sub_plus_dis","PRC","TCA","LMTDc",
               "subcool_eff","rise","tons_per_rise","kW_per_ton","cond_eff","suction_delta","UA_balance",
               "discharge_eff","conductance","TRC","T_dis","evap_eff","TEA"],
         "cf":["LMTDc","subcool_eff","UA_water","UA_balance","TCA","TRC","PRC","liquid_delta","liquid_inlet",
               "approach_minus_sc","cond_eff","discharge_eff","cond_rise","FWC","conductance","kW_per_ton"]}


def split_masks(d,i):
    ca=np.isin(d["run"],PAIRS[i])
    ev=np.isin(d["run"],[*PAIRS[(i+1)%len(PAIRS)],*LOW])
    tr=~(ca|ev)
    if not np.all(tr.astype(int)+ev+ca==1) or d["y"][ca].any():
        raise ValueError("Partition error")
    return tr,ca,ev


def get_features(d,z,stats,rate):
    smooth=track(d,np.column_stack([z,abs(z)]),stats["w"],rate)
    a,b=np.split(smooth,2,axis=1)
    return np.column_stack([a,abs(a),b]),a


def fit_one(train,stats,z,rate):
    x,a=get_features(train,z,stats,rate)
    h=train["y"]==0
    bank={}
    names=stats["names"]
    idx=[names.index(k) for k in dict.fromkeys(THERMAL)]+list(range(len(names),a.shape[1]))
    # Synthetic interpolation for learning nearer-to-normal fault boundaries. Only training
    # labels and the healthy center are used. No measured validation points are interpolated.
    center=np.median(x[h],axis=0)
    mixed=np.vstack([x,center+.45*(x[~h]-center)])
    y=np.r_[train["y"],np.ones((~h).sum(),dtype=int)]
    weights=np.r_[np.ones(len(h)),np.full((~h).sum(),.4)]
    bank["all"]=ExtraTreesClassifier(n_estimators=140,min_samples_leaf=4,max_features="sqrt",
              random_state=42,n_jobs=1,class_weight="balanced").fit(x,train["y"])
    bank["near"]=ExtraTreesClassifier(n_estimators=140,min_samples_leaf=4,max_features="sqrt",
              random_state=43,n_jobs=1,class_weight="balanced").fit(mixed,y,sample_weight=weights)
    bank["novel"]=(idx,LedoitWolf().fit(a[h][:,idx]))
    bank["special"]={}
    for family in FOCUS:
        sel=[names.index(k) for k in SPECIAL[family]]
        ids=np.array(sel+[len(names)+(0 if family=="rl" else 1),len(names)+(2 if family=="rl" else 3)])
        fault=train["family"]==family
        cat=h|fault
        # Binary specialists. A score is evidence of an abnormal window, not a diagnosis.
        m=LogisticRegression(C=.06,class_weight="balanced",max_iter=800,random_state=42)
        m.fit(a[cat][:,ids],fault[cat])
        tree=ExtraTreesClassifier(n_estimators=100,min_samples_leaf=5,max_features=.45,
                         random_state=44,n_jobs=1,class_weight="balanced")
        tree.fit(a[cat][:,ids],fault[cat])
        bank["special"][family]=(ids,m,tree)
    return bank


def candidates(d,stats,z,rate,bank):
    x,a=get_features(d,z,stats,rate)
    def proba(m,t):
        return m.predict_proba(t)[:,1]
    all_score=proba(bank["all"],x)
    near=proba(bank["near"],x)
    lin,trees=[],[]
    for ids,m,t in bank["special"].values():
        lin.append(proba(m,a[:,ids]))
        trees.append(proba(t,a[:,ids]))
    linear=np.maximum(*lin)
    tree=np.maximum(*trees)
    idx,cov=bank["novel"]
    norm=np.sqrt(cov.mahalanobis(a[:,idx])/len(idx))
    novelty=norm/(norm+1)
    physical=np.maximum(linear,tree)
    blend=(all_score+near)/2
    return {"all":all_score, "near":near, "special":.50*all_score+.50*tree,
            "linear":.6*blend+.4*linear,"hybrid":.55*blend+.25*tree+.2*linear,
            "novelty":novelty, "mixed":.6*blend+.4*novelty,
            "union":np.maximum(blend,.75*physical)}


def measure(d,s,threshold):
    r=summarize(d,s,threshold)
    return dict(**{k:v["recall"] for k,v in r["by_fault"].items()},
                fpr=r["false_positive_rate"], fp=r["fp"],threshold=threshold)


def develop(tr,ca,ev,ts,cs,es,save):
    if set(tr["run"]) & (set(ca["run"])|set(ev["run"])) or ca["y"].any():
        raise ValueError("Source overlap")
    ref=Healthy().fit(subset(ts,tr["y"]==0))
    ztr,zca,zev=[ref.transform(s) for s in (ts,cs,es)]
    out={}
    for rate in RATES:
        bank=fit_one(tr,ts,ztr,rate)
        if save:
            joblib.dump((ref,bank),DEV/f"local_{rate}.joblib",compress=3)
        cal=candidates(ca,cs,zca,rate,bank)
        test=candidates(ev,es,zev,rate,bank)
        for k,s in test.items():
            out[f"{k}:{rate}"]=measure(ev,s,cutoff(cal[k]))
    return out


def run():
    if LOCK.exists():
        raise FileExistsError("Do not reselect after scoring")
    tr,va=load("train"),load("validation")
    ts,vs=summary(tr["x"]),summary(va["x"])
    DEV.mkdir(parents=True,exist_ok=False)
    res=[]
    for i in range(4):
        idx=split_masks(tr,i)
        res.append(develop(*[select(tr,j) for j in idx],*[subset(ts,j) for j in idx],False))
        print("Cross-run development check",i+1,"complete",flush=True)
    h=va["y"]==0
    val=develop(tr,select(va,h),va,ts,subset(vs,h),vs,True)
    results={}
    for k,v in val.items():
        folds=[r[k] for r in res]
        cv={f:float(np.mean([q[f] for q in folds])) for f in ["rl","cf","ro","fwc","fwe","fpr"]}
        results[k]=dict(cv=cv,validation=v,folds=folds)
        print(k,*[round(100*a[n],1) for a in (cv,v) for n in ("rl","cf","ro","fpr")],
              "max",round(100*max(q["fpr"] for q in folds),1),flush=True)
    write_json(DEV/"local.json",results)


if __name__=="__main__":
    run()
