"""Exploratory second pass. Lock the combined model using development runs only."""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

from dataset import HERE, select
from evaluation import cutoff
from improvement.signals import Reference
from improvement.persistence import evidence,features
from targeted.channels import load, ROOT, LOCK
from targeted.score import Model, checked, read
from targeted import combined
from targeted.physics import track, summary, subset, continuous
from targeted.learn import measure, split_masks
from prepare import write_json,digest

DEST=HERE/"experiments"/"rp1043-charge-followup"
OLD=HERE/"experiments"/"rp1043-physics-v2"
CHARGE=["subcool","TCA","PRC","TRC","PRE","TEA","suction_sh","discharge_sh","suction_delta",
        "sub_minus_sh","sub_plus_dis","rise","tons_per_rise","kW_per_ton","LMTDc","cond_eff",
        "conductance","discharge_eff","UA_balance","subcool_eff","liquid_delta","T_dis",
        "T_suc","pressure_lift","relative_lift"]


def physics18(d):
    return {"x":d["x"][:,:,:18]}


def old_score(ref,tree,d):
    z=evidence(ref,physics18(d))
    return tree.predict_proba(features(z,d,.15))[:,1]


def smooth(values,d,alpha):
    out=np.zeros_like(values)
    links=continuous(d)
    for i,x in enumerate(values):
        previous=out[i-1] if i and links[i-1] else 0.
        out[i]=alpha*x+(1-alpha)*previous
    return out


def charge_features(d,stats,z):
    idx=[stats["names"].index(k) for k in CHARGE]
    u=z[:,idx]
    slow=track(d,u,stats["w"],.10)
    fast=track(d,u,stats["w"],.35)
    return np.column_stack([slow,fast,abs(slow),slow-fast])


def fit(tr,ts,ref):
    x=charge_features(tr,ts,ref.transform(ts))
    charge=tr["family"]=="rl"
    use=charge|(tr["y"]==0)
    tree=ExtraTreesClassifier(n_estimators=180,min_samples_leaf=6,max_features="sqrt",class_weight="balanced",
                              random_state=101,n_jobs=1).fit(x[use],charge[use])
    lin=LogisticRegression(C=.05,class_weight="balanced",max_iter=800).fit(x[use],charge[use])
    return tree,lin


def compute(d,stats,refs,bank,old,expert):
    z=refs["ref"].transform(stats)
    main=combined.candidates(bank,d,stats,z,combined.guard_scores(refs,d),.12)["complement"]
    prior=old_score(*old,d)
    f=charge_features(d,stats,z)
    charge=.75*expert[0].predict_proba(f)[:,1]+.25*expert[1].predict_proba(f)[:,1]
    return prior,main,charge


def combinations(d,p,m,c):
    # Each raw score receives one final calibration. The old detector can supply
    # corroborating evidence even when its score is individually below its old cutoff.
    result={}
    for alpha in (.25,.40,.65,1.):
        q=smooth(p,d,alpha)
        for name,s in {
            "balanced":.55*q+.45*m,
            "prior":.70*q+.30*m,
            "corroborate":np.maximum(m,.78*q),
            "charge":np.maximum(m,.55*q+.30*c+.15*m),
            "specialist":np.maximum(m,.60*c+.25*q+.15*m),
            "weighted":.50*m+.32*q+.18*c}.items():
            result[f"{name}:{alpha}"]=s
    return result


def get_base():
    cfg=checked()
    if cfg["choices"]["primary"]["name"]!="combined/complement:0.12":
        raise ValueError("Expected locked main model")
    primary=Model(cfg["choices"]["primary"])
    file=OLD/"development"/"smooth.joblib"
    if digest(file.read_bytes())!=read(OLD/"complete.json")[str(file.relative_to(OLD))]:
        raise ValueError("Changed prior model")
    v2=joblib.load(file)
    return primary.refs,primary.bank,(v2["ref"],v2["bank"][.15]["trees"])


def fit_dev(tr,ts):
    ref=Reference(True).fit(tr["x"][tr["y"]==0,:,:18])
    z=evidence(ref,physics18(tr))
    prior_tree=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=4,max_features=.5,
                        random_state=42,class_weight="balanced",n_jobs=1).fit(features(z,tr,.15),tr["y"])
    refs=combined.fit_ref(tr,ts)
    bank=combined.fit_special(tr,ts,refs["ref"].transform(ts),.12)
    return refs,bank,(ref,prior_tree)


def development(tr,ca,ev,ts,cs,es,save=False):
    if set(tr["run"]) & (set(ca["run"])|set(ev["run"])) or ca["y"].any():
        raise ValueError("Development overlap")
    source=get_base() if save else fit_dev(tr,ts)
    expert=fit(tr,ts,source[0]["ref"])
    if save:
        joblib.dump((*source,expert),DEST/"detector.joblib",compress=3)
    a=compute(ca,cs,*source,expert)
    b=compute(ev,es,*source,expert)
    if save:
        for folder,s in [(OLD,b[0]),(ROOT,b[1])]:
            with np.load(folder/"primary"/"validation_scores.npz",allow_pickle=False) as old:
                np.testing.assert_allclose(s,old["score"],atol=1e-13,rtol=1e-13)
    cal=combinations(ca,*a)
    return {k:measure(ev,v,cutoff(cal[k])) for k,v in combinations(ev,*b).items()}


def quality(f,v,folds):
    # Focus on undercharge. Guard fouling, other families and calibration over multiple runs.
    if (f["cf"]<.70 or v["cf"]<.95 or f["fpr"]>.020 or max(a["fpr"] for a in folds)>.04
        or min(f["fwc"],f["fwe"],v["fwc"],v["fwe"],v["nc"],v["ro"])<.95 or v["fp"]>4):
        return None
    return .55*f["rl"]+.25*v["rl"]+.15*f["cf"]+.05*v["cf"]-f["fpr"]


def run():
    tr,va=load("train"),load("validation")
    ts,vs=summary(tr["x"]),summary(va["x"])
    DEST.mkdir(exist_ok=False)
    folds=[]
    for i in range(4):
        idx=split_masks(tr,i)
        folds.append(development(*[select(tr,j) for j in idx],*[subset(ts,j) for j in idx]))
        print("Cross-run check",i+1,flush=True)
    h=va["y"]==0
    val=development(tr,select(va,h),va,ts,subset(vs,h),vs,True)
    results={}; ranks={}
    for k,r in val.items():
        parts=[f[k] for f in folds]
        avg={t:float(np.mean([f[t] for f in parts])) for t in ("rl","cf","ro","fwc","fwe","fpr")}
        rank=quality(avg,r,parts)
        results[k]=dict(cv=avg,validation=r,folds=parts,rank=rank)
        if rank is not None:
            ranks[k]=rank
        print(k,*[round(100*v[t],1) for v in (avg,r) for t in ("rl","cf","fpr")],rank,flush=True)
    write_json(DEST/"development.json",results)
    if not ranks:
        raise ValueError("No eligible charge-focused model")
    choice=max(ranks,key=ranks.get)
    files=[DEST/"development.json",DEST/"detector.joblib",Path(__file__),ROOT/"locked.json"]
    write_json(DEST/"locked.json",dict(choice=choice,threshold=val[choice]["threshold"],settings=len(results),
               eligible=len(ranks),hashes={p.relative_to(HERE).as_posix():digest(p.read_bytes()) for p in files}))
    print("Locked",choice,flush=True)


if __name__=="__main__":
    run()
