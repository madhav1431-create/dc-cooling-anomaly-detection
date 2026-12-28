"""Specialist scoring with a common alarm budget and a second model for established fault patterns."""
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from dataset import select
from evaluation import cutoff
from improvement.signals import Reference as EarlierReference, causal
from prepare import write_json
from targeted.channels import load, LOCK
from targeted.learn import DEV, split_masks, measure, SPECIAL, get_features
from targeted.physics import Healthy, subset, summary, track

MEMORY=(.12,.25)
CUES={
    "rl":["LMTDc","kW_per_ton","subcool","rise","discharge_sh","sub_plus_dis","sub_minus_sh",
          "tons_per_rise","UA_balance","cond_eff","discharge_eff","TCA","PRC","liquid_delta","TRC","T_suc"],
    "cf":["UA_balance","TCA","PRC","conductance","LMTDc","liquid_delta","liquid_inlet",
          "approach_minus_sc","subcool_eff","cond_eff","FWC","cond_rise","discharge_eff","kW_per_ton"]}


def original_features(ref,x):
    return ref.transform(x[:,:,:9])[0]


def fit_ref(tr,ts):
    healthy=tr["y"]==0
    ref=Healthy().fit(subset(ts,healthy))
    old=EarlierReference(False).fit(tr["x"][healthy,:,:9])
    guard=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=3,class_weight="balanced",
                  random_state=42,n_jobs=1).fit(original_features(old,tr["x"]),tr["y"])
    center=np.median(tr["x"][healthy,:,7:9],axis=(0,1))
    return dict(ref=ref,old=old,guard=guard,center=center)


def fit_special(tr,ts,z,rate):
    h=tr["y"]==0
    x,a=get_features(tr,z,ts,rate)
    target=np.isin(tr["family"],["rl","cf"])
    # Combine signatures for both charge and fouling with general fault evidence.
    gen=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=4,random_state=42,
               n_jobs=1,max_features="sqrt",class_weight="balanced").fit(x,tr["y"])
    items={}
    for family,columns in CUES.items():
        idx=[ts["names"].index(k) for k in columns]
        mask=tr["family"]==family
        cols=np.array(idx)
        u=a[:,cols]
        cov=LedoitWolf().fit(u[h])
        # Regularize precision to limit the influence of near duplicates among heat-transfer estimates.
        metric=np.linalg.inv(cov.covariance_+.15*np.eye(len(idx)))
        weights=[]
        for r in sorted(set(tr["run"][mask])):
            direction=np.median(u[tr["run"]==r],axis=0)-cov.location_
            vector=metric@direction
            weights.append(vector/np.maximum(1e-5,np.std(u[h]@vector)))
        tree=ExtraTreesClassifier(n_estimators=140,min_samples_leaf=4,max_features="sqrt",
                  random_state=42,n_jobs=1,class_weight="balanced").fit(u[h|mask],mask[h|mask])
        items[family]=(cols,cov.location_,np.stack(weights),tree)
    idx=[ts["names"].index(k) for k in dict.fromkeys(CUES["rl"]+CUES["cf"])]
    # A separate contrast between healthy readings and the two difficult families.
    use=h|target
    focus=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=6,max_features=.35,random_state=27,
                        n_jobs=1,class_weight="balanced").fit(a[use][:,idx],target[use])
    return dict(gen=gen,items=items,focus=focus,cols=idx)


def guard_scores(refs,d):
    score=refs["guard"].predict_proba(original_features(refs["old"],d["x"]))[:,1]
    flow=np.median(d["x"][:,:,7:9],axis=1)/refs["center"]
    # A ≥6% flow shortfall gives maximal evidence, well beyond variation in healthy development runs.
    flow_score=np.clip((1.-flow.min(axis=1)-.03)/.03,0,1)
    return causal(d,score,.15),flow_score


def candidates(trained,d,stats,z,guard,rate):
    x,a=get_features(d,z,stats,rate)
    ordinary=trained["gen"].predict_proba(x)[:,1]
    focus=trained["focus"].predict_proba(a[:,trained["cols"]])[:,1]
    directions=[]; trees=[]
    for cols,mu,basis,tree in trained["items"].values():
        u=a[:,cols]
        directions.append(np.max((u-mu)@basis.T,axis=1))
        trees.append(tree.predict_proba(u)[:,1])
    proj=np.maximum(*directions)
    # Smooth, saturating transform. Only the final combined score is calibrated.
    score=1/(1+np.exp(-np.clip(proj-2,-30,30)))
    specialist=np.maximum(*trees)
    old,flow=guard
    scores={"profile":.5*ordinary+.5*specialist,
            "matched":.35*ordinary+.4*specialist+.25*score,
            "focused":.45*ordinary+.55*focus,
            "complement":.4*old+.3*ordinary+.3*specialist,
            "parallel":np.maximum(.55*old+.45*ordinary,.65*specialist+.35*focus),
            "direction":np.maximum(.55*old+.45*ordinary,.5*score+.5*specialist),
            "thermal":.5*focus+.25*ordinary+.25*score,
            "original":old}
    return {k:np.maximum(v,flow) for k,v in scores.items()}


def check_one(tr,ca,ev,ts,cs,es,save):
    if set(tr["run"])&(set(ca["run"])|set(ev["run"])) or ca["y"].any():
        raise ValueError("Source overlap")
    refs=fit_ref(tr,ts)
    ztr,zca,zev=[refs["ref"].transform(s) for s in (ts,cs,es)]
    gc,ge=guard_scores(refs,ca),guard_scores(refs,ev)
    if save:
        joblib.dump(refs,DEV/"refs.joblib",compress=3)
    out={}
    for rate in MEMORY:
        model=fit_special(tr,ts,ztr,rate)
        if save:
            joblib.dump(model,DEV/f"combined_{rate}.joblib",compress=3)
        cal=candidates(model,ca,cs,zca,gc,rate)
        val=candidates(model,ev,es,zev,ge,rate)
        for k,s in val.items():
            if k=="original" and rate!=MEMORY[0]:
                continue
            out[f"{k}:{rate}"]=measure(ev,s,cutoff(cal[k]))
    return out


def run():
    if LOCK.exists() or (DEV/"refs.joblib").exists():
        raise FileExistsError("Existing experiment")
    tr,va=load("train"),load("validation")
    ts,vs=summary(tr["x"]),summary(va["x"])
    res=[]
    for i in range(4):
        idx=split_masks(tr,i)
        res.append(check_one(*[select(tr,j) for j in idx],*[subset(ts,j) for j in idx],False))
        print("Development fold",i+1,"complete",flush=True)
    h=va["y"]==0
    val=check_one(tr,select(va,h),va,ts,subset(vs,h),vs,True)
    results={}
    for k,v in val.items():
        folds=[r[k] for r in res]
        cv={f:float(np.mean([q[f] for q in folds])) for f in ["rl","cf","ro","fwc","fwe","fpr"]}
        results[k]=dict(cv=cv,validation=v,folds=folds)
        print(k,*[round(100*a[n],1) for a in (cv,v) for n in ("rl","cf","ro","fpr")],
              "max",round(100*max(q["fpr"] for q in folds),1),"NC",round(v["nc"]*100,1),flush=True)
    write_json(DEV/"combined.json",results)


if __name__=="__main__":
    run()
