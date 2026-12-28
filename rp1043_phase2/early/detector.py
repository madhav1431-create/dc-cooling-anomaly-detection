"""Causal primary warning candidates. Class scores and run labels are never used at inference."""
import json
import joblib
import numpy as np
from sklearn.covariance import LedoitWolf

from dataset import HERE
from diagnosis.recipe import starts
from prepare import digest
from targeted.physics import Healthy, summary, subset

OUT=HERE/"experiments"/"rp1043-early-v1"
FIELDS=("LMTDc","subcool_eff","subcool","TCA","UA_balance","liquid_delta","PRC",
        "kW_per_ton","rise","discharge_sh","suction_sh","T_dis","TEA","suction_delta",
        "cond_rise","discharge_eff","pressure_lift","approach_minus_sc")
# Avoid short-circuiting the existing strong-warning confirmation rule.
CEILING=.79


def smooth(z,reset,w,rate):
    """Propagate only the previous state. Neutral initial state protects against startup spikes."""
    state=np.zeros_like(z,dtype=float)
    for i,point in enumerate(z):
        prev=0. if reset[i] else state[i-1]
        state[i]=prev+rate*w[i]*(point-prev)
    return state


def features(ref,d):
    a=summary(d["x"])
    z=ref.transform(a)[:,[a["names"].index(c) for c in FIELDS]]
    return z,starts(d),a["w"]


def fit_reference(tr):
    h=tr["y"]==0
    ref=Healthy().fit(summary(tr["x"][h]))
    z,_,w=features(ref,{k:v[h] for k,v in tr.items()})
    # PCA residual space of typical healthy deviations under comparable loads.
    cov=LedoitWolf().fit(z[w>.50].clip(-3.,3.))
    vals,vec=np.linalg.eigh(cov.covariance_)
    n=max(1,int(np.sum(np.cumsum(vals)<=.15*vals.sum())))
    return dict(ref=ref,mean=cov.location_,low=vec[:,:n],
                whitening=vec/np.sqrt(vals+.08),rank=n)


def signals(bank,d):
    z,reset,w=features(bank["ref"],d)
    x=(z-bank["mean"]).clip(-3.5,3.5)
    out={}
    for alpha in (.08,.20):
        u=smooth(x,reset,w,alpha)
        # Pair condenser heat transfer and charge measurements without requiring
        # one fixed direction of the subcooling response at every severity.
        lm,sc_eff,sc,approach,ua,delta,prc,work,rise,sd,ss,dis,ea,suct,cr,eff,lift,contrast=u.T
        fouling=(lm+approach-ua+delta-sc_eff+contrast)/6
        shortage=-(lm+rise+work+dis+prc+sd-ss)/7
        changes=np.linalg.norm(u@bank["low"],axis=1)
        mahal=np.linalg.norm(u@bank["whitening"],axis=1)
        amount=smooth(np.linalg.norm(x@bank["low"],axis=1),reset,w,alpha)
        paired=np.maximum(fouling,shortage)
        for key,value in {"contrast":paired,"residual":changes,"whitened":mahal,
                          "variation":amount,"paired":paired+.25*changes}.items():
            if not np.isfinite(value).all():
                raise ValueError("Non-finite residual signal")
            out[f"{key}/{alpha}"]=value
    return out


def support(old,threshold,signal,limit,mix):
    """An extra primary warning requires calibrated, persistent evidence."""
    center,high=limit
    evidence=np.maximum(0.,signal-center)/max(high-center,1.e-8)
    score=threshold*evidence
    return np.minimum(CEILING,old*mix+(1.-mix)*score)


def sustain(old,threshold,reset,lower,span):
    """Continue a repeated warning briefly when its score is still elevated."""
    if not lower:
        return old.copy()
    value=old.copy()
    consecutive=remaining=0
    for i,s in enumerate(old):
        if reset[i]:
            consecutive=remaining=0
        if s>threshold:
            consecutive+=1
            if consecutive>=2:
                remaining=span
        else:
            consecutive=0
            if s<=threshold*lower:
                remaining=0
            if remaining:
                value[i]=min(CEILING,threshold+.5*(s-threshold*lower))
                remaining-=1
    return value


def apply(old,threshold,reset,evidence,config):
    if not 0.<threshold<CEILING:
        raise ValueError("Unexpected alarm threshold")
    old=np.asarray(old,dtype=float)
    if old.shape!=reset.shape or not np.isfinite(old).all() or (old<0).any() or (old>1).any():
        raise ValueError("Invalid primary detector scores")
    boost=np.zeros_like(old)
    if config["feature"]!="none":
        boost=support(old,threshold,evidence[config["feature"]],config["limit"],config["mix"])
    memory=sustain(old,threshold,reset,config["lower"],config["span"])
    new=np.maximum(memory,boost)
    # Preserve all old scores except at added warnings, including the original bypass conditions.
    use=(old<=threshold)&(new>threshold)
    return np.where(use,new,old)


class EarlyDetector:
    """Batch or prefix scoring for the optional early-warning comparison."""
    def __init__(self,folder=OUT):
        self.settings=json.loads((folder/"locked.json").read_bytes())
        for root,entries in ((HERE,self.settings["source"]),(folder,self.settings["files"])):
            for name,sha in entries.items():
                if digest((root/name).read_bytes())!=sha:
                    raise ValueError("Changed early-warning dependency "+name)
        self.threshold=self.settings["threshold"]
        self.bank=joblib.load(folder/"reference.joblib")

    def extend(self,d,base_scores,threshold):
        if threshold!=self.threshold:
            raise ValueError("Baseline cutoff mismatch")
        x={k:d[k] for k in ("x","row","run","segment","time_s")}
        return apply(base_scores,threshold,starts(x),signals(self.bank,x),self.settings["config"])

    def scores(self,d):
        from targeted.confirm import Followup
        base=Followup()
        return self.extend(d,base.scores(d),base.threshold)
