"""New whole-run calibration rotations. Their mild recordings are the same physical runs."""
import numpy as np
from dataset import select
from diagnosis.recipe import starts
from early.consistency import decisions
from early.controls import assemble,paired_scores,CONTROLS,join
from early.guard import GuardedTrend
from early.trend import calibrate
from evaluation import cutoff
from targeted.physics import Healthy,summary


def rotations(parts):
    pool=join([parts[k] for k in ("train","validation","test","extra","stress")])
    trial=GuardedTrend()
    train=parts["train"]
    faults=set(train["run"][train["y"]==1])
    targets={"rl10","cf6","cf12","normal b"}
    # All other ways to rotate the disjoint calibration and control triplets.
    for offset in (2,3):
        for i,group in enumerate(CONTROLS):
            valid=set(CONTROLS[(i+offset)%4])
            check=set(group)|targets
            fit=faults|(set(sum(CONTROLS,()))-valid-check)
            if fit&valid or fit&check or valid&check:
                raise ValueError("Overlapping experiments")
            tr,ca,ev=[select(pool,np.isin(pool["run"],list(k))) for k in (fit,valid,check)]
            if set(tr["run"])!=fit or set(ca["run"])!=valid or set(ev["run"])!=check or ca["y"].any():
                raise ValueError("Incomplete experiment")
            a,b=paired_scores(tr,ca,ev)
            t=cutoff(a)
            cfg=trial.config.copy()
            cfg["limit"]=calibrate(a,t,starts(ca),cfg["reference"],cfg["span"])
            h=tr["x"][tr["y"]==0]
            bank=dict(ref=Healthy().fit(summary(h)),center=np.median(h[:,:,7:9],axis=(0,1)))
            yield f"{i+1}-{(i+offset)%4+1}",ev,b,t,bank,cfg


if __name__=="__main__":
    for key,d,b,t,bank,cfg in rotations(assemble()):
        old,reasons=decisions(d,b,t,bank,cfg)
        m=reasons!=""
        print(key,int((m&(d["y"]==0)).sum()),"lost",
              np.unique(d["run"][m&(d["y"]==1)],return_counts=True),flush=True)
