"""Final sensitivity check with new combinations of healthy recordings.
This is a different partition of one machine. It cannot create new target recordings.
"""
import numpy as np

from dataset import select
from diagnosis.recipe import starts
from early.controls import assemble,paired_scores,CONTROLS,join
from early.consistency import decisions
from early.guard import GuardedTrend
from early.trend import calibrate
from evaluation import cutoff
from targeted.physics import Healthy,summary


def mixed(parts,*,pairs=False):
    train=parts["train"]
    pool=join([parts[k] for k in ("train","validation","test","extra","stress")])
    # Use the study's seed, mix the earlier triplets once and rotate through all 12 controls.
    groups=np.random.default_rng(42).permutation(sum(CONTROLS,())).reshape(4,3)
    if pairs:
        # Six runs of the study's 8 healthy training / 2 calibration / 2 test protocol.
        groups=np.random.default_rng(2026).permutation(sum(CONTROLS,())).reshape(6,2)
    targets={"rl10","cf6","cf12","normal b"}
    faults=set(train["run"][train["y"]==1])
    for i,group in enumerate(groups):
        valid=set(groups[(i+1)%len(groups)])
        check=set(group)|targets
        fit=faults|(set(sum(CONTROLS,()))-valid-check)
        if fit&valid or fit&check or valid&check:
            raise ValueError("Whole-run split failed")
        tr,ca,ev=[select(pool,np.isin(pool["run"],list(k))) for k in (fit,valid,check)]
        if set(tr["run"])!=fit or set(ca["run"])!=valid or set(ev["run"])!=check or ca["y"].any():
            raise ValueError("Incomplete experiment")
        a,b=paired_scores(tr,ca,ev)
        t=cutoff(a)
        cfg=GuardedTrend().config.copy()
        cfg["limit"]=calibrate(a,t,starts(ca),cfg["reference"],cfg["span"])
        h=tr["x"][tr["y"]==0]
        bank=dict(ref=Healthy().fit(summary(h)),center=np.median(h[:,:,7:9],axis=(0,1)))
        yield str(i+1),ev,b,t,bank,cfg


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs",action="store_true")
    for key,d,b,t,bank,cfg in mixed(assemble(),pairs=parser.parse_args().pairs):
        old,why=decisions(d,b,t,bank,cfg)
        h=d["y"]==0
        print(key,"false",int(((old>t)&h).sum()),"filtered",int(((why!="")&h).sum()),
              "fault windows lost",np.unique(d["run"][(why!="")&~h],return_counts=True),flush=True)
