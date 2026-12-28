"""Repeat the new rule with the same three target runs excluded from every model fit."""
import numpy as np

from dataset import HERE,select
from diagnosis.recipe import starts
from early.guard import GuardedTrend,guarded
from early.trend import calibrate
from evaluation import cutoff
from leakage.signals import previous_score
from leakage.validate import CONTROLS,join
from prepare import write_json
from targeted.channels import load
from targeted.charge import fit_dev
from targeted.physics import summary


def run():
    pool=join([load(k) for k in ("train","validation","test","extra","stress")])
    trial=GuardedTrend()
    original=load("train")
    faults=set(original["run"][original["y"]==1])
    targets={"rl10","cf6","cf12"}
    result=[]
    for i,group in enumerate(CONTROLS):
        valid=set(CONTROLS[(i+1)%4])
        check=set(group)|targets
        fit=faults|(set(sum(CONTROLS,()))-valid-check)
        if fit&valid or fit&check or valid&check:
            raise ValueError("Invalid partition")
        tr,ca,ev=[select(pool,np.isin(pool["run"],list(k))) for k in (fit,valid,check)]
        if set(tr["run"])!=fit or set(ca["run"])!=valid or set(ev["run"])!=check or ca["y"].any():
            raise ValueError("Incomplete partition")
        model=fit_dev(tr,summary(tr["x"]))
        a,b=[previous_score(d,summary(d["x"]),model) for d in (ca,ev)]
        t=cutoff(a)
        cfg=trial.config.copy()
        cfg["limit"]=calibrate(a,t,starts(ca),cfg["reference"],cfg["span"])
        ref=model[0]["ref"]
        np.testing.assert_array_equal(a,guarded(ref,ca,a,t,cfg))
        s=guarded(ref,ev,b,t,cfg)
        np.testing.assert_array_equal(s[b>t],b[b>t])
        records={}
        for name in sorted(check):
            ix=ev["run"]==name
            records[str(name)]=dict(n=int(ix.sum()),base=int((b[ix]>t).sum()),guarded=int((s[ix]>t).sum()))
        print(i,records,flush=True)
        result.append(dict(train=sorted(fit),calibration=sorted(valid),controls=list(group),
                           threshold=t,limit=cfg["limit"],runs=records))
    write_json(HERE/"reports/early_rotations.json",result)


if __name__=="__main__":
    run()
