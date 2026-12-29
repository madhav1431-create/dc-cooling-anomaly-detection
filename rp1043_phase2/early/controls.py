"""Reconstruct paired primary scores with identical model fits and whole-run splits."""
import json
import numpy as np

from dataset import HERE,select
from diagnosis.recipe import starts
from early.evaluate import stored,REPORT
from early.guard import GuardedTrend,guarded
from early.trend import calibrate
from evaluation import cutoff
from leakage.signals import previous_score
from leakage.validate import CONTROLS,join,OUT
from prepare import digest
from targeted.channels import load
from targeted.charge import fit_dev,DEST
from targeted.confirm import Followup
from targeted.physics import Healthy,summary


def read(path):
    return json.loads(path.read_bytes())


def assemble():
    return {k:load(k) for k in ("train","validation","test","extra","stress")}


def fixed(parts):
    main=Followup()
    trial=GuardedTrend()
    for k in ("validation","test","extra","stress"):
        d=parts[k]
        base=stored(DEST/"final",k,d)
        yield k,d,base,main.threshold,main.estimators[0],trial.config


def refits(parts,design):
    """The two legacy studies keep their own exact training and calibration orders."""
    pool=join([parts[k] for k in ("train","validation","test","extra","stress")])
    trial=GuardedTrend()
    if design=="charge":
        specs=read(OUT/"results.json")["grouped"]
    elif design=="rotation":
        specs={str(i+1):r for i,r in enumerate(read(REPORT/"early_rotations.json"))}
    else:
        raise ValueError("Unknown refit design")
    for key,r in specs.items():
        check=r["test"] if design=="charge" else list(r["runs"])
        groups=[r["train"],r["calibration"],check]
        if len(set().union(*groups))!=sum(map(len,groups)):
            raise ValueError("Overlapping experiments")
        tr,ca,ev=[select(pool,np.isin(pool["run"],g)) for g in groups]
        for batch,names in zip((tr,ca,ev),groups,strict=True):
            if set(batch["run"])!=set(names):
                raise ValueError("Missing recordings")
        if ca["y"].any():
            raise ValueError("Calibrate only on healthy runs")
        if design=="charge":
            folder=OUT/("level_"+key)
            a,b=stored(folder,"old_cal",ca),stored(folder,"old",ev)
            t=r["previous_threshold"]
        else:
            a,b=paired_scores(tr,ca,ev)
            t=r["threshold"]
        np.testing.assert_allclose(cutoff(a),t,rtol=0,atol=1.e-12)
        cfg=trial.config.copy()
        cfg["limit"]=calibrate(a,t,starts(ca),cfg["reference"],cfg["span"])
        healthy=tr["x"][tr["y"]==0]
        bank=dict(ref=Healthy().fit(summary(healthy)),center=np.median(healthy[:,:,7:9],axis=(0,1)))
        np.testing.assert_array_equal(a,guarded(bank["ref"],ca,a,t,cfg))
        yield key,ev,b,t,bank,cfg


def paired_scores(tr,ca,ev):
    """Memoize deterministic refits locally by the actual input bytes and source code."""
    names=["targeted/charge.py","targeted/combined.py","targeted/physics.py","leakage/signals.py",
           "improvement/signals.py","targeted/learn.py","improvement/persistence.py"]
    ids=[digest((HERE/k).read_bytes()) for k in names]
    for d in (tr,ca,ev):
        ids.extend(digest(d[k].tobytes()) for k in ("run","x","time_s","row","segment","y","family"))
    cache=HERE/".local"/"false-alarm-refits"/(digest("".join(ids).encode())+".npz")
    if not cache.is_file():
        model=fit_dev(tr,summary(tr["x"]))
        a,b=[previous_score(d,summary(d["x"]),model) for d in (ca,ev)]
        cache.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(cache,a=a,b=b)
    with np.load(cache,allow_pickle=False) as f:
        return f["a"],f["b"]


if __name__=="__main__":
    parts=assemble()
    for name,stream in (("fixed",fixed(parts)),("charge",refits(parts,"charge")),("rotation",refits(parts,"rotation"))):
        for k,d,b,t,bank,cfg in stream:
            prev=guarded(bank["ref"],d,b,t,cfg)
            print(name,k,int((prev[d["y"]==0]>t).sum()),int((prev[d["y"]==1]>t).sum()),flush=True)
