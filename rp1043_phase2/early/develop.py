"""Preselect the optional primary detector on development recordings only."""
from pathlib import Path
import argparse
import joblib
import numpy as np

from dataset import HERE
from diagnosis.recipe import starts
from evaluation import cutoff
from prepare import digest,write_json
from targeted.charge import DEST
from early.cache import baseline,folds
from early.detector import OUT,fit_reference,signals,apply


def variants(cal):
    for feature in ("none",*cal):
        limit=[] if feature=="none" else [float(np.median(cal[feature])),float(np.max(cal[feature]))]
        for mix in ((0.,) if feature=="none" else (.35,.65)):
            for lower,span in ((0.,0),(.8,3),(.65,6),(.5,10)):
                key=f"{feature}:{mix}:{lower}:{span}"
                yield key,dict(feature=feature,mix=mix,limit=limit,lower=lower,span=span)


def measure(d,s,t):
    a=s>t
    return {c:float(a[d["family"]==c].mean()) for c in ("rl","cf","normal")}


def screen(ca,ev,a,b,bank):
    threshold=cutoff(a)
    x=signals(bank,ca)
    y=signals(bank,ev)
    reset,dev=starts(ev),starts(ca)
    ranking={}
    for k,cfg in variants(x):
        adj=apply(a,threshold,dev,x,cfg)
        if np.sum(adj>threshold)>int(len(a)*.01):
            continue
        trial=apply(b,threshold,reset,y,cfg)
        ranking[k]=dict(metrics=measure(ev,trial,threshold),config=cfg)
    return ranking


def run(dest):
    if dest.exists():
        raise FileExistsError(dest)
    rows={}
    for key,tr,ca,ev in folds():
        a,b=baseline(key,tr,ca,ev)
        bank=fit_reference(tr)
        rows[key]=screen(ca,ev,a,b,bank)
        print(key,len(rows[key]),"passing calibration",flush=True)
    overlap=set.intersection(*(set(r) for r in rows.values()))
    eligible={}
    for name in sorted(overlap):
        f=[rows[str(i)][name]["metrics"] for i in range(4)]
        val=rows["validation"][name]["metrics"]
        fp=[m["normal"] for m in f]
        if np.mean(fp)>.02 or max(fp)>.04 or val["normal"]>.01:
            continue
        base={k:float(np.mean([m[k] for m in f])) for k in ("rl","cf","normal")}
        score=.45*(base["rl"]+base["cf"])+.05*(val["rl"]+val["cf"])-1.5*base["normal"]
        eligible[name]=dict(score=score,dev=base,validation=val)
    choice=max(eligible,key=lambda k:eligible[k]["score"])
    for k in sorted(eligible,key=lambda k:-eligible[k]["score"])[:8]:
        print(k,eligible[k]["dev"],flush=True)
    print("Winner",choice,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    write_json(dest/"selection.json",dict(rows=rows,eligible=eligible))
    joblib.dump(bank,dest/"reference.joblib",compress=3)
    deps=[HERE/p for p in ("early/detector.py","early/develop.py","early/cache.py","targeted/physics.py",
                           "diagnosis/recipe.py","protocol.json")]+[DEST/"locked.json"]
    write_json(dest/"locked.json",dict(choice=choice,config=rows["validation"][choice]["config"],
              threshold=cutoff(a),eligible=len(eligible),rank=bank["rank"],metrics=eligible[choice],
              source={p.relative_to(HERE).as_posix():digest(p.read_bytes()) for p in deps},
              files={name:digest((dest/name).read_bytes()) for name in ("selection.json","reference.joblib")}))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=OUT)
    run(ap.parse_args().output)
