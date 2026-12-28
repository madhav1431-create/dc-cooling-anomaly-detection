"""Replay the locked primary alternatives, then repeat the four original whole-run stress tests."""
import csv
import json

import numpy as np

from alarms.notifications import GapPolicy
from dataset import HERE,select
from diagnosis.recipe import CLASSES,status,starts
from early.detector import EarlyDetector
from early.guard import GuardedTrend,guarded
from targeted.physics import Healthy,summary
from targeted.confirm import Followup
from early.trend import FOLDER,Trend,calibrate,extend
from evaluation import cutoff
from leakage.validate import OUT as PRIOR,join
from prepare import digest,write_json
from targeted.channels import load
from targeted.charge import DEST

REPORT=HERE/"reports"
VIEW=HERE/"dashboard"/"viewer"/"dist"/"runs.json"


def stored(folder,name,d):
    with np.load(folder/(name+"_scores.npz"),allow_pickle=False) as f:
        for key in ("run","row","segment","y","family","level_code"):
            np.testing.assert_array_equal(d[key],f[key])
        return f["score"]


def grouped(data,trial):
    pool=join([data[k] for k in ("train","validation","test","stress")])
    ref=json.loads((PRIOR/"results.json").read_bytes())["grouped"]
    results={}
    healthy=set()
    for key,rec in ref.items():
        groups=[set(rec[k]) for k in ("train","calibration","test")]
        if sum(map(len,groups))!=len(set.union(*groups)):
            raise ValueError("Overlapping refit runs")
        ca,ev=[select(pool,np.isin(pool["run"],list(g))) for g in groups[1:]]
        path=PRIOR/("level_"+key)
        a,b=stored(path,"old_cal",ca),stored(path,"old",ev)
        t=cutoff(a)
        if ca["y"].any() or t!=rec["previous_threshold"]:
            raise ValueError("Inconsistent calibration")
        cfg=trial.config.copy()
        cfg["limit"]=calibrate(a,t,starts(ca),cfg["reference"],cfg["span"])
        np.testing.assert_array_equal(a,extend(a,t,starts(ca),cfg))
        new=extend(b,t,starts(ev),cfg)
        h=np.isin(pool["run"],list(groups[0]))&(pool["y"]==0)
        refit=Healthy().fit(summary(pool["x"][h]))
        gated=guarded(refit,ev,b,t,cfg)
        by_run={}
        for name in np.unique(ev["run"]):
            ix=ev["run"]==name
            ok=bool((ev["y"][ix]==0).all())
            if ok:
                if name in healthy:
                    raise ValueError("Repeated control")
                healthy.add(name)
            by_run[str(name)]=dict(healthy=ok,n=int(ix.sum()),base=int((b[ix]>t).sum()),
                                  trend=int((new[ix]>t).sum()),guarded=int((gated[ix]>t).sum()))
        results[key]=dict(limit=cfg["limit"],threshold=t,runs=by_run)
    if len(healthy)!=12:
        raise ValueError("Missing controls")
    controls=[x for g in results.values() for x in g["runs"].values() if x["healthy"]]
    return dict(groups=results,controls={k:sum(x[k] for x in controls) for k in ("n","base","trend","guarded")})


def replay(d,s,t,data):
    policy=GapPolicy(t,data["healthy_max"],data["flow_center"])
    out=[]
    for i,score in enumerate(s):
        event=policy.update(score,d["x"][i],d["time_s"][i],d["run"][i],int(d["row"][i]),int(d["segment"][i]))
        out.append(event)
    return out


def metrics(events,probs,target):
    warnings=np.array([e.original.warning for e in events])
    confirmed=np.array([e.gap_confirmed for e in events])
    reset=np.array([e.first_after_reset for e in events])
    named=np.array([status(p,w,c)=="identified" for p,w,c in zip(probs,warnings,confirmed,strict=True)])
    correct=named&(probs.argmax(axis=1)==target)
    episodes=warnings & (reset|~np.r_[False,warnings[:-1]])
    return dict(primary=int(warnings.sum()),first=int(np.flatnonzero(warnings)[0]+1) if warnings.any() else None,
                episodes=int(episodes.sum()),confirmed=int(confirmed.sum()),correct=int(correct.sum()),
                wrong=int((named & ~correct).sum()),uncertain=int((confirmed & ~named).sum()))


def compare(data,batches,model,first):
    rows={}
    t=model.threshold
    if t!=data["threshold"]:
        raise ValueError("Replay threshold mismatch")
    guard=GuardedTrend()
    ref=Followup().estimators[0]["ref"]
    for part in ("validation","test","extra","stress"):
        d=batches[part]
        a=stored(DEST/"final",part,d)
        b=model.extend(d,a,t)
        gated=guard.extend(d,a,t,ref)
        cov=first.extend(d,a,t)
        np.testing.assert_array_equal(a[a>t],b[a>t])
        old,new,safe=[replay(d,v,t,data) for v in (a,b,gated)]
        for r in (r for r in data["runs"] if r["split"]==part):
            name=r["id"]
            idx=np.flatnonzero(d["run"]==name)
            before=[old[i] for i in idx]
            after=[new[i] for i in idx]
            windows=r["windows"]
            p=np.array([w["alternatives"]["combined"]["scores"] for w in windows])
            j=CLASSES.index(str(d["family"][idx[0]]))
            add=[]
            keep=[]
            for w,e,f,i in zip(windows,before,after,idx,strict=True):
                if (w["score"]!=a[i] or w["restart"]!=e.first_after_reset or w["warning"]!=e.original.warning
                        or w["confirmed"]!=e.gap_confirmed or w["changing"]!=f.original.changing
                        or w["bypass"]!=f.original.bypass or (e.gap_confirmed and not f.gap_confirmed)):
                    raise ValueError("Unexpected replay difference "+name)
                pred=w["alternatives"]["combined"]
                if status(np.asarray(pred["scores"]),w["warning"],w["confirmed"])!=pred["status"]:
                    raise ValueError("Stale classification replay")
                if f.original.warning and not e.original.warning:
                    add.append(w["index"])
                    if safe[i].original.warning:
                        keep.append(w["index"])
                if safe[i].original.bypass!=w["bypass"] or (e.gap_confirmed and not safe[i].gap_confirmed):
                    raise ValueError("Unexpected guarded confirmation")
            rows[name]=dict(split=part,n=len(windows),healthy=j==0,base=metrics(before,p,j),
                            trend=metrics(after,p,j),guarded=metrics([safe[i] for i in idx],p,j),guarded_added=keep,covariance=int((cov[idx]>t).sum()),added=add)
    if len(rows)!=len(data["runs"]) or sum(r["n"] for r in rows.values())!=4012:
        raise ValueError("Run count changed")
    return rows


def main():
    data=json.loads(VIEW.read_bytes())
    sets={k:load(k) for k in ("train","validation","test","extra","stress")}
    model=Trend()
    rows=compare(data,sets,model,EarlyDetector())
    audit=grouped(sets,model)
    print(audit["controls"])
    for k,r in rows.items():
        if r["added"] or r["healthy"]:
            print(k,r["base"],r["trend"],r["guarded"])
    write_json(REPORT/"early.json",dict(threshold=model.threshold,config=model.config,
               guard_digest=digest((HERE/"early/guard.py").read_bytes()),digest=digest((FOLDER/"locked.json").read_bytes()),runs=rows,**audit))
    with (REPORT/"early.csv").open("w",encoding="utf8",newline="") as f:
        out=csv.writer(f)
        out.writerow(["run","split","windows","covariance_primary","additional_windows","guarded_additions"]+
                     [x+"_"+y for x in ("base","trend","guarded") for y in rows["rl10"]["base"]])
        for k,r in rows.items():
            out.writerow([k,r["split"],r["n"],r["covariance"],len(r["added"]),len(r["guarded_added"]),
                          *r["base"].values(),*r["trend"].values(),*r["guarded"].values()])


if __name__=="__main__":
    main()
