"""Evaluate only the locked settings and compare identical windows to the two previous models."""
import json
from pathlib import Path
import joblib
import numpy as np

from evaluation import cutoff
from experiment import record_scores
from targeted import combined, learn
from targeted.channels import CACHE, LOCK, ROOT, HERE, load
from targeted.physics import summary
from prepare import digest, write_json


def read(p):
    return json.loads(p.read_bytes())


def checked():
    cfg=read(LOCK)
    for name,sha in cfg["hashes"].items():
        if digest((HERE/name).read_bytes())!=sha:
            raise ValueError("Frozen dependency changed "+name)
    return cfg


class Model:
    def __init__(self,meta):
        self.threshold=meta["threshold"]
        self.group,setting=meta["name"].split("/")
        self.method,r=setting.split(":")
        self.rate=float(r)
        self.name=meta["name"]
        path=ROOT/"development"
        if self.group=="combined":
            self.refs=joblib.load(path/"refs.joblib")
            self.bank=joblib.load(path/f"combined_{r}.joblib")
        else:
            self.ref,self.bank=joblib.load(path/f"local_{r}.joblib")

    def scores(self,d):
        stats=summary(d["x"])
        if self.group=="combined":
            z=self.refs["ref"].transform(stats)
            g=combined.guard_scores(self.refs,d)
            return combined.candidates(self.bank,d,stats,z,g,self.rate)[self.method]
        z=self.ref.transform(stats)
        return learn.candidates(d,stats,z,self.rate,self.bank)[self.method]


def overview(parts):
    t=parts["test"]
    a,b=[t["by_fault"][key] for key in ("rl","cf")]
    return {"target_mean":(a["recall"]+b["recall"])/2,"target_flagged":a["flagged"]+b["flagged"],
        "target_total":a["windows"]+b["windows"],"by_family":{k:r["flagged"] for k,r in t["by_fault"].items()},
        "all_mean":t["macro_recall"],"fp":t["fp"],"f1":t["f1"],"extra_cf6":parts["extra"]["by_fault"]["cf"]["flagged"],
        "stress_fp":parts["stress"]["fp"],"stress_rl":parts["stress"]["tp"]}


def baseline(label,parts):
    v2=HERE/"experiments"/"rp1043-physics-v2"
    v1=HERE/"experiments"/"rp1043-mild-v1"/"lstm_flows_all_pumps_42_final"
    src=v2/"primary" if label=="v2" else v1
    runs={}
    for part,d in parts.items():
        path=v2/"original_stress" if label=="v1" and part=="stress" else src
        with np.load(path/(part+"_scores.npz"),allow_pickle=False) as original:
            for key in ("run","row","family","level_code","y","segment"):
                np.testing.assert_array_equal(original[key],d[key])
        runs[part]=read(path/(part+"_metrics.json"))
    return runs


def run():
    cfg=checked()
    data={part:load(part) for part in ("validation","test","extra","stress")}
    saved={}
    for name,meta in cfg["choices"].items():
        model=Model(meta)
        folder=ROOT/name
        folder.mkdir(exist_ok=False)
        res={}
        for part,d in data.items():
            s=model.scores(d)
            if part=="validation":
                np.testing.assert_allclose(cutoff(s[d["y"]==0]),model.threshold,atol=1e-13,rtol=1e-13)
            res[part]=record_scores(folder,part,d,s,model.threshold)
        saved[name]=res
    for label in ["v1","v2"]:
        saved[label]=baseline(label,data)
    for name,row in saved.items():
        row["summary"]=overview(row)
        print(name,json.dumps(row["summary"]),flush=True)
    write_json(ROOT/"comparison.json",saved)
    files=[p for p in ROOT.rglob("*") if p.is_file()]
    files.extend([CACHE/f"{k}.{e}" for k in ("test","extra","stress") for e in ("json","npz")])
    write_json(ROOT/"complete.json",{p.relative_to(HERE).as_posix():digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    run()
