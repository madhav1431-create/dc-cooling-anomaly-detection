"""Add fault-type predictions without changing the primary or secondary signals."""
import json
import joblib
import numpy as np

from dataset import HERE
from diagnosis.recipe import (OUT, CLASSES, NAMES, MODELS, MIN_MARGIN, MIN_SCORE, scores,
                              status, targets, validate_prob)
from prepare import digest
from targeted.channels import FIELDS


def checked(path, expected):
    if digest(path.read_bytes()) != expected:
        raise ValueError("Changed diagnosis artifact " + path.name)
    return path


class Diagnosis:
    def __init__(self, folder=OUT):
        from diagnosis.train import load_model
        self.folder=folder
        self.results=json.loads((folder/"results.json").read_bytes())
        lock=json.loads(checked(folder/"locked.json",self.results["lock_sha256"]).read_bytes())
        for root,key in ((folder,"files"),(HERE,"source")):
            for k,sha in lock[key].items():
                checked(root/k,sha)
        self.selected=lock["selected"]
        if (lock["columns"]!=FIELDS or lock["classes"]!=CLASSES
                or self.selected!=self.results["selected"] or self.results["classes"]!=CLASSES
                or lock["threshold"]!=MIN_SCORE or lock["margin"]!=MIN_MARGIN):
            raise ValueError("Incorrect classifier or sensor order")
        self.prep=joblib.load(folder/"reference.joblib")
        self.model=load_model(folder,self.selected)
        self.info=dict(selected=self.selected,classes=CLASSES,names=NAMES,models=MODELS,
                       min_score=MIN_SCORE,min_margin=MIN_MARGIN,metrics=self.results["metrics"],
                       shown={},selection=lock["selection"])
        self.specialist=None

    def add_specialist(self):
        from diagnosis.specialist import Specialist, KEY, LABEL, EVIDENCE
        from diagnosis.combined import LABEL as combined_label
        self.specialist=Specialist()
        self.info.update(models={"combined":combined_label,**MODELS, KEY:LABEL},
                         default="combined",evidence_labels=EVIDENCE,
                         thermal_choice=self.specialist.choice)

    def predict(self,d):
        """Batch in chronological order with a new state at each interruption."""
        features=self.prep.transform({k:d[k] for k in ("x","run","segment","row","time_s")})
        return scores(self.selected,self.model,features)

    def attach(self,part,d,runs):
        p=self.predict(d)
        path=checked(self.folder/(part+".npz"),self.results["score_files"][part])
        rows=[w for run in runs for w in run["windows"]]
        if len(rows)!=len(p):
            raise ValueError("Prediction count mismatch")
        y=targets(d)
        np.testing.assert_array_equal([r["id"] for r in runs for _ in r["windows"]],d["run"])
        np.testing.assert_array_equal([w["start"] for w in rows],d["time_s"][:,0])
        summary=self.info["shown"][part]={}
        if self.specialist is not None:
            from diagnosis.train import measure
            thermal,evidence=self.specialist.explain(d)
            self.info["metrics"][part]["thermal"]=measure(y,thermal)
            for w,z in zip(rows,evidence,strict=True):
                w["thermal_evidence"]=z.astype(float).round(3).tolist()
        with np.load(path,allow_pickle=False) as f:
            for k in ("run","row","segment","family"):
                np.testing.assert_array_equal(f[k],d[k])
            np.testing.assert_array_equal(f["y"],y)
            np.testing.assert_allclose(f[self.selected],p,rtol=1e-6,atol=2e-6)
            added={}
            if self.specialist is not None:
                from diagnosis.combined import combine
                combined,used=combine(f[self.selected],{"thermal":thermal,"xgb":f["xgb"],"lstm":f["lstm"]})
                added.update(thermal=thermal,combined=combined)
                self.info["metrics"][part]["combined"]=measure(y,combined)
                for w,votes in zip(rows,used,strict=True):
                    w["voters"]=votes
            for key in self.info["models"]:
                probabilities=added[key] if key in added else f[key]
                validate_prob(probabilities)
                cm=np.zeros((7,7),dtype=int)
                np.add.at(cm,(y,probabilities.argmax(1)),1)
                np.testing.assert_array_equal(cm,self.results["metrics"][part][key]["confusion"])
                totals=dict(confirmed=0,identified=0,correct=0,uncertain=0,wrong=0,
                            fault_windows=int((y!=0).sum()),by_class={})
                for w,v,label in zip(rows,probabilities,y,strict=True):
                    state=status(v,w["warning"],w["confirmed"])
                    top=int(v.argmax())
                    result=dict(top=top,scores=v.round(8).tolist(),status=state)
                    if key==self.selected:
                        w["diagnosis"]=result
                    else:
                        w.setdefault("alternatives",{})[key]=result
                    by=totals["by_class"].setdefault(CLASSES[label],dict(windows=0,confirmed=0,
                            identified=0,correct=0,uncertain=0,wrong=0))
                    by["windows"]+=1
                    for dst in (totals,by):
                        dst["confirmed"]+=int(w["confirmed"])
                        dst["uncertain"]+=int(state=="uncertain")
                        if state=="identified":
                            dst["identified"]+=1
                            dst["correct" if top==label else "wrong"]+=1
                summary[key]=totals
