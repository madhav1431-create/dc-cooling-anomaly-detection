"""Two grouped development refits. No model, alarm or label from the main test is used."""
import numpy as np
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from dataset import HERE, select
from diagnosis.recipe import targets, scores
from diagnosis.train import fit_lstm, measure
from diagnosis.specialist import fit, candidates, Specialist, statistics
from diagnosis.combined import combine
from targeted.channels import load
from prepare import write_json


def check():
    tr,va=load("train"),load("validation")
    chosen=Specialist().choice
    out=[]
    for part,ids in enumerate([
            ["rl20","cf20","fwc20","fwe20","ro20","normal1","normal cf","normal nc","normal cf5"],
            ["rl40","cf45","fwc40","fwe40","ro40","normal2","normal cf6","normal eo","normal r1"]]):
        hold=np.isin(tr["run"],ids)
        fitdata,test=select(tr,~hold),select(tr,hold)
        y,vy,labels=map(targets,[fitdata,va,test])
        if set(test["run"]) & (set(fitdata["run"])|set(va["run"])):
            raise ValueError("Overlapping runs")
        bank=fit(fitdata)
        prep=bank["prep"]
        x,v,t=map(prep.transform,[fitdata,va,test])
        weights=compute_sample_weight("balanced",y).astype(np.float32)
        lstm,log=fit_lstm(x,y,weights,v,vy)
        boost=XGBClassifier(objective="multi:softprob",num_class=7,eval_metric="mlogloss",
              n_estimators=140,max_depth=4,learning_rate=.075,subsample=.85,colsample_bytree=.7,
              reg_lambda=3.,min_child_weight=3.,tree_method="hist",n_jobs=2,random_state=42)
        boost.fit(x[0],y,sample_weight=weights)
        alternatives,_=candidates(bank,test)
        base=alternatives["baseline"]
        combined,votes=combine(base,dict(lstm=scores("lstm",lstm,t),xgb=scores("xgb",boost,t),
                                        thermal=alternatives[chosen]))
        entry=dict(runs=ids,training=sorted(set(map(str,fitdata["run"]))),chosen_epoch=log["chosen_epoch"],
                   windows=len(labels),extra_calls=sum(bool(v) for v in votes))
        for name,p in [("baseline",base),("combined",combined)]:
            entry[name]=dict(accuracy=measure(labels,p)["accuracy"],confusion=measure(labels,p)["confusion"],
                             conditional=statistics(labels,p))
        out.append(entry)
        print("Held-out runs",ids,entry["baseline"]["conditional"],entry["combined"]["conditional"])
    write_json(HERE/"reports"/"thermal_refits.json",out)


if __name__=="__main__":
    check()
