"""Select using whole development recordings, then freeze before evaluating."""
import argparse
from pathlib import Path
import joblib
import numpy as np

from dataset import select, HERE
from diagnosis.recipe import targets
from diagnosis.replay import Diagnosis
from diagnosis.specialist import DEST, fit, candidates, statistics, NAMES
from diagnosis.train import measure
from prepare import digest,write_json
from targeted.channels import load


def results(bank,d):
    predictions,_=candidates(bank,d)
    y=targets(d)
    rows = {}
    for k,p in predictions.items():
        values = statistics(y,p)
        values["macro_f1"]=measure(y,p)["f1"]
        rows[k]=values
    return rows


def objective(r):
    # Score the ability to name both target conditions, penalizing wrong names.
    return (.35*(r["3"]+r["5"])+.15*r["other"]+.15*r["macro_f1"]
            -1.5*r["wrong"]-.6*r["healthy"])


def train(folder):
    if folder.exists():
        raise FileExistsError(folder)
    tr,va=load("train"),load("validation")
    if set(tr["run"]) & set(va["run"]):
        raise ValueError("Overlapping runs")
    # Mimic lower severity with 20% examples hidden from the proxy learner.
    withheld=["rl20","cf20","normal1","normal cf","fwc20","fwe20","ro20"]
    mask=np.isin(tr["run"],withheld)
    proxy=results(fit(select(tr,~mask)),select(tr,mask))
    bank=fit(tr,Diagnosis())
    validation=results(bank,va)
    eligible=[k for k in NAMES if validation[k]["macro_f1"]>=validation["baseline"]["macro_f1"]-.025
              and validation[k]["healthy"]<=validation["baseline"]["healthy"]+.01]
    ranking={k: .65*objective(proxy[k])+.35*objective(validation[k]) for k in eligible}
    choice=max(ranking,key=ranking.get)
    for k in NAMES:
        print(k, "proxy", [round(v,3) for v in proxy[k].values()], "validation",
              [round(v,3) for v in validation[k].values()], "rank",ranking.get(k))
    print("Selected",choice)
    folder.mkdir(parents=True,exist_ok=False)
    joblib.dump(bank,folder/"model.joblib",compress=3)
    lock=dict(choice=choice, proxy=proxy, held_out=withheld, validation=validation,
              ranking=ranking, training=sorted(set(map(str,tr["run"]))),
              validation_runs=sorted(set(map(str,va["run"]))),
              source={k:digest((HERE/k).read_bytes()) for k in
                      ["diagnosis/recipe.py","diagnosis/specialist.py","diagnosis/fit_specialist.py",
                       "targeted/physics.py","protocol.json"]},
              files={"model.joblib":digest((folder/"model.joblib").read_bytes())})
    write_json(folder/"locked.json",lock)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEST)
    train(parser.parse_args().output)
