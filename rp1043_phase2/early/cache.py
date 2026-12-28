"""Generate development-only matched baseline scores, preserving whole lab runs."""
from pathlib import Path
import numpy as np

from dataset import HERE, select
from evaluation import cutoff
from leakage.signals import previous_score
from targeted.channels import load
from targeted.charge import fit_dev, DEST
from targeted.learn import split_masks
from targeted.physics import summary
from targeted.score import read

CACHE = HERE/".local"/"primary-development"


def folds():
    train=load("train")
    for i in range(4):
        tr,ca,ev=[select(train,m) for m in split_masks(train,i)]
        if set(tr["run"]) & (set(ca["run"])|set(ev["run"])) or set(ca["run"]) & set(ev["run"]):
            raise ValueError("Overlapping development records")
        yield str(i),tr,ca,ev
    va=load("validation")
    yield "validation",train,select(va,va["y"]==0),va


def baseline(key,tr,ca,ev):
    if key=="validation":
        with np.load(DEST/"final/validation_scores.npz",allow_pickle=False) as f:
            for col in ("run","row","segment","y"):
                np.testing.assert_array_equal(ev[col],f[col])
            return f["score"][ev["y"]==0],f["score"]
    path=CACHE/(key+".npz")
    if not path.exists():
        CACHE.mkdir(exist_ok=True,parents=True)
        bank=fit_dev(tr,summary(tr["x"]))
        a,b=[previous_score(d,summary(d["x"]),bank) for d in (ca,ev)]
        np.savez_compressed(path,fit=tr["run"],cal=ca["run"],runs=ev["run"],a=a,b=b)
    with np.load(path,allow_pickle=False) as f:
        for d,name in ((tr,"fit"),(ca,"cal"),(ev,"runs")):
            np.testing.assert_array_equal(d["run"],f[name])
        a,b=f["a"],f["b"]
    meta=read(DEST/"development.json")["corroborate:0.25"]["folds"][int(key)]
    np.testing.assert_allclose(cutoff(a),meta["threshold"],atol=1e-12,rtol=1e-12)
    for c in ("rl","cf","normal"):
        np.testing.assert_allclose((b[ev["family"]==c]>cutoff(a)).mean(),meta[c if c!="normal" else "fpr"])
    return a,b


if __name__=="__main__":
    for key,tr,ca,ev in folds():
        a,b=baseline(key,tr,ca,ev)
        print(key,cutoff(a),len(b),flush=True)
