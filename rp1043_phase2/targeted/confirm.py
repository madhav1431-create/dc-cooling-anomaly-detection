"""Score the additional low-charge experiment using only its locked estimator."""
import joblib
import numpy as np

from dataset import HERE
from evaluation import cutoff
from experiment import record_scores
from targeted.charge import load, DEST, compute, combinations
from targeted.physics import summary
from targeted.score import overview, read, checked
from prepare import write_json,digest


class Followup:
    def __init__(self):
        checked()
        self.info=read(DEST/"locked.json")
        for name,sha in self.info["hashes"].items():
            if digest((HERE/name).read_bytes())!=sha:
                raise ValueError("Dependency changed "+name)
        self.estimators=joblib.load(DEST/"detector.joblib")
        self.threshold=self.info["threshold"]

    def scores(self,d):
        raw=compute(d,summary(d["x"]),*self.estimators)
        return combinations(d,*raw)[self.info["choice"]]


def run():
    model=Followup()
    out=DEST/"final"
    out.mkdir(exist_ok=False)
    result={}
    for part in ["validation","test","extra","stress"]:
        d=load(part)
        s=model.scores(d)
        if part=="validation":
            np.testing.assert_allclose(cutoff(s[d["y"]==0]),model.threshold,atol=1e-13,rtol=1e-13)
        result[part]=record_scores(out,part,d,s,model.threshold)
    result["summary"]=overview(result)
    print(result["summary"])
    write_json(DEST/"results.json",result)
    write_json(DEST/"complete.json",{str(p.relative_to(DEST)):digest(p.read_bytes())
                                  for p in DEST.rglob("*") if p.is_file()})


if __name__=="__main__":
    run()
