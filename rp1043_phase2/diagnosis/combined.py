"""Retain confident Extra Trees decisions. Resolve uncertain target faults by model agreement."""
import numpy as np

from diagnosis.recipe import status, validate_prob, scores
from diagnosis.specialist import Specialist
from diagnosis.replay import Diagnosis

VOTERS = ("thermal", "xgb", "lstm")
LABEL = "Combined"


def combine(baseline, predictions):
    """No reference to operating labels, class frequency, alarm or future windows."""
    validate_prob(baseline)
    for k in VOTERS:
        validate_prob(predictions[k])
        if predictions[k].shape != baseline.shape:
            raise ValueError("Mismatched voter rows")
    merged = baseline.copy()
    used = []
    for i, row in enumerate(baseline):
        votes = []
        if status(row, True, True) == "uncertain":
            for c in (3, 5):
                agree = [k for k in VOTERS if predictions[k][i].argmax() == c]
                if len(agree) >= 2:
                    pooled = np.mean([predictions[k][i] for k in agree], axis=0)
                    if status(pooled, True, True) == "identified":
                        merged[i] = pooled
                        votes = agree
                    break
        used.append(votes)
    validate_prob(merged)
    return merged, used


class Combined:
    """Batch scoring for a single recording or several consecutive runs with explicit resets."""
    def __init__(self):
        from diagnosis.train import load_model
        self.baseline = Diagnosis()
        self.specialist = Specialist()
        self.voters = {k:load_model(self.baseline.folder,k) for k in ("xgb","lstm")}

    def predict(self,d):
        d = {k:d[k] for k in ("x","time_s","run","row","segment")}
        inputs = self.baseline.prep.transform(d)
        base = scores("extra",self.baseline.model,inputs)
        votes = {k:scores(k,m,inputs) for k,m in self.voters.items()}
        votes["thermal"] = self.specialist.predict(d)
        return combine(base,votes)[0]
