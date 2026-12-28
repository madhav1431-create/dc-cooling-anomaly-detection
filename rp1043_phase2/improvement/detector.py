"""Load the selected Extra Trees model and emit alarms for a contiguous series of windows."""
import json
from pathlib import Path

import joblib
import numpy as np

from improvement.data import FIELDS, FROZEN
from improvement.persistence import evidence, features
from prepare import digest


class Detector:
    """Local fitted model. Start each new continuous segment with reset()."""
    def __init__(self):
        frozen = json.loads(FROZEN.read_bytes())
        choice = frozen["choices"]["primary"]
        if choice["key"] != "smooth_trees_0.15" or frozen["features"] != FIELDS:
            raise ValueError("Unexpected model contract")
        self.threshold = choice["threshold"]
        path = FROZEN.parent/"development"/"smooth.joblib"
        key = next(k for k in frozen["file_hashes"] if Path(k).name == path.name)
        if digest(path.read_bytes()) != frozen["file_hashes"][key]:
            raise ValueError("Saved detector changed")
        self.bundle = joblib.load(path)
        self.reset()

    def reset(self):
        self.state = None
        self.previous = None

    def update(self, readings, times, run, first_row, segment):
        """Use 24 eligible samples, the ordered columns in FIELDS and within-run clock seconds."""
        x = np.asarray(readings, dtype=np.float32)
        t = np.asarray(times, dtype=np.float64)
        if (x.shape!=(24,len(FIELDS)) or t.shape!=(24,) or not np.isfinite(x).all()
                or not np.isfinite(t).all() or (np.diff(t)<5).any() or (np.diff(t)>15).any()
                or (x[:,6]<1).any() or (x[:,6]>200).any()):
            self.reset()
            raise ValueError("Input violates the 24-sample time, power or completeness checks")
        v = evidence(self.bundle["ref"],{"x":x[None,:,:]})[0]
        a = np.concatenate([v,abs(v)])
        if self.previous is not None:
            prev_run,prev_row,prev_seg,prev_end = self.previous
            connected = (run==prev_run and segment==prev_seg and first_row==prev_row+24
                         and 5<=t[0]-prev_end<=15)
            if connected:
                a = 0.15*a + 0.85*self.state
        self.state = a
        self.previous = run,first_row,segment,t[-1]
        signed, absolute = np.split(a,2)
        model_input = np.concatenate([signed,abs(signed),absolute])[None,:]
        score = float(self.bundle["bank"][0.15]["trees"].predict_proba(model_input)[0,1])
        return score,score>self.threshold
