"""A bounded one-sided CUSUM of primary scores. Independent of classification and confirmation."""
import json
import numpy as np

from dataset import HERE
from diagnosis.recipe import starts
from prepare import digest

FOLDER=HERE/"experiments"/"rp1043-primary-trend"
MAX_SCORE=.79


def accumulate(s,cut,reset,reference,span):
    """Forget expired contributions, isolated spikes and any evidence before a gap."""
    s=np.asarray(s,dtype=float)
    reset=np.asarray(reset,dtype=bool)
    if (s.ndim!=1 or reset.shape!=s.shape or not len(s) or not reset[0] or not 0<cut<MAX_SCORE
            or not np.isfinite(s).all() or np.any((s<0)|(s>1)) or not 0<reference<1 or span<2):
        raise ValueError("Invalid score stream or trend settings")
    step=np.minimum(s/cut,1.25)-reference
    # The largest positive sum ending here over the last 'span' windows.
    result=np.zeros(len(s))
    partial=np.zeros(span)
    for i,delta in enumerate(step):
        if reset[i]:
            partial.fill(0.)
        partial[1:]=partial[:-1]+delta
        partial[0]=delta
        result[i]=max(0.,partial.max())
    return result


def calibrate(scores,t,reset,reference,span):
    peak=accumulate(scores,t,reset,reference,span).max()
    # Never allow just one or two observations to activate the trend channel.
    return max(float(peak),2*(1.25-reference))+1.e-9


def extend(scores,t,reset,config):
    s=np.asarray(scores,dtype=float)
    peak=accumulate(s,t,reset,config["reference"],config["span"])
    limit=config["limit"]
    if not np.isfinite(limit) or limit<=0.:
        raise ValueError("Invalid trend limit")
    # A high cumulative value cannot sustain an alarm on its own after recovery.
    add=(s<=t)&(s>t*config["floor"])&(peak>limit)
    return np.where(add,np.minimum(MAX_SCORE,t*peak/limit),s)


class Trend:
    def __init__(self,folder=FOLDER):
        settings=json.loads((folder/"locked.json").read_bytes())
        for name,sha in settings["hashes"].items():
            if digest((HERE/name).read_bytes())!=sha:
                raise ValueError("Changed trend dependency "+name)
        self.config=settings["config"]
        self.threshold=settings["threshold"]

    def extend(self,d,scores,t):
        if t!=self.threshold:
            raise ValueError("Unexpected decision limit")
        return extend(scores,t,starts(d),self.config)

    def scores(self,d):
        from targeted.confirm import Followup
        main=Followup()
        return self.extend(d,main.scores(d),main.threshold)
