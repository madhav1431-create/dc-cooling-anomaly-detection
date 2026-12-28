"""Check the direction of recent thermal changes before adding a primary warning."""
import numpy as np

from diagnosis.recipe import starts
from early.detector import smooth
from early.trend import Trend,extend
from targeted.physics import summary


def agreement(ref,d):
    """A directional check for additional warnings only. All measurements are load matched."""
    stats=summary(d["x"])
    residual=ref.transform(stats)
    cols=["subcool_eff","rise","kW_per_ton","LMTDc","cond_rise"]
    z=residual[:,[ref.names.index(c) for c in cols]].clip(-3.,3.)
    sc,lift,work,gap,rise=smooth(z,starts(d),stats["w"],.18).T
    # Require corroboration on the same side of healthy operation in all three terms.
    charge=(sc<0)&(lift<0)&(work<0)&((-sc-lift-work)/3>.5)
    fouling=(gap>0)&(rise>0)&(work>0)&((gap+rise+work)/3>.5)
    return charge|fouling


def guarded(ref,d,base,t,config):
    added=extend(base,t,starts(d),config)
    return np.where(agreement(ref,d),added,base)


class GuardedTrend(Trend):
    """Add warnings to a verified primary score stream. Leave existing warnings intact."""
    def extend(self,d,scores,t,ref=None):
        if t!=self.threshold:
            raise ValueError("Unexpected decision limit")
        if ref is None:
            from targeted.confirm import Followup
            ref=Followup().estimators[0]["ref"]
        return guarded(ref,d,scores,t,self.config)

    def scores(self,d):
        from targeted.confirm import Followup
        main=Followup()
        return self.extend(d,main.scores(d),main.threshold,main.estimators[0]["ref"])
