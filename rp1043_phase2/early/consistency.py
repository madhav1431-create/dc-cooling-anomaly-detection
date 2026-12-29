"""Optional thermal cross-checks. No operating label, class prediction or future sample is used."""
import numpy as np

from alarms.policy import STRONG
from diagnosis.recipe import starts
from early.detector import smooth
from early.guard import guarded
from targeted.physics import summary
from early.trend import Trend

REASONS=("lift_disagreement","subcooling_disagreement","heat_imbalance")


def evidence(d,bank,score,t):
    """Find inconsistent combinations in the recent, load-adjusted thermal residuals."""
    ref=bank["ref"]
    stats=summary(d["x"])
    cols=("LMTDc","relative_lift","cond_rise","subcool_eff","liquid_delta",
          "suction_delta","imbalance","kW_per_ton")
    raw=ref.transform(stats)[:,[ref.names.index(c) for c in cols]]
    z=smooth(raw.clip(-3.,3.),starts(d),stats["w"],.18)
    lm,lift,water,sc,liquid,suction,imbalance,work=z.T
    # A high condenser temperature difference without increased lift or water heating.
    inconsistent_lift=(lm>1)&(lift<0)&(water<0)&(work<.5)
    # Higher lift accompanies an evaporator-side shift but little evidence of fouling.
    # When condenser water is also warming, preserve potential early fouling evidence.
    inconsistent_sc=(lm<1)&(lift>1)&(suction < -1)&(sc>0)&(liquid<0)&(work>0)&(water<.5)
    # Large heat balance residual with a weak temperature signal in both circuits.
    imbalance_only=((imbalance>.75)&(water<-.5)&(abs(lm)<.5)&(abs(lift)<.5)&(sc>0)&(work<0))
    flow=(1.-(np.median(d["x"][:,:,7:9],axis=1)/bank["center"]).min(axis=1)-.03)/.03
    # Never filter a strong or flow-bypass warning. Keep the raw evidence for inspection.
    candidate=(score>t)&(score<STRONG)&(flow<=t)&(water<.5)
    return candidate,dict(zip(REASONS,(inconsistent_lift,inconsistent_sc,imbalance_only),strict=True))


def screen(scores,reset,candidate,patterns,warning,added):
    """Require two consecutive contradictions of the same type before holding an alert.
    Release at clear, gap, strong evidence, rising score or four subsequent windows.
    Keep an established original warning visible. Extra trend support always requires consistency.
    """
    n=len(scores)
    reason=np.full(n,"",dtype="<U32")
    left=shown=held=0
    for i in range(n):
        if reset[i] or not warning[i]:
            left=shown=held=0
        if not warning[i]:
            continue
        if not candidate[i] or (left and scores[i]>anchor+.10):
            left=0
            shown+=1
            continue
        conflict=next((key for key,mask in patterns.items()
                       if not reset[i] and mask[i-1] and mask[i]),None)
        # Inconsistent new trend support can be declined independently of original alarms.
        if added[i] and conflict:
            left=0
            reason[i]=conflict
            continue
        # A lift or subcooling mismatch may only delay the start of the original alarm.
        # A heat imbalance can also prevent the first gap-aware confirmation.
        if shown>=3 or held>=6:
            left=0
            shown+=1
            continue
        if conflict and (shown==0 or conflict=="heat_imbalance"):
            left=5
            anchor=scores[i]
            active=conflict
        if left:
            reason[i]=active
            left-=1
            held+=1
        else:
            shown+=1
    return reason


def decisions(d,base,t,bank,config):
    """Preserve the unmodified primary score and return independent decision flags."""
    old=guarded(bank["ref"],d,base,t,config)
    candidate,patterns=evidence(d,bank,old,t)
    return old,screen(old,starts(d),candidate,patterns,old>t,(old>t)&(base<=t))


class CheckedTrend(Trend):
    """Return unchanged trend scores and a separate, auditable warning decision."""
    def assess(self,d,base,t,bank):
        if t!=self.threshold:
            raise ValueError("Unexpected primary threshold")
        inputs={k:d[k] for k in ("x","row","run","segment","time_s")}
        scores,reason=decisions(inputs,base,t,bank,self.config)
        return scores,(scores>t)&(reason==""),reason
