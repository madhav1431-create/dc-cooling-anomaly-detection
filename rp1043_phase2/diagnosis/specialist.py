"""Seven-way thermal specialist. No label or alarm input is needed for scoring."""
import json
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from dataset import HERE
from diagnosis.recipe import Preprocessor, targets, scores, validate_prob, status
from prepare import digest

DEST = HERE/"experiments"/"rp1043-thermal"
KEY = "thermal"
LABEL = "Thermal specialist"
CHANNELS = ("LMTDc", "subcool_eff", "TCA", "UA_balance", "PRC", "subcool",
            "TEA", "pressure_lift", "discharge_eff", "suction_sh", "liquid_delta",
            "approach_minus_sc", "cond_eff", "kW_per_ton", "T_dis", "PRE", "rise",
            "sub_minus_sh", "UA_water", "conductance", "evap_UA", "suction_delta")
# Names in the order shown in the dashboard. Values use robust residual units.
EVIDENCE = ("Condenser temperature difference", "Subcooling effectiveness",
            "Condenser approach", "Heat transfer estimate")
NAMES = ("baseline", "boost", "augmented", "blend", "guarded", "consensus")


def thermal_features(x, reset, columns):
    """Use the same physically meaningful directions for large and small deviations."""
    ix = [columns.index(c) for c in CHANNELS]
    size = (x.shape[1]-3)//3
    now, smooth = x[:, ix], x[:, np.asarray(ix)+size]
    slow = np.zeros_like(now)
    for i, value in enumerate(now):
        w = x[i, -1]
        if reset[i]:
            slow[i] = w*value
        else:
            slow[i] = slow[i-1]+.065*w*(value-slow[i-1])
    # Preserve the signs of measured deviations. Use robust magnitudes and paired
    # charge/fouling contrasts to complement the individual thermal indicators.
    def features(scale):
        out = []
        for a in (now, smooth, slow):
            z = scale*a
            direction = z / np.maximum(.25, np.sqrt((z*z).mean(axis=1, keepdims=True)))
            g, sub, approach, ua = z[:, :4].T
            out.extend((z, direction, np.column_stack(
                [-g-sub, g-sub, approach-ua, np.minimum(-g,-sub), np.minimum(g,-sub)])))
        return np.column_stack([*out,x[:, -3:]]).astype(np.float32)
    return features, smooth[:, :4]


def booster(x, y, seed):
    tree = XGBClassifier(n_estimators=95, max_depth=4, learning_rate=.105,
                         subsample=.85, colsample_bytree=.75, reg_lambda=2., min_child_weight=3.,
                         tree_method="hist", n_jobs=2, random_state=seed, eval_metric="mlogloss")
    return tree.fit(x, y, sample_weight=compute_sample_weight("balanced", y))


def fit(tr, original=None):
    y = targets(tr)
    if original is None:
        prep = Preprocessor().fit(tr)
        x, reset = prep.transform(tr)
        base = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                    n_jobs=2, random_state=42).fit(x,y,sample_weight=compute_sample_weight("balanced",y))
    else:
        prep, base = original.prep, original.model
        x, reset = prep.transform(tr)
    make, _ = thermal_features(x,reset,prep.ref.names)
    raw = make(1.)
    target = np.isin(y,[3,5])
    # Scale deviations only for training examples of the two target classes.
    # Keep large flow reductions and stability flags unscaled.
    aug = np.vstack([raw,make(.45)[target],make(.7)[target]])
    labels = np.concatenate([y,y[target],y[target]])
    return dict(prep=prep, base=base, boost=booster(raw,y,43),
                augmented=booster(aug,labels,44),
                fault=booster(raw[y>0], y[y>0]-1,45))


def candidates(bank, d):
    features,reset = bank["prep"].transform({k:d[k] for k in ("x","row","run","time_s","segment")})
    make, evidence = thermal_features(features,reset,bank["prep"].ref.names)
    raw = make(1.)
    base = scores("extra",bank["base"],(features,reset))
    boost, aug = [scores("xgb",bank[k],(raw,reset)) for k in ("boost","augmented")]
    fault = np.column_stack([np.zeros(len(raw)),bank["fault"].predict_proba(raw)])
    blend = .2*base + .35*boost + .45*aug
    # A healthy veto and agreement with a second ranking limit fault-only promotions.
    def supplement(v, limit):
        k = fault.argmax(1)
        support = np.arange(len(k)), k
        use = (np.isin(k,[3,5]) & (fault.max(1)>=.70) & (v[:,0]<limit)
               & (v[support]>=.10) & (v[:,1:].max(1)<.55))
        return np.where(use[:,None],.35*v+.65*fault,v)
    variants = [base, boost, aug, blend, supplement(blend,.75),supplement(blend,.90)]
    # Keep confident non-target fault decisions from the existing classifier.
    stable = (~np.isin(base.argmax(1),[0,3,5])) & (base.max(1)>=.55) & (
        base.max(1)-np.partition(base,-2,axis=1)[:,-2]>=.15)
    for p in variants:
        p[stable]=base[stable]
        validate_prob(p)
    return dict(zip(NAMES,variants,strict=True)), evidence


def statistics(y,p):
    top = p.argmax(1)
    accepted = np.array([status(row,True,True)=="identified" for row in p])
    result = {}
    for j in [3,5]:
        result[str(j)] = float(np.mean((accepted & (top==j))[y==j]))
    result["wrong"] = float(np.mean(accepted & (top!=y)))
    result["healthy"] = float(np.mean(accepted[y==0]))
    result["other"] = float(np.mean((accepted & (top==y))[~np.isin(y,[0,3,5])]))
    return result


class Specialist:
    def __init__(self, folder=DEST):
        self.lock = json.loads((folder/"locked.json").read_bytes())
        for root, entries in ((HERE,self.lock["source"]), (folder,self.lock["files"])):
            for name,sha in entries.items():
                if digest((root/name).read_bytes()) != sha:
                    raise ValueError("Specialist input changed " + name)
        self.bank = joblib.load(folder/"model.joblib")
        self.choice = self.lock["choice"]

    def explain(self,d):
        values,evidence = candidates(self.bank,d)
        return values[self.choice],evidence

    def predict(self,d):
        return self.explain(d)[0]
