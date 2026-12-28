"""Operating-condition reference, thermal features and causal aggregation for chiller monitoring."""
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.covariance import LedoitWolf

from improvement.data import FIELDS

FAMILIES = ("rl", "ro", "cf", "fwc", "fwe", "nc")
WEAK = FAMILIES[:3]
BASIC = ["PRE", "PRC", "kW", "FWC", "FWE", "lift", "cw_rise", "balance", "power_per_ton"]
THERMAL = ["TRC_sub", "TEA", "TCA", "TRE", "TRC", "Tsh_suc", "Tsh_dis", "T_suc", "TR_dis",
           "liquid_approach", "subcool_effectiveness", "excess_subcooling", "delta_approach",
           "condenser_lmtd", "condenser_resistance"]
SPECS = ("linear", "extra_trees", "dense", "directions", "blend")


def physical(x, expanded):
    """Pointwise quantities in raw units. No label, timestamp or experimental identifier."""
    a = {k: x[..., i].astype(np.float64) for i, k in enumerate(FIELDS[:18 if expanded else 9])}
    dt = a["TCO"] - a["TCI"]
    tons = (a["TEI"] - a["TEO"]) * a["FWE"] / 24
    reject = dt * a["FWC"] / 24
    a.update(cw_rise=dt, balance=(tons - reject)*3.517 + a["kW"],
             lift=a["PRC"]-a["PRE"], power_per_ton=a["kW"]/np.maximum(tons,5))
    if expanded:
        inlet = a["TRC"] - a["TCI"]
        outlet = a["TRC"] - a["TCO"]
        valid = (inlet > 0) & (outlet > 0) & (np.abs(dt) > 1e-5)
        # In a transient without a physical logarithmic mean, use the native approach
        # plus half the water rise. Never drop a window or take a log of a negative value.
        lmtd = a["TCA"] + 0.5*dt
        lmtd[valid] = dt[valid] / np.log(inlet[valid]/outlet[valid])
        a.update(liquid_approach=inlet-a["TRC_sub"], subcool_effectiveness=a["TRC_sub"]/np.maximum(inlet,2),
                 excess_subcooling=a["TRC_sub"]-a["TCA"], delta_approach=a["TEA"]-a["TCA"],
                 condenser_lmtd=lmtd, condenser_resistance=lmtd/np.maximum(reject,5))
    names = BASIC + (THERMAL if expanded else [])
    control = np.stack([a["TEO"], a["TCI"], tons], axis=-1)
    obs = np.stack([a[k] for k in names], axis=-1)
    return control, obs


def med_scale(x):
    center = np.median(x,axis=0)
    width = 1.4826*np.median(np.abs(x-center),axis=0)
    return center, np.maximum(width, np.maximum(0.05*x.std(axis=0), 1.e-6))


class Reference:
    def __init__(self, expanded):
        self.expanded = expanded

    def fit(self, x):
        controls, obs = physical(x, self.expanded)
        # Reweight transient windows during reference fitting only. Keep all windows for classification.
        c, o = np.median(controls,axis=1), np.median(obs,axis=1)
        self.reg = make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), Ridge(alpha=0.3))
        wt = 1 / (1 + (np.std(controls[:, :, 2],axis=1)/3)**2)
        self.reg.fit(c, o, ridge__sample_weight=wt)
        raw, residual, spread = self._derive(controls,obs)
        self.scales = [med_scale(a) for a in (raw, residual, spread)]
        return self

    def _derive(self, controls, obs):
        c, o = np.median(controls,axis=1), np.median(obs,axis=1)
        residual = o-self.reg.predict(c)
        spread = np.percentile(obs, 75, axis=1) - np.percentile(obs, 25, axis=1)
        return np.column_stack([c,o]), residual, spread

    def transform(self, x):
        blocks = self._derive(*physical(x, self.expanded))
        raw, res, spread = [np.clip((a-center)/sd, -8,8)
                            for a,(center,sd) in zip(blocks, self.scales)]
        return np.column_stack([raw, res, np.abs(res), spread]), res


def causal(d, s, alpha):
    """An online EWMA. Each segment starts from its first observed score."""
    out = np.array(s, dtype=np.float64, copy=True)
    if alpha == 1:
        return out
    linked = ((d["run"][1:] == d["run"][:-1]) & (np.diff(d["row"])==24) &
              (np.diff(d["segment"])==0))
    for i in np.flatnonzero(linked)+1:
        out[i] = alpha*s[i] + (1-alpha)*out[i-1]
    return out


def train_models(train, expanded):
    h = train["y"] == 0
    ref = Reference(expanded).fit(train["x"][h])
    x, delta = ref.transform(train["x"])
    y = train["y"]
    # Each training fault condition has its own direction relative to the same healthy reference.
    cov = LedoitWolf().fit(delta[h])
    direction = []
    for name in sorted(set(train["run"][~h])):
        center = np.median(delta[train["run"] == name], axis=0)
        b = (center - cov.location_) @ cov.precision_
        direction.append(b / max(np.std(delta[h]@b), 1e-5))
    models = dict(
        linear=LogisticRegression(C=0.15, class_weight="balanced", max_iter=1500, random_state=42),
        extra_trees=ExtraTreesClassifier(n_estimators=160, min_samples_leaf=3,
                                         class_weight="balanced", random_state=42, n_jobs=1),
        dense=MLPClassifier(hidden_layer_sizes=(32,12), activation="relu", alpha=0.2,
                            batch_size=64, max_iter=150, n_iter_no_change=12, random_state=42))
    for model in models.values():
        model.fit(x,y)
    return dict(ref=ref, models=models, mean=cov.location_, directions=np.stack(direction))


def predict_all(bundle, x):
    feats, delta = bundle["ref"].transform(x)
    scores = {name: model.predict_proba(feats)[:,1] for name,model in bundle["models"].items()}
    scores["blend"] = np.mean(list(scores.values()),axis=0)
    scores["directions"] = np.max((delta-bundle["mean"])@bundle["directions"].T,axis=1)
    return scores
