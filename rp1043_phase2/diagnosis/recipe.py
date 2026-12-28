"""Train-only engineering for the RP-1043 multiclass benchmark."""
import numpy as np

from dataset import HERE
from targeted.physics import summary, subset, Healthy

OUT = HERE / "experiments" / "rp1043-diagnosis"
CLASSES = ["normal", "fwc", "fwe", "rl", "ro", "cf", "nc"]
NAMES = ["Healthy", "Reduced condenser flow", "Reduced evaporator flow",
         "Refrigerant undercharge", "Refrigerant overcharge", "Condenser fouling",
         "Non-condensable gas"]
MODELS = {"rf":"Random Forest", "extra":"Extra Trees", "xgb":"XGBoost", "lstm":"LSTM"}
SPLITS = ("validation","test","extra","stress")
SEED, HISTORY = 42, 12
MIN_SCORE, MIN_MARGIN = .55, .15


def targets(d):
    y = np.array([CLASSES.index(f) for f in d["family"]], dtype=np.int32)
    np.testing.assert_array_equal(y != 0, d["y"].astype(bool))
    return y


def starts(d):
    dt = d["time_s"][1:, 0] - d["time_s"][:-1, -1]
    return np.r_[True, (np.diff(d["row"]) != 24) | (d["run"][1:] != d["run"][:-1]) |
                 (np.diff(d["segment"]) != 0) | (dt < 5) | (dt > 15)]


def history(features, reset):
    """Left padding is masked. Entire sequences end with the window they describe."""
    z = np.full((len(reset), HISTORY, features.shape[1]), -99., dtype=np.float32)
    for i in range(len(reset)):
        if reset[i]:
            begin = i
        j = max(begin, i-HISTORY+1)
        z[i, -(i-j+1):] = features[j:i+1]
    return z


class Preprocessor:
    def fit(self, d):
        h = targets(d)==0
        s = summary(d["x"])
        self.ref = Healthy().fit(subset(s, h))
        self.flow = np.median(d["x"][h,:,7:9], axis=(0,1))
        return self

    def transform(self, d):
        """No labels, IDs, severity, absolute times or row numbers as predictors."""
        s = summary(d["x"])
        z = self.ref.transform(s)
        reset = starts(d)
        sm = np.empty_like(z)
        for i, value in enumerate(z):
            if reset[i]:
                sm[i] = value * s["w"][i]
            else:
                sm[i] = sm[i-1] + .18*s["w"][i]*(value-sm[i-1])
        # Normalize directional evidence so smaller deviations can share a signature.
        direction = sm / np.maximum(.6, np.sqrt((sm**2).mean(axis=1, keepdims=True)))
        relative = np.median(d["x"][:,:,7:9],axis=1)/self.flow
        flow_loss = np.clip((1.-relative-.03)/.03,0.,1.)
        features = np.column_stack([z, sm, direction, flow_loss*4, s["w"]]).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite features")
        return features, reset


def validate_prob(p):
    if (p.ndim!=2 or p.shape[1]!=len(CLASSES) or not np.isfinite(p).all()
            or np.any(p<0) or np.any(p>1) or not np.allclose(p.sum(1),1,atol=2e-6)):
        raise ValueError("Invalid seven-class scores")


def status(p, warning, confirmed):
    """Never promote an ambiguous match or override the original alarm."""
    if not warning:
        return "clear"
    if not confirmed:
        return "pending"
    top = int(np.argmax(p))
    if top==0 or p[top]<MIN_SCORE or p[top]-np.partition(p,-2)[-2]<MIN_MARGIN:
        return "uncertain"
    return "identified"


def scores(name, model, inputs):
    x, reset = inputs
    if name=="lstm":
        seq=history(x,reset)
        p=np.concatenate([np.asarray(model(seq[i:i+256],training=False))
                          for i in range(0,len(seq),256)])
    else:
        np.testing.assert_array_equal(model.classes_,np.arange(len(CLASSES)))
        p=model.predict_proba(x)
    validate_prob(p)
    return np.asarray(p,dtype=float)
