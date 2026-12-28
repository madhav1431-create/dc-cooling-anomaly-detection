"""Score each fixed detector once. No tuning, fitting or test-dependent thresholds."""
import json

import joblib
import numpy as np

from dataset import HERE, transform
from evaluation import cutoff
from experiment import record_scores
from improvement.data import load, FROZEN, OUT
from improvement.develop import DEV, variants
from improvement.persistence import predict
from improvement.signals import WEAK
from models import anomaly_scores
from prepare import digest, write_json

ROOT = FROZEN.parent


def read(p):
    return json.loads(p.read_bytes())


def compare_summary(r):
    details = r["by_fault"]
    return dict(target_mean=float(np.mean([details[k]["recall"] for k in WEAK])),
                target_count=sum(details[k]["flagged"] for k in WEAK),
                target_total=sum(details[k]["windows"] for k in WEAK),
                all_mean=r["macro_recall"], recall=r["recall"], f1=r["f1"],
                precision=r["precision"], healthy_flags=r["fp"], fpr=r["false_positive_rate"],
                alerts_per_hour=r["bursts_per_healthy_hour"],
                n_by_type={k:v["flagged"] for k,v in details.items()})


def evaluate():
    cfg = read(FROZEN)
    for name, fingerprint in cfg["file_hashes"].items():
        if digest((HERE/name).read_bytes())!=fingerprint:
            raise ValueError(f"Frozen file changed {name}")
    for k,v in cfg["cache_hashes"].items():
        if digest((OUT/f"{k}.npz").read_bytes())!=v:
            raise ValueError(f"Training data changed {k}")
    original = HERE/"experiments"/"rp1043-mild-v1"/cfg["baseline"]
    for name,checksum in read(original/"complete.json")["outputs"].items():
        if digest((original/name).read_bytes())!=checksum:
            raise ValueError("The original comparison has changed")
    old = read(original/"settings.json")
    data = {name:load(name) for name in ["validation","test","extra","stress"]}
    rows = {}
    for label,meta in cfg["choices"].items():
        which = meta["key"].split("_")[0]
        bundle = joblib.load(DEV/(which+".joblib"))
        threshold = meta["threshold"]
        dest = ROOT/label
        dest.mkdir(exist_ok=False)
        result = {}
        for part,d in data.items():
            options = predict(bundle,d) if which=="smooth" else {
                which+"_"+k:s for k,s in variants(bundle,d).items()}
            s = options[meta["key"]]
            if part=="validation":
                np.testing.assert_allclose(cutoff(s[d["y"]==0]),threshold,rtol=1e-12,atol=1e-12)
            result[part] = record_scores(dest,part,d,s,threshold)
        rows[label] = result
        print(label,compare_summary(result["test"]),flush=True)
    from tensorflow import keras, config
    keras.utils.set_random_seed(42)
    config.experimental.enable_op_determinism()
    baseline = keras.models.load_model(original/"detector.keras", compile=False, safe_mode=True)
    base = {part:read(original/f"{part}_metrics.json") for part in ("validation","test","extra")}
    for part in base:
        with np.load(original/f"{part}_scores.npz",allow_pickle=False) as saved:
            for k in ["run","row","y","family","segment","level_code"]:
                np.testing.assert_array_equal(saved[k],data[part][k])
            if part=="validation":
                v = anomaly_scores("lstm",baseline,transform(data[part],(np.array(old["mean"]),np.array(old["std"]))))
                np.testing.assert_allclose(saved["score"],v,rtol=1e-6,atol=1e-8)
                np.testing.assert_array_equal(saved["alarm"],v>old["threshold"])
    d = data["stress"]
    s = anomaly_scores("lstm",baseline,transform(d,(np.array(old["mean"]),np.array(old["std"]))))
    dest = ROOT/"original_stress"
    dest.mkdir(exist_ok=False)
    base["stress"] = record_scores(dest,"stress",d,s,old["threshold"])
    rows["baseline"] = base
    for k,result in rows.items():
        result["comparison"] = compare_summary(result["test"])
        print(k,result["extra"]["by_fault"],result["stress"]["by_run"],flush=True)
    write_json(ROOT/"results.json",rows)
    write_json(ROOT/"complete.json", {str(fp.relative_to(ROOT)):digest(fp.read_bytes())
                                     for fp in ROOT.rglob("*") if fp.is_file()})


if __name__=="__main__":
    evaluate()
