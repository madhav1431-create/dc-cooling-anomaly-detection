"""Lock the development choice, two comparisons and all calibration thresholds before testing."""
import json
from importlib.metadata import version
import platform
from pathlib import Path

from dataset import HERE
from improvement.data import FROZEN, FIELDS, OUT
from improvement.develop import DEV
from improvement.signals import WEAK
from prepare import digest, write_json


def quality(r):
    f,v = r["internal"], r["validation"]
    # Engineering screening criteria chosen after development and before holdout scoring.
    if (f["fpr"] > 0.02 or max(i["fpr"] for i in r["folds"]) > 0.04 or
            min(f["fwc"],f["fwe"],v["fwc"],v["fwe"],v["nc"]) < 0.95 or v["false_alarms"]>4):
        return -1.0
    return float(sum(0.65*f[k]+0.35*v[k] for k in WEAK)/3)


def main():
    if FROZEN.exists() or (OUT/"test.npz").exists():
        raise FileExistsError("Refusing to reselect after freezing or seeing evaluation data")
    candidates = {}
    for name in ("candidates","smooth"):
        candidates.update(json.loads((DEV/(name+".json")).read_bytes()))
    chosen = {}
    for key, prefix in [("primary",""),("original_channels","nine_"),("score_smoothing","thermal_")]:
        eligible = {k:quality(v) for k,v in candidates.items() if k.startswith(prefix)}
        winner = max(eligible,key=eligible.get)
        if eligible[winner] < 0:
            raise ValueError("No eligible configuration")
        chosen[key] = {"key":winner,"threshold":candidates[winner]["validation"]["threshold"],
                       "development_score":eligible[winner]}
    files = [*DEV.glob("*.joblib"), *DEV.glob("*.json"), *Path(__file__).parent.glob("*.py")]
    write_json(FROZEN, {"version":"rp1043-physics-v2", "features":FIELDS,"primary_metric":"equal mean of rl,ro,cf recalls",
                       "secondary":["overall macro recall","healthy alarms","extra cf6","stress control and severe undercharge"],
                       "baseline":"lstm_flows_all_pumps_42_final", "choices":chosen,
                       "python":platform.python_version(), "versions":{k:version(k) for k in ("numpy","scikit-learn","joblib","xlrd")},
                       "file_hashes":{str(p.relative_to(HERE)):digest(p.read_bytes()) for p in files},
                       "cache_hashes":{k:digest((OUT/f"{k}.npz").read_bytes()) for k in ("train","validation")}})
    print(json.dumps(chosen,indent=2))


if __name__=="__main__":
    main()
