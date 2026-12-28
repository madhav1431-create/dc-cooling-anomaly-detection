"""Lock the comparison before evaluating the previously studied benchmark."""
import json
from importlib.metadata import version
from pathlib import Path
import platform
from targeted.channels import CACHE, HERE, ROOT, LOCK, FIELDS
from prepare import digest,write_json

DEV=ROOT/"development"


def rank(r):
    f,v=r["cv"],r["validation"]
    if (f["fpr"]>.02 or max(a["fpr"] for a in r["folds"])>.04 or v["fp"]>4
        or min(f["fwc"],f["fwe"],v["fwc"],v["fwe"])<.95
        or min(f["ro"],v["ro"],v["nc"])<.90):
        return None
    # Reward both faults. A weak result on one cannot be hidden by the other.
    def pair(a):
        x,y=a["rl"],a["cf"]
        return (x+y)/4+min(x,y)/2
    return .70*pair(f)+.30*pair(v)-.75*f["fpr"]


def run():
    if LOCK.exists() or (CACHE/"test.npz").exists():
        raise FileExistsError("Refusing to select after evaluation")
    records={}
    for group in ("local","combined"):
        for k,r in json.loads((DEV/(group+".json")).read_bytes()).items():
            records[group+"/"+k]=r
    ranks={k:rank(r) for k,r in records.items() if rank(r) is not None}
    print("Eligible",sorted(ranks.items(),key=lambda p:-p[1]))
    if not ranks:
        raise ValueError("No eligible setting")
    primary=max(ranks,key=ranks.get)
    options={"primary":primary}
    other = "local" if primary.startswith("combined/") else "combined"
    alt=[k for k in ranks if k.startswith(other+"/") and not k.startswith("combined/original")]
    if alt:
        options["alternative"]=max(alt,key=ranks.get)
    # Report the standalone 9-sensor control irrespective of the ranking.
    options["control"]="combined/original:0.12"
    chosen={role:{"name":name,"threshold":records[name]["validation"]["threshold"],
                   "rank":ranks.get(name)} for role,name in options.items()}
    files=[*DEV.glob("*"),*Path(__file__).parent.glob("*.py"),
           *[CACHE/f"{s}.{e}" for s in ("train","validation") for e in ("json","npz")],
           HERE/"improvement"/"signals.py", HERE/"evaluation.py", HERE/"protocol.json"]
    write_json(LOCK,dict(protocol="rp1043-targeted-v3",columns=FIELDS,choices=chosen,settings=len(records),
                         eligible=ranks,versions={k:version(k) for k in ("numpy","scikit-learn","joblib")},
                         python=platform.python_version(),seed=42,
                         hashes={p.relative_to(HERE).as_posix():digest(p.read_bytes()) for p in files}))
    print(json.dumps(chosen,indent=2))


if __name__=="__main__":
    run()
