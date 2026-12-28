"""Independently verify source alignment, alarm counting, holdout integrity and causal inference."""
import json
import joblib
import numpy as np

from dataset import HERE, select
from improvement.data import FROZEN, load
from improvement.develop import fold, PAIRS, DEV
from improvement.persistence import evidence, features
from improvement.signals import causal, WEAK
from prepare import digest
from quality.check_metrics import compare, recalculate, check

ROOT = FROZEN.parent


def read(p):
    return json.loads(p.read_bytes())


def main():
    frozen = read(FROZEN)
    for name, sha in read(ROOT/"complete.json").items():
        check(digest((ROOT/name).read_bytes())==sha, f"Changed {name}")
    for name, sha in frozen["file_hashes"].items():
        check(digest((HERE/name).read_bytes())==sha, f"Changed {name}")
    base = HERE/"experiments"/"rp1043-mild-v1"/frozen["baseline"]
    for name, sha in read(base/"complete.json")["outputs"].items():
        check(digest((base/name).read_bytes())==sha, f"Changed baseline {name}")
    all_data = {k:load(k) for k in ("train","validation","test","extra","stress")}
    seen, sequences = set(),set()
    for part,d in all_data.items():
        names=set(d["run"])
        check(seen.isdisjoint(names),"run overlap")
        seen.update(names)
        for x in d["x"]:
            sig=digest(x[:,:9].tobytes())
            check(sig not in sequences,"identical baseline sequence")
            sequences.add(sig)
        for run in names:
            rows=d["row"][d["run"]==run]
            check((np.diff(rows)>=24).all(), "overlap inside "+run)
        dt = np.diff(d["time_s"],axis=1)
        check(((dt>=5)&(dt<=15)).all(),"time gap")
    check(len(seen)==38 and len(sequences)==8020,"inventory")
    for i in range(len(PAIRS)):
        a,b,c=fold(all_data["train"],i)
        groups=[set(u["run"]) for u in (a,b,c)]
        check(sum(map(len,groups))==len(set.union(*groups))==19,"fold separation")
        check(not b["y"].any() and set(c["family"]) >= set(WEAK), "invalid fold")
    print("38 distinct runs, 8020 unique windows, all 4 development folds disjoint")
    results=read(ROOT/"results.json")
    for key,result in results.items():
        th = (read(base/"settings.json")["threshold"] if key=="baseline" else frozen["choices"][key]["threshold"])
        for part in ("validation","test","extra","stress"):
            target=ROOT/key
            if key=="baseline":
                target=base if part!="stress" else ROOT/"original_stress"
            d=all_data[part]
            with np.load(target/f"{part}_scores.npz",allow_pickle=False) as f:
                saved={k:f[k] for k in f.files}
            for name in ("run","segment","row","family","y","level_code"):
                np.testing.assert_array_equal(d[name],saved[name])
            np.testing.assert_array_equal(d["time_s"][:,0],saved["start_s"])
            np.testing.assert_array_equal(d["time_s"][:,-1],saved["end_s"])
            s=saved["score"]
            check(np.isfinite(s).all(),"invalid score")
            if part=="validation":
                cal=s[d["y"]==0]
                check(len(cal)==422 and sorted(cal)[-5]==th and sum(cal>th)<=4,"calibration")
            alarms=s>th
            np.testing.assert_array_equal(alarms,saved["alarm"])
            compare(result[part],recalculate(saved,alarms),key+" "+part)
            compare(result[part],read(target/f"{part}_metrics.json"),key+" saved "+part)
        target=result["test"]["by_fault"]
        mean=sum(target[k]["flagged"]/target[k]["windows"] for k in WEAK)/3
        compare(result["comparison"]["target_mean"],mean,key+" macro")
        check(sum(target[k]["flagged"] for k in WEAK)==result["comparison"]["target_count"], "target count")
        print("Verified all four partitions for",key)
    # Check the primary saved model independently of the scoring loop.
    bank=joblib.load(DEV/"smooth.joblib")
    check(frozen["choices"]["primary"]["key"]=="smooth_trees_0.15","unexpected selected detector")
    d=all_data["test"]
    def score(data):
        x=features(evidence(bank["ref"],data),data,0.15)
        return bank["bank"][0.15]["trees"].predict_proba(x)[:,1]
    full=score(d)
    with np.load(ROOT/"primary"/"test_scores.npz",allow_pickle=False) as f:
        np.testing.assert_allclose(full,f["score"],atol=1e-14,rtol=1e-14)
    for k in (1,43,209,510,1267):
        np.testing.assert_allclose(score(select(d,slice(0,k))), full[:k],atol=1e-13,rtol=1e-13)
    # Segment resets, noncontiguous rows and a different experiment must reset the filter.
    sample=dict(run=np.array(list("aaaab")),row=np.array([2,26,50,98,122]),segment=np.array([0,0,1,1,1]))
    np.testing.assert_allclose(causal(sample,np.arange(5.),0.15),[0,.15,2,3,4])
    print("Primary model reload, no future influence, clock and run resets verified.")


if __name__=="__main__":
    main()
