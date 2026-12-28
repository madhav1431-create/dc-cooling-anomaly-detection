"""Fit all four classifiers. Select by validation macro F1 and lock before scoring test runs."""
import argparse
import json
from pathlib import Path
import time
import importlib.metadata as meta

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from dataset import HERE
from diagnosis.recipe import (CLASSES, MODELS, SEED, OUT, HISTORY, SPLITS, MIN_SCORE, MIN_MARGIN,
                              targets, Preprocessor, history, scores, status)
from prepare import digest, write_json
from targeted.channels import FIELDS, load


def measure(y,p):
    pred = np.argmax(p,axis=1)
    counts = confusion_matrix(y,pred,labels=range(7))
    pr,re,f1,n = precision_recall_fscore_support(y,pred,labels=range(7),zero_division=0)
    # Main test and validation have all classes. For limited stress sets report present classes only.
    keep = n>0
    per_class = {k:dict(precision=float(pr[i]),recall=float(re[i]),f1=float(f1[i]),support=int(n[i]),
                        correct=int(counts[i,i])) for i,k in enumerate(CLASSES)}
    return dict(accuracy=accuracy_score(y,pred),precision=float(pr[keep].mean()),
                recall=float(re[keep].mean()),f1=float(f1[keep].mean()),confusion=counts.tolist(),
                per_class=per_class)


def fit_lstm(x, y, weights, validation, vy):
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    seq = history(*x)
    model = keras.Sequential([keras.Input((HISTORY,seq.shape[-1])),
        keras.layers.Masking(mask_value=-99.),keras.layers.LSTM(48),
        keras.layers.Dropout(.2),keras.layers.Dense(24,activation="relu"),
        keras.layers.Dense(7,activation="softmax")])
    model.compile(optimizer=keras.optimizers.Adam(.002,clipnorm=1.),loss="sparse_categorical_crossentropy")
    best=-1.
    rng=np.random.default_rng(SEED)
    log=[]
    for epoch in range(1,31):
        ix=rng.permutation(len(y))
        for i in range(0,len(y),96):
            b=ix[i:i+96]
            model.train_on_batch(seq[b],y[b],sample_weight=weights[b])
        val=measure(vy,scores("lstm",model,validation))["f1"]
        log.append(val)
        print("LSTM epoch",epoch,round(val,5),flush=True)
        if val>best:
            best=val
            chosen=epoch
            snapshot=model.get_weights()
        if epoch-chosen>=6:
            break
    model.set_weights(snapshot)
    return model,dict(epochs=len(log),chosen_epoch=chosen,validation_macro_f1=log)


def load_model(folder,key):
    if key=="lstm":
        from tensorflow import keras
        return keras.models.load_model(folder/"lstm.keras",compile=False)
    if key=="xgb":
        model=XGBClassifier(n_jobs=2)
        model.load_model(folder/"xgb.ubj")
        return model
    return joblib.load(folder/(key+".joblib"))


def snapshot(folder,part,d,values):
    np.savez_compressed(folder/(part+".npz"),**{k:d[k] for k in ("run","family","row","segment")},
                        y=targets(d),**values)


def train(folder):
    folder.mkdir(parents=True,exist_ok=False)
    tr,va=load("train"),load("validation")
    splits = {k:sorted(map(str,set(d["run"]))) for k,d in (("train",tr),("validation",va))}
    if set(splits["train"]) & set(splits["validation"]):
        raise ValueError("Shared recording")
    y,vy=targets(tr),targets(va)
    prep=Preprocessor().fit(tr)
    x=prep.transform(tr)
    validation=prep.transform(va)
    joblib.dump(prep,folder/"reference.joblib",compress=3)
    weights=compute_sample_weight("balanced", y).astype(np.float32)
    settings=dict(n_estimators=300,max_features="sqrt",min_samples_leaf=3,random_state=SEED,n_jobs=2)
    models={"rf":RandomForestClassifier(**settings),"extra":ExtraTreesClassifier(**settings),
            "xgb":XGBClassifier(objective="multi:softprob",num_class=7,eval_metric="mlogloss",n_estimators=140,
                max_depth=4,learning_rate=.075,subsample=.85,colsample_bytree=.7,reg_lambda=3.,
                min_child_weight=3.,tree_method="hist",n_jobs=2,random_state=SEED)}
    metrics, values, elapsed = {}, {}, {}
    for key in MODELS:
        print("Fitting",key,flush=True)
        start=time.monotonic()
        if key=="lstm":
            model,log=fit_lstm(x,y,weights,validation,vy)
            model.save(folder/"lstm.keras")
        else:
            model=models[key].fit(x[0],y,sample_weight=weights)
            if key=="xgb":
                model.save_model(folder/"xgb.ubj")
            else:
                joblib.dump(model,folder/(key+".joblib"),compress=3)
        elapsed[key]=round(time.monotonic()-start,3)
        p=scores(key,model,validation)
        values[key]=p
        metrics[key]=measure(vy,p)
        print(key,metrics[key]["accuracy"],metrics[key]["f1"],flush=True)
    chosen=max(MODELS,key=lambda k:(metrics[k]["f1"],metrics[k]["accuracy"]))
    snapshot(folder,"validation",va,values)
    lock=dict(selected=chosen,selection="highest validation seven-class macro F1, accuracy breaks ties",
              threshold=MIN_SCORE,margin=MIN_MARGIN,seed=SEED,classes=CLASSES,columns=FIELDS,
              splits=splits,training_windows=len(y),validation=metrics,lstm=log,seconds=elapsed,
              versions={k:meta.version(k) for k in ("numpy","scikit-learn","tensorflow","xgboost","joblib")},
              files={p.name:digest(p.read_bytes()) for p in folder.iterdir() if p.is_file()},
              source={p.relative_to(HERE).as_posix():digest(p.read_bytes()) for p in
                     (HERE/"diagnosis/recipe.py",HERE/"diagnosis/train.py",HERE/"targeted/physics.py")})
    write_json(folder/"locked.json",lock)
    print("Validation winner",chosen,flush=True)


def evaluate(folder):
    lock=json.loads((folder/"locked.json").read_bytes())
    for root,items in ((folder,lock["files"]),(HERE,lock["source"])):
        for k,sha in items.items():
            if digest((root/k).read_bytes())!=sha:
                raise ValueError("Locked input changed "+k)
    prep=joblib.load(folder/"reference.joblib")
    models={k:load_model(folder,k) for k in MODELS}
    results=dict(classes=CLASSES,selected=lock["selected"],splits=lock["splits"],metrics={},
                 lock_sha256=digest((folder/"locked.json").read_bytes()),score_files={})
    seen=set(sum(lock["splits"].values(),[]))
    for part in SPLITS:
        d=load(part)
        names=set(map(str,d["run"]))
        if part!="validation" and seen & names:
            raise ValueError("Repeated experiment in "+part)
        seen |= names
        results["splits"][part]=sorted(names)
        xy=prep.transform(d)
        values={k:scores(k,model,xy) for k,model in models.items()}
        results["metrics"][part]={k:measure(targets(d),p) for k,p in values.items()}
        if part=="validation":
            with np.load(folder/"validation.npz",allow_pickle=False) as a:
                for k,p in values.items():
                    np.testing.assert_allclose(a[k],p,atol=2e-6,rtol=1e-6)
        else:
            snapshot(folder,part,d,values)
        results["score_files"][part]=digest((folder/(part+".npz")).read_bytes())
        print(part,{k:round(m["f1"],5) for k,m in results["metrics"][part].items()},flush=True)
    write_json(folder/"results.json",results)


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("stage",choices=["train","evaluate","both"])
    args.add_argument("--output",type=Path,default=OUT)
    a=args.parse_args()
    if a.stage!="evaluate":
        train(a.output)
    if a.stage!="train":
        evaluate(a.output)
