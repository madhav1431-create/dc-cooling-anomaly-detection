"""Select one trend configuration on whole development runs. Exclude test, extra and stress."""
import numpy as np
from dataset import HERE
from diagnosis.recipe import starts
from early.cache import baseline,folds
from early.develop import measure
from early.trend import FOLDER,calibrate,extend
from evaluation import cutoff
from prepare import write_json,digest
from targeted.charge import DEST


def screen(ca,ev,a,b):
    t=cutoff(a)
    ref=measure(ev,b,t)
    rows={}
    for k in (.70,.80,.90,.95):
        for n in (6,12,24):
            limit=calibrate(a,t,starts(ca),k,n)
            for floor in (.60,.75,.90):
                cfg=dict(reference=k,span=n,limit=limit,floor=floor)
                np.testing.assert_array_equal(extend(a,t,starts(ca),cfg),a)
                trial=extend(b,t,starts(ev),cfg)
                met=measure(ev,trial,t)
                rows[f"{k}/{n}/{floor}"]=dict(config=cfg,metrics=met,
                       gain={c:met[c]-ref[c] for c in met})
    return rows


def main():
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    rows={}
    for key,tr,ca,ev in folds():
        a,b=baseline(key,tr,ca,ev)
        rows[key]=screen(ca,ev,a,b)
    ranks={}
    for key in rows["validation"]:
        group=[rows[str(i)][key] for i in range(4)]
        fp=[x["metrics"]["normal"] for x in group]
        if max(fp)>.04 or np.mean(fp)>.02:
            continue
        g={c:float(np.mean([x["gain"][c] for x in group])) for c in ("rl","cf","normal")}
        ranks[key]=dict(delta=g,score=.5*(g["rl"]+g["cf"])-3*g["normal"])
    if not ranks:
        raise ValueError("No eligible candidate")
    choice=max(ranks,key=lambda k:ranks[k]["score"])
    FOLDER.mkdir(parents=True)
    write_json(FOLDER/"development.json",dict(rows=rows,ranks=ranks))
    files=[HERE/name for name in ("early/cache.py","early/trend.py","early/develop.py",
           "early/select_trend.py","protocol.json","diagnosis/recipe.py")]+[DEST/"locked.json",FOLDER/"development.json"]
    record=dict(choice=choice,config=rows["validation"][choice]["config"],threshold=cutoff(a),
                eligible=len(ranks),delta=ranks[choice]["delta"],
                hashes={p.relative_to(HERE).as_posix():digest(p.read_bytes()) for p in files})
    print(choice,record["config"],len(ranks),record["delta"])
    write_json(FOLDER/"locked.json",record)


if __name__=="__main__":
    main()
