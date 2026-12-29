"""Audit false alarms and exact retention against the earlier optional trend detector."""
import csv
from collections import Counter
import numpy as np

from dataset import HERE
from early.challenges import rotations
from early.consistency import decisions
from early.controls import assemble,fixed,refits,read,REPORT
from early.evaluate import replay,metrics,VIEW
from early.holdout import mixed
from diagnosis.recipe import CLASSES,starts
from prepare import digest,write_json


def total(rows):
    fields=("n","previous","checked","episodes_before","episodes_after","confirmed_before",
            "confirmed_after","lost","changed_confirmations","added_removed")
    return {k:sum(r[k] for r in rows) for k in fields}


def compare(stream,design,legacy,data):
    rows=[]
    for key,d,base,t,bank,cfg in stream:
        # Only feed measurements and continuity fields into the filter.
        inputs={k:d[k] for k in ("x","row","segment","run","time_s")}
        old,reason=decisions(inputs,base,t,bank,cfg)
        blocked=reason!=""
        on=old>t
        if np.any(blocked&~on):
            raise ValueError("Screen changed a clear window")
        # GapPolicy uses a strict threshold. A withheld alert means clear to this policy only.
        info=dict(healthy_max=1.,flow_center=bank["center"])
        before,after=[replay(inputs,s,t,info) for s in (old,np.where(blocked,t,old))]
        raw=np.array([e.original.warning for e in after])
        np.testing.assert_array_equal(raw,on&~blocked)
        if any(p.original.bypass and not q.original.bypass for p,q in zip(before,after,strict=True)):
            raise ValueError("Bypass was lost")
        first=starts(inputs)
        ca=np.array([e.gap_confirmed for e in before])
        cb=np.array([e.gap_confirmed for e in after])
        a=on&(first|~np.r_[False,on[:-1]])
        b=raw&(first|~np.r_[False,raw[:-1]])
        for r in np.unique(d["run"]):
            ix=d["run"]==r
            ii=np.flatnonzero(ix)
            ok=bool((d["y"][ix]==0).all())
            row=dict(fold=key,run=str(r),healthy=ok,n=len(ii),previous=int(on[ix].sum()),checked=int(raw[ix].sum()),
                     episodes_before=int(a[ix].sum()),episodes_after=int(b[ix].sum()),
                     confirmed_before=int(ca[ix].sum()),confirmed_after=int(cb[ix].sum()),
                     lost=int((on[ix]&~raw[ix]).sum()),changed_confirmations=int((ca[ix]!=cb[ix]).sum()),
                     added_removed=int((blocked[ix]&(base[ix]<=t)).sum()),
                     filtered=(np.flatnonzero(blocked[ix])+1).tolist(),
                     reasons=dict(Counter(map(str,reason[ix&blocked]))))
            if design=="fixed":
                saved=legacy["runs"][r]
                if (np.flatnonzero(on[ix]&(base[ix]<=t))+1).tolist()!=saved["guarded_added"]:
                    raise ValueError("Added warnings changed")
                rec=next(v for v in data["runs"] if v["id"]==r)
                np.testing.assert_array_equal([w["warning"] for w in rec["windows"]],base[ix]>t)
                prob=np.asarray([w["alternatives"]["combined"]["scores"] for w in rec["windows"]])
                j=CLASSES.index(d["family"][ii[0]])
                row["before"]=metrics([before[i] for i in ii],prob,j)
                row["after"]=metrics([after[i] for i in ii],prob,j)
                if row["before"]!=saved["guarded"]:
                    raise ValueError("Original replay mismatch "+r)
            elif design in ("rotation","charge"):
                ref=(read(REPORT/"early_rotations.json")[int(key)-1] if design=="rotation"
                     else legacy["groups"][key])
                if row["previous"]!=ref["runs"][r]["guarded"]:
                    raise ValueError("Refit mismatch "+r)
            rows.append(row)
    return rows


def run():
    parts=assemble()
    legacy=read(REPORT/"early.json")
    data=read(VIEW)
    result={}
    for name,stream in [("fixed",fixed(parts)),("charge",refits(parts,"charge")),
                        ("rotation",refits(parts,"rotation")),("alternate",rotations(parts)),
                        ("mixed",mixed(parts)),("pairs",mixed(parts,pairs=True))]:
        rows=compare(stream,name,legacy,data)
        healthy=[r for r in rows if r["healthy"] and r["run"]!="normal b"]
        stress=[r for r in rows if r["run"]=="normal b"]
        faults=[r for r in rows if not r["healthy"]]
        if name!="fixed" and (len(set(r["run"] for r in healthy))!=12 or
                sum(r["n"] for r in healthy)!=(5074 if name=="alternate" else 2537)):
            raise ValueError("Unexpected control coverage")
        result[name]=dict(controls=total(healthy),reversed=total(stress),faults=total(faults),rows=rows)
        print(name,*[(k,[result[name][k][m] for m in
               ("previous","checked","episodes_before","episodes_after","confirmed_before","confirmed_after")])
               for k in ("controls","reversed","faults")],flush=True)
        if any(r["lost"] or r["changed_confirmations"] for r in faults):
            raise ValueError("Fault retention failed "+str([(r["fold"],r["run"],r["lost"]) for r in faults if r["lost"]]))
    out=dict(source=digest((HERE/"early/consistency.py").read_bytes()),studies=result)
    write_json(REPORT/"consistency.json",out)
    with (REPORT/"consistency.csv").open("w",encoding="utf8",newline="") as file:
        keys=[k for k in result["charge"]["rows"][0] if k not in ("reasons","filtered")]
        writer=csv.writer(file)
        writer.writerow(["study",*keys])
        for name,group in result.items():
            writer.writerows([name,*[row[k] for k in keys]] for row in group["rows"])


if __name__=="__main__":
    run()
