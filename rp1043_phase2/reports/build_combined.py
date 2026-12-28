"""Build the comparison and verify the published dashboard counts, without raw data."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def build():
    data=json.loads((HERE.parent/"dashboard/viewer/dist/runs.json").read_bytes())
    diag=data["diagnosis"]
    out=[]
    for run in data["runs"]:
        family=run["family"]
        for k,name in diag["models"].items():
            count=dict(split=run["split"],run=run["id"],condition=family,model=name,windows=len(run["windows"]),
                       confirmed=0,correct_top=0,correct_names=0,wrong_names=0,uncertain=0)
            for w in run["windows"]:
                q=w["diagnosis"] if k==diag["selected"] else w["alternatives"][k]
                correct=int(diag["classes"][q["top"]]==family)
                count["correct_top"]+=correct
                count["confirmed"]+=int(w["confirmed"])
                if q["status"]=="identified":
                    count["correct_names"]+=correct
                    count["wrong_names"]+=1-correct
                count["uncertain"]+=int(q["status"]=="uncertain")
            assert count["confirmed"]==sum(count[c] for c in ("correct_names","wrong_names","uncertain"))
            out.append(count)
    with (HERE/"combined.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=out[0].keys())
        writer.writeheader()
        writer.writerows(out)
    for part,group in diag["shown"].items():
        for k,score in group.items():
            subset=[r for r in out if r["split"]==part and r["model"]==diag["models"][k]]
            for a,b in (("correct_names","correct"),("wrong_names","wrong"),("uncertain","uncertain"),("confirmed","confirmed")):
                assert sum(r[a] for r in subset)==score[b]
    (HERE/"combined.json").write_text(json.dumps(diag,indent=2)+"\n",encoding="utf8")
    fig,ax=plt.subplots(figsize=(11.6,4.8))
    fig.subplots_adjust(left=.259,right=.888,top=.679,bottom=.275)
    navy="#142d49"
    fig.text(.037,.89,"CHILLERSCOPE    /    ASHRAE RP-1043",fontsize=10,color="#2856c7",weight="bold")
    fig.text(.035,.786,"More confirmed alarms received the right fault name",weight="bold",fontsize=19,color=navy)
    colors=["#3465c4","#007967","#e3a857","#e4eaf2"]
    labels=["Original correct names","Additional correct names","Still uncertain","No confirmation"]
    for i,(part,c,label) in enumerate([("test","rl","10% undercharge"),("test","cf","12% fouling"),("extra","cf","6% fouling")]):
        s=diag["shown"][part]
        a,b=[s[k]["by_class"][c] for k in ("extra","combined")]
        assert a["wrong"]==b["wrong"]==0
        n=b["windows"]
        vals=[a["correct"],b["correct"]-a["correct"],b["uncertain"],n-b["confirmed"]]
        start=0
        for j,v in enumerate(vals):
            ax.barh(i,v/n,left=start,height=.54,color=colors[j],label=labels[j] if i==0 else None)
            if v/n>.06:
                ax.text(start+v/n/2,i,("+" if j==1 else "")+str(v),va="center",ha="center",
                        color="white" if j<2 else navy,weight="bold",size=11)
            start+=v/n
        ax.text(-.034,i,label,ha="right",va="center",color=navy,size=11,weight="bold")
        ax.text(1.018,i,f'{b["correct"]} / {n}',va="center",color=navy,size=11,weight="bold")
    ax.axis("off")
    ax.set_xlim(0,1)
    ax.set_ylim(2.5,-.5)
    ax.legend(loc="upper center",bbox_to_anchor=(.397,-.04),ncol=4,fontsize=9.8,frameon=False,handlelength=1.2,columnspacing=1.4)
    fig.text(.036,.076,"Each bar represents one lab run. The numbers on the right count correct names across all windows in that run.",color=navy,fontsize=10)
    fig.text(.036,.035,"The 6% run improved from 2 to 5. All results reuse one research chiller. A separate healthy stress run produced four wrong names.",color=navy,fontsize=10)
    fig.savefig(HERE/"combined.png",dpi=140,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    build()
