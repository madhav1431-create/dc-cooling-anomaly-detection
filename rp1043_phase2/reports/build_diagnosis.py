"""Generate the fault-classification chart and two reusable result files from the audited replay."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = Path(__file__).resolve().parent


def build():
    replay = json.loads((BASE.parent / "dashboard/viewer/dist/runs.json").read_bytes())
    d = replay["diagnosis"]
    study = BASE.parent / "experiments/rp1043-diagnosis"
    lock = json.loads((study / "locked.json").read_bytes())
    result = json.loads((study / "results.json").read_bytes())
    # Recreate only the historical four-way baseline. The follow-up has a separate report.
    keys = list(result["metrics"]["test"])
    d = {k:v for k,v in d.items() if k not in ("default","thermal_choice","evidence_labels")}
    d["models"] = {k:d["models"][k] for k in keys}
    for field in ("metrics","shown"):
        d[field] = {part:{k:row[k] for k in keys} for part,row in d[field].items()}
    assert d["metrics"] == result["metrics"] and d["selected"] == lock["selected"]
    meta = {k: lock[k] for k in ("training_windows", "seed", "versions", "columns", "lstm")}
    meta.update(splits=result["splits"], lock_sha256=result["lock_sha256"])
    (BASE/"diagnosis.json").write_text(json.dumps(dict(**d, experiment=meta), indent=2) + "\n", encoding="utf-8")
    fields = ("accuracy", "precision", "recall", "f1")
    counts = ("confirmed", "identified", "uncertain", "correct", "wrong", "fault_windows")
    with (BASE/"diagnosis.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["split","model","default","windows","classes_present","accuracy","macro_precision",
                      "macro_recall","macro_f1", *counts, "correct_names_per_fault_window"])
        for part, scores in d["metrics"].items():
            for key, v in scores.items():
                s = d["shown"][part][key]
                n = sum(map(sum,v["confusion"]))
                classes = len(s["by_class"])
                out.writerow([part,d["models"][key],key==d["selected"],n,classes,
                              *(f"{v[k]:.8f}" if classes==7 or k=="accuracy" else "" for k in fields),
                              *(s[c] for c in counts), f"{s['correct']/s['fault_windows']:.8f}"])

    navy, text, muted = "#112944", "#234364", "#526982"
    teal, blue, amber, cloud = "#007F76", "#2A5BCD", "#B24A27", "#DFE7F4"
    fig, (left, right) = plt.subplots(1,2, figsize=(13.2,6.0), gridspec_kw={"width_ratios":[1,1.1]})
    fig.subplots_adjust(left=.13, right=.965, bottom=.221, top=.65, wspace=.18)
    fig.text(.037,.91,"CHILLERSCOPE     /     ASHRAE RP-1043                                       FAULT CLASSIFICATION",color=blue,weight="bold",size=10)
    fig.text(.035,.819,"The best model depends on what you measure",color=navy,weight="bold",size=23)
    fig.text(.036,.759,"Extra Trees led validation. XGBoost led on mild faults. LSTM gave the most correct names after confirmation.",size=12,color=text)
    left.set_title("Macro F1 across seven classes",loc="left",fontsize=13,color=navy,weight="bold",pad=15)
    right.set_title("What the dashboard displayed",loc="left",fontsize=13,color=navy,weight="bold",pad=15)
    keys = sorted(d["models"],key=lambda k:-d["metrics"]["validation"][k]["f1"])
    for i,k in enumerate(keys):
        val, test = [100*d["metrics"][p][k]["f1"] for p in ("validation","test")]
        left.plot([test,val],[i,i],lw=3,color=cloud,zorder=1)
        left.scatter([test,val],[i,i],color=[teal,blue],s=70,zorder=2)
        for score,color,dx,align in ((val,blue,.8,"left"),(test,teal,-.8,"right")):
            left.text(score+dx,i,f"{score:.2f}%",ha=align,va="center",color=color,fontsize=10,weight="bold")
        s = d["shown"]["test"][k]
        assert s["correct"]+s["wrong"]+s["uncertain"]==s["confirmed"]
        start=0
        for count,color,fg in [(s["correct"],teal,"white"),(s["uncertain"],cloud,navy)]:
            right.barh(i,count,left=start,color=color,height=.50)
            right.text(start+count/2,i,str(count),ha="center",va="center",color=fg,weight="bold",size=11)
            start+=count
        right.barh(i,s["wrong"],left=start,color=amber,height=.50)
        right.text(s["confirmed"]+25,i,f"{s['wrong']} wrong",color=amber if s["wrong"] else muted,weight="bold",va="center",size=10)
    left.set_xlim(73,106)
    left.set_yticks(range(4),[d["models"][k] for k in keys],size=11,color=navy,weight="bold")
    right.set_xlim(0,1285)
    right.set_yticks([])
    for ax in (left,right):
        ax.set_ylim(3.5,-.5)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        for y in (.5,1.5,2.5):
            ax.axhline(y,color="#EDF2F9")
    for ax,items,mark in ((left,[(teal,"Main test"),(blue,"Validation")],"o"),
                          (right,[(teal,"Correct"),(cloud,"Uncertain"),(amber,"Wrong")],"s")):
        handles=[Line2D([],[],ls="none",marker=mark,color=c,markersize=9,label=t) for c,t in items]
        ax.legend(handles=handles,loc="upper left",bbox_to_anchor=(-.03,0),frameon=False,
                  ncol=len(items),columnspacing=1.5,handletextpad=.2,labelcolor=text,fontsize=10)
    fig.text(.036,.082,"Left   ·   Top prediction on every window, before warning checks. Validation used 1,690 windows and the main test used 1,689.",size=10,color=muted)
    fig.text(.036,.042,"Right   ·   The same 1,058 confirmed test windows for each model. Adjacent windows may belong to one incident. All data came from one chiller.",size=10,color=muted)
    fig.savefig(BASE/"diagnosis.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    build()
