"""Create the project comparison figure directly from the verified scores."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from improvement.data import FROZEN

results=json.loads((FROZEN.parent/"results.json").read_bytes())
fig = plt.figure(figsize=(12,6.75), facecolor="#ffffff")
ink, teal, muted, light, accent = "#122F44", "#006858", "#4D6275", "#E0E9EB", "#AC4D22"
def label(x,y,t,s=11,b=False,c=ink):
    fig.text(x,y,t,fontsize=s,color=c,weight="bold" if b else "normal",ha="left",va="center")
label(.055,.94,"RP-1043    /    MILD FAULT DETECTION                                      632 WINDOWS   •   3 EXPERIMENTS",10,True,teal)
label(.055,.855,"The largest gain was in refrigerant overcharge",22,True)
label(.055,.785,"Share of approximately four-minute fault windows flagged by each model",12,False,muted)
ax=fig.add_axes([.275,.30,.66,.36])
groups=[("rl","Low charge"),("ro","Overcharge"),("cf","Condenser fouling")]
for i,(f,title) in enumerate(groups):
    y=2-i
    b=results["baseline"]["test"]["by_fault"][f]
    p=results["primary"]["test"]["by_fault"][f]
    ax.text(-.032,y+.03,title,ha="right",va="center",fontsize=12,color=ink,weight="bold")
    ax.text(-.032,y-.22,f'{p["windows"]} windows',ha="right",va="center",fontsize=10,color=muted)
    for r,off,color in [(b,.14,"#8BA0B4"), (p,-.14,teal)]:
        v=r["recall"]
        ax.barh(y+off,v,height=.225,color=color,zorder=3)
        ax.text(v+.012,y+off,f"{v:.1%}",va="center",fontsize=11,weight="bold",
                color=ink if r is b else teal)
ax.set_xlim(0,1)
ax.set_ylim(-.5,2.5)
ax.set_xticks([0,.25,.5,.75,1])
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.set_yticks([])
ax.tick_params(axis="x",colors=muted,length=0,pad=7,labelsize=10)
ax.grid(axis="x",color=light,lw=.8)
for s in ax.spines.values():s.set_visible(False)
label(.275,.706,"■",17,True,"#8BA0B4")
label(.30,.706,"Original supervised LSTM",10.5,True)
label(.565,.706,"■",17,True,teal)
label(.59,.706,"Selected Extra Trees model",10.5,True)
fig.add_artist(plt.Line2D([.055,.95],[.207,.207],transform=fig.transFigure,color=light))
label(.055,.157,"Healthy windows flagged",11,True)
label(.305,.157,"Main test    2 → 0 of 423",11,True,teal)
label(.62,.157,"Reversed operating order    6 → 10 of 213",11,True,accent)
label(.055,.090,"Each mild fault has one previously evaluated run on the same laboratory chiller. Results may change on other equipment.",10,False,muted)
label(.055,.050,"The separate 6% fouling test got worse. The original model caught 17 of 208 windows and the selected model caught 1.",10,False,muted)
fig.savefig(FROZEN.parents[2]/"reports"/"improvement.png",dpi=135)
plt.close(fig)
