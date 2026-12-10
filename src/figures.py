"""Reproducible vector diagrams and summary plots."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import networkx as nx
from .train import ACTS
from .fca import concept_rows, covers, named
from .symbolic import labels

OUT = Path("build")
VIZ = OUT/"figures"
INK = "#14283a"
TEAL = "#006c67"
GOLD = "#b65727"
GRAY = "#507086"
BLUE = "#375979"
PAPER = "#f4f9fa"
COLORS = [TEAL,GOLD,BLUE]
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,
                     "xtick.color":INK,"ytick.color":INK,"axes.edgecolor":"#b9ccd1","svg.fonttype":"none"})


def save(fig, path):
    fig.savefig(VIZ/(path+".png"),dpi=170,bbox_inches="tight",facecolor=fig.get_facecolor(),pad_inches=.10)
    plt.close(fig)


def lattice(act, kind, choice, mode="main", obj=None):
    if obj is None:
        obj=json.loads((OUT/f"{act}_{kind}_{mode}.json").read_text())
    nodes=obj["nodes"]
    graph=nx.DiGraph()
    graph.add_nodes_from(range(len(nodes)))
    graph.add_edges_from([(e["parent"],e["child"]) for e in obj["edges"]])
    pos={}
    for level, layer in enumerate(nx.topological_generations(graph)):
        layer=sorted(layer,key=lambda j:(np.mean([pos[k][0] for k in graph.predecessors(j)]) if graph.in_degree(j) else 0,j))
        for x,j in zip(np.linspace(-.9,.9,len(layer)) if len(layer)>1 else [0],layer):
            pos[j]=(x,-level)
    nlev = -min(p[1] for p in pos.values())+1
    maxrow = max(sum(p[1]==y for p in pos.values()) for y in set(p[1] for p in pos.values()))
    fig,ax=plt.subplots(figsize=(max(10,1.15*maxrow),max(3.2,1.25*nlev+.65)))
    for e in obj["edges"]:
        i,j=e["parent"],e["child"]
        xx,yy=zip(pos[i],pos[j])
        color=GRAY if e["global_cover"] else GOLD
        ax.plot(xx,yy,color=color,lw=1.1,alpha=.72,ls="-" if e["global_cover"] else "--",zorder=1)
        if maxrow<10:
            ax.text(.38*xx[0]+.62*xx[1],.38*yy[0]+.62*yy[1],f'{e["support_ratio"]:.2f}',
                   ha="center",va="center",fontsize=6,color=color,zorder=2,
                   bbox=dict(fc="white",ec="none",alpha=.85,pad=.2))
    for j,item in enumerate(nodes):
        txt=item["intent"]
        lines=[" ".join(txt[k:k+3]) for k in range(0,len(txt),3)] or ["∅"]
        t=f'C{j} · '+str(item["n"])
        label="\n".join([t,*lines])
        ax.text(*pos[j],label,fontsize=7.6,ha="center",va="center",zorder=4,linespacing=1.1,
                color="white" if j==0 else INK,bbox=dict(boxstyle="round,pad=.36",
                fc=TEAL if j==0 else PAPER,ec=TEAL,lw=1))
    ax.set(xlim=(-1.08,1.08),ylim=(-nlev+.48,.48))
    ax.axis("off")
    fig.text(.05,.96,f"{act.upper()}  /  {kind}  /  {choice}"+(f"  /  {mode}" if mode!="main" else ""),
             fontsize=18,weight="bold",ha="left",va="top")
    fig.text(.05,.045,"Узлы — замкнутые интенты и размер экстента. Пунктир — покрытие только во фрагменте. "
             "Вес ребра — доля экстента родителя.",fontsize=8,ha="left")
    fig.subplots_adjust(left=.025,right=.975,bottom=.15,top=.81)
    save(fig,f"lattice_{act}_{kind}_{mode}")


def main():
    VIZ.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(OUT/"threshold_survey.csv").query("split == 'test'")
    choice=json.loads((OUT/"choices.json").read_text())
    ds=np.load(OUT/"splits.npz")
    fig,ax=plt.subplots(figsize=(10.2,3.8))
    count=[np.bincount(ds["y"][ds[k]],minlength=50) for k in ("train","val","test")]
    idx=np.argsort(np.sum(count,axis=0))[::-1]
    stacked=np.zeros(50)
    for k,color,a in zip(("Train","Validation","Test"),COLORS,count):
        ax.bar(np.arange(50),a[idx],bottom=stacked,color=color,label=k,width=.82)
        stacked+=a[idx]
    ax.set(xlabel="Классы по убыванию численности",ylabel="Изображения",xticks=[])
    ax.legend(ncol=3,loc="upper right",frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    save(fig,"class_distribution")
    use = ["zero","mean","median","neuron_median","contrast_mi"]
    pretty=["Ноль","Среднее","Медиана","Медиана / нейрон","Contrast-MI"]
    fig,axes=plt.subplots(1,3,figsize=(11.2,4.0),sharey=True)
    for ax,tag,title in zip(axes,["symbolic_1nn","symbolic_tree","W_hamming_1nn"],
              ["1-NN на Oᴅ","Дерево на Oᴅ","Ближайший класс Wᴅ"]):
        z=s[s.surrogate==tag]
        for act,col in zip(ACTS,COLORS):
            g=z[z.activation==act].groupby("scaling").micro.agg(["mean","std"]).reindex(use)
            ax.errorbar(np.arange(len(use)),100*g["mean"],yerr=100*g["std"],c=col,label=act.upper(),
                        marker="o",capsize=3,lw=1.9)
        ax.set_title(title,fontsize=12,weight="bold")
        ax.set_xticks(range(len(use)),pretty,rotation=29,ha="right",fontsize=8)
        ax.set_ylim(10,102)
        ax.set_yticks(range(20,101,20))
        ax.grid(axis="y",alpha=.28)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Micro fidelity, %")
    axes[2].legend(frameon=False,loc="lower right")
    fig.suptitle("Одинаковые пороги дают разный результат для разных активаций",weight="bold")
    fig.tight_layout()
    save(fig,"threshold_fidelity")
    for act in ACTS:
        for kind in ("O","W"):
            lattice(act,kind,choice[act]["17"]["winner"])
    # A zoom of the same W context. Choose four frequent literals carried by
    # a fixed class, then show all frequent closures of their pairs.
    from itertools import combinations
    bits=np.load(OUT/"models"/"tanh_17_symbolic.npz")["W_D"][:,:16]
    ctx,isets,rows=concept_rows(bits,"W")
    whale=int(np.flatnonzero(ds["classes"]=="killer+whale")[0])
    anchors=sorted(np.flatnonzero(ctx[whale]),key=lambda j:(-int(ctx[:,j].sum()),j))[:4]
    by_intent={r["intent"]:r for r in rows}
    keys=[min(isets,key=len)]
    for p in [*(tuple([a]) for a in anchors),*combinations(anchors,2)]:
        subset=ctx[:,list(p)].all(axis=1)
        if subset.any():
            q=frozenset(np.flatnonzero(ctx[subset].all(axis=0)))
            if q in by_intent and q not in keys:
                keys.append(q)
    focus=[by_intent[k] for k in keys]
    zoom={"nodes":[named(r,labels()) for r in focus],"edges":covers(focus,isets)}
    (OUT/"tanh_W_zoom.json").write_text(json.dumps(zoom,indent=2))
    lattice("tanh","W",choice["tanh"]["17"]["winner"],"zoom",zoom)
    st=pd.read_csv(OUT/"stability.csv")
    fig,ax=plt.subplots(figsize=(8,3.1))
    z=st.groupby(["axis","activation"]).intent_j_O.mean().unstack()
    groups=["training","threshold","bootstrap"]
    for i,(act,col) in enumerate(zip(ACTS,COLORS)):
        ax.bar(np.arange(3)+(i-1)*.23,z.loc[groups,act],width=.21,label=act.upper(),color=col)
    ax.set_xticks(range(3),["Переобучение","Сдвиг порога","Bootstrap"])
    ax.set(ylim=(0,1.03),ylabel="Средний Jaccard интентов Oᴅ")
    ax.legend(loc="upper left",ncol=3,frameon=False)
    ax.grid(axis="y",alpha=.24)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    save(fig,"stability")


if __name__=="__main__":
    main()
