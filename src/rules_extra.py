"""Exploratory long O implications and held-out class checks for W."""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
from caspailleur.base_functions import extension
from .fca import incidence_columns, implications, extent
from .symbolic import labels
from .train import ACTS
from .evaluate import dump

OUT=Path("build")


def long_implications(ctx, test):
    """For frequent complete codes, drop redundant literals for one conclusion."""
    cols=incidence_columns(ctx)
    freq, cnt=np.unique(ctx,axis=0,return_counts=True)
    order=np.argsort(-cnt,kind="stable")
    found={}
    names=labels(ctx.shape[1]//2)
    for i in order[:120]:
        if cnt[i]<20:
            break
        full=tuple(np.flatnonzero(freq[i]))
        for target in full:
            premise=tuple(j for j in full if j!=target)
            e=extension(premise,cols)
            if (e & ~cols[target]).any():
                continue
            for j in premise:
                subset=tuple(k for k in premise if k!=j)
                e=extension(subset,cols)
                if not (e & ~cols[target]).any():
                    premise=subset
            if len(premise)>4:
                found[(premise,target)]=extension(premise,cols).count()
    result=[]
    for (p,q),n in sorted(found.items(),key=lambda v:(-v[1],len(v[0][0]),v[0])):
        a,b=extent(test,p),test[:,q]
        result.append({"premise":[names[j] for j in p],"conclusion":[names[q]],
                       "n_train":n,"support_train":n/len(ctx),"confidence_train":1.,
                       "n_test":int(a.sum()),"support_test":float((a&b).mean()),
                       "confidence_test":float((a&b).sum()/a.sum()) if a.any() else None})
    return result


def main():
    d=np.load(OUT/"splits.npz")
    for act in ACTS:
        v=np.load(OUT/"models"/f"{act}_17_symbolic.npz")
        o,w=v["O_D"],v["W_D"]
        sem=json.loads((OUT/f"{act}_semantics.json").read_text())
        indices={name:i for i,name in enumerate(d["classes"])}
        w_disc,w_hold=[w[[indices[x] for x in sem[k]]] for k in ("discovery_classes","holdout_classes")]
        dump(f"{act}_rules_supplement.json",{
            "O_long":long_implications(o[d["train"]],o[d["test"]]),
            "W_class_holdout":implications(w_disc,"W",w_hold),
            "W_evaluation_note":"test fields here refer to 10 held-out class descriptions, not held-out images or unseen classes of the MLP"})
        print(act,flush=True)

if __name__=="__main__":
    main()
