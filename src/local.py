"""Local LIME-style reference and faithful two-object model traces."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.linear_model import Ridge
from .data import load
from .model import MLP
from .train import ACTS
from .symbolic import scale, fit_symbolic, labels, literals
from .evaluate import read, get_thresholds, dump
from .fca import extent

OUT = Path("build")


def transformer(x):
    pp = np.load(OUT / "models" / "preprocess.npz")
    return (x - pp["mean"])/pp["scale"]


def load_mlp(act, seed=17):
    m = MLP(act)
    checkpoint = torch.load(OUT/"models"/f"{act}_{seed}.pt", map_location="cpu",weights_only=True)
    m.load_state_dict(checkpoint["state_dict"])
    return m.eval()


@torch.no_grad()
def local_scores(m, anchor, rng, n_fit=512, n_eval=256):
    # 32 contiguous 64-dimensional groups. Zero in standardized coordinates
    # equals the train mean. All approximations see the same evaluation masks.
    n = 32
    z = rng.binomial(1,.70,size=(n_fit+n_eval,n)).astype(np.float32)
    gx = np.repeat(z,64,axis=1)*anchor
    dx = (1-z).mean(axis=1)
    weights = np.exp(-dx/.25)
    o = m.hidden(torch.from_numpy(gx)).numpy()
    w = m.head.weight.detach().numpy()
    logits = o @ w.T + m.head.bias.detach().numpy()
    q = softmax(logits,axis=1)
    full = Ridge(alpha=1).fit(z[:n_fit],q[:n_fit],sample_weight=weights[:n_fit])
    idx = np.argsort(np.linalg.norm(full.coef_,axis=0))[-8:]
    est = Ridge(alpha=1).fit(z[:n_fit,idx],q[:n_fit],sample_weight=weights[:n_fit])
    approx = est.predict(z[n_fit:,idx])
    locus = est.predict(np.ones((1,len(idx))))[0].argmax()
    return o[n_fit:], logits[n_fit:].argmax(1), approx.argmax(1), weights[n_fit:], int(locus), idx


def traces(d,x,act,s,do,dw):
    o,w,b,y = read(act,s)
    tr,te = d["train"],d["test"]
    names = d["classes"]
    h = labels()
    ob,wb = scale(o,do),scale(w,dw)
    cc,ww = literals(ob[tr]), literals(wb)
    model = load_mlp(act,s)
    cases = []
    for c in (2,17):
        i = int(te[d["y"][te]==c][0])
        logits = o[i] @ w.T + b
        top = np.argsort(logits)[::-1]
        k, runner = map(int,top[:2])
        l1,b1,l2,b2 = [v.detach().numpy() for v in (model.first.weight,model.first.bias,model.last.weight,model.last.bias)]
        gates=(l1 @ x[i] + b1)>0
        beta = (l2*gates) @ l1
        offsets = (l2*gates) @ b1 + b2
        pieces = beta * x[i]
        pre = pieces.sum(1)+offsets
        np.testing.assert_allclose(pre,l2@np.maximum(l1@x[i]+b1,0)+b2,atol=2e-5,rtol=2e-5)
        neurons = []
        for j in np.argsort(np.abs(w[k]))[-5:][::-1]:
            j = int(j)
            active = int(j+16*(not ob[i,j]))
            class_lit = int(j+16*(not wb[k,j]))
            e = extent(cc,[active])
            closure = np.flatnonzero(cc[e].all(axis=0)) if e.any() else np.arange(len(h))
            e_ids = tr[e]
            weights_view = names[ww[:,class_lit]].tolist()
            input_ids = np.argsort(np.abs(pieces[j]))[-3:][::-1]
            neurons.append({"neuron":h[j],"O_literal":h[active],"W_literal":h[class_lit],
                   "O_closed_intent":[h[a] for a in closure],"O_extent_n":len(e_ids),
                   "O_extent_ids":e_ids.tolist(),"O_extent_examples":d["files"][e_ids[:3]].tolist(),
                   "P_teacher_class_given_concept":float((y[e_ids]==k).mean()) if len(e_ids) else None,
                   "P_teacher_class_train":float((y[tr]==k).mean()),"W_class_extent":weights_view,
                   "preactivation":float(pre[j]),"hidden":float(o[i,j]),"weight":float(w[k,j]),
                   "contribution":float(o[i,j]*w[k,j]),
                   "margin_contribution":float(o[i,j]*(w[k,j]-w[runner,j])),
                   "largest_input_components":[{"dimension_zero_based":int(g), "standardized_input":float(x[i,g]),
                               "contribution_to_preactivation":float(pieces[j,g])} for g in input_ids]})
        sem = json.loads((OUT/f"{act}_semantics.json").read_text())
        weighted = sorted(range(16),key=lambda j:-abs(o[i,j]*(w[k,j]-w[runner,j])))
        cases.append({"id":i,"file":str(d["files"][i]),"true":str(names[c]),"pred":str(names[k]),
                      "runner_up":str(names[runner]),"logit":float(logits[k]),"runner_up_logit":float(logits[runner]),
                      "softmax":float(softmax(logits)[k]),"bias":float(b[k]),"margin_bias":float(b[k]-b[runner]),
                      "pos_first_relu":int(gates.sum()),"semantic_tags":
                          d["attrs"][d["class_attributes"][k]].tolist(),
                      "neurons":neurons,"all_hidden":o[i].tolist(),"all_weights_to_pred":w[k].tolist(),
                      "all_margin_contributions":(o[i]*(w[k]-w[runner])).tolist(),
                      "strongest_margin_neurons":[h[j] for j in weighted[:3]],
                      "relevant_semantic_relations":[r for r in sem["relations"]
                           if r["neuron_literal"] in [v["W_literal"] for v in neurons]][:8]})
    dump("object_traces.json",{"activation":act,"seed":s,"cases":cases})


def main():
    torch.set_num_threads(3)
    d=np.load(OUT/"splits.npz")
    x,*_=load()
    x=transformer(x)
    c=json.loads((OUT/"choices.json").read_text())
    t=json.loads((OUT/"thresholds.json").read_text())
    te,tr=d["test"],d["train"]
    chosen = [te[d["y"][te]==k][0] for k in range(50)]
    rows=[]
    for act in ACTS:
        s=17
        o,w,b,y=read(act,s)
        do,dw=get_thresholds(t,act,s,c[act][str(s)]["winner"])
        ob,wb=scale(o,do),scale(w,dw)
        model=load_mlp(act,s)
        clfs=fit_symbolic(ob[tr],y[tr],wb,s)
        for k,i in enumerate(chosen):
            oo,yy,lp,weights,l0,groups=local_scores(model,x[i],np.random.default_rng(20260+k))
            bb=scale(oo,do)
            preds = {"LIME_style_ridge":(lp,l0),
                     **{name:(obj.predict(bb),int(obj.predict(ob[i:i+1])[0])) for name,obj in clfs.items()}}
            for name,(pred,anchor_pred) in preds.items():
                rows.append(dict(activation=act,anchor=i,true_class=k,met=name,
                         neighborhood_agreement=float((pred==yy).mean()),
                         kernel_weighted_agreement=float(np.average(pred==yy,weights=weights)),
                         anchor_agreement=int(anchor_pred==y[i]),
                         local_input_groups=" ".join(map(str,groups)) if name=="LIME_style_ridge" else ""))
    pd.DataFrame(rows).to_csv(OUT/"local_comparison.csv",index=False)
    # Choose the explanatory model with the highest pre-recorded validation accuracy at seed 17.
    stats=[r for r in json.loads((OUT/"training.json").read_text()) if r["seed"]==17]
    act=max(stats,key=lambda r:r["val_accuracy"])["activation"]
    choice=c[act]["17"]["winner"]
    traces(d,x,act,17,*get_thresholds(t,act,17,choice))


if __name__=="__main__":
    main()
