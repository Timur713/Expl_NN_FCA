"""Validation selection, teacher agreement, stability and FCA artifacts."""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from .train import ACTS, SEEDS
from .symbolic import *
from .fca import concept_rows, select, covers, evaluate_selection, implications, named, jaccard, extent
from .semantics import discover

OUT = Path("build")


def dump(path, obj):
    (OUT / path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                       default=lambda v: v.item() if isinstance(v, np.generic) else list(v)))


def read(act, seed):
    d = np.load(OUT / "models" / f"{act}_{seed}_views.npz")
    return [d[x] for x in ("O", "W", "bias", "pred")]


def scores(p, teacher):
    return dict(zip(("micro", "macro"), fidelity(p, teacher)))


def pair_ci(a, b, y):
    d = ((a == y).astype(float)-(b == y))
    rng = np.random.default_rng(814)
    res = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(1200)]
    lo, hi = np.quantile(res, [.025,.975])
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def survey(d):
    tr, va, te = [d[k] for k in ("train", "val", "test")]
    all_rows, thresholds, choices, paired, standard = [], {}, {}, [], []
    for act in ACTS:
        choices[act] = {}
        for seed in SEEDS:
            o,w,b,y = read(act,seed)
            key = f"{act}_{seed}"
            pred_config = {}
            thresholds[key] = {}
            val = {}
            for m in METHODS:
                do,dw = fit_thresholds(o[tr],w,y[tr],m)
                thresholds[key][m] = {"O":do.tolist(), "W":dw.tolist()}
                ob,wb = scale(o,do),scale(w,dw)
                models = fit_symbolic(ob[tr], y[tr], wb, seed)
                s = separation(wb)
                for tag,clf in models.items():
                    valp,testp = clf.predict(ob[va]), clf.predict(ob[te])
                    if tag == "symbolic_1nn":
                        val[m] = scores(valp,y[va])["micro"]
                    pred_config[m,tag] = testp
                    all_rows += [dict(activation=act, seed=seed, scaling=m, surrogate=tag, split=part,
                                     **s, positive_O=float(ob[tr].mean()), positive_W=float(wb.mean()),
                                     **scores(pred,y[ix])) for part, pred, ix in (("val",valp,va),("test",testp,te))]
            best = max(BASE,key=lambda m: val[m])
            winner = max((*BASE,"contrast_mi"),key=lambda m: val[m])
            choices[act][seed] = {"best_baseline":best, "winner":winner}
            for tag in ("symbolic_1nn", "symbolic_tree", "W_hamming_1nn"):
                for compare in ("zero",best):
                    paired.append(dict(activation=act,seed=seed,comparison=compare,surrogate=tag,
                         **pair_ci(pred_config["contrast_mi",tag],pred_config[compare,tag],y[te])))
            if seed == SEEDS[0]:
                clf_dict = {
                   "O_continuous_1NN":KNeighborsClassifier(n_neighbors=1, algorithm="ball_tree", n_jobs=3),
                   "O_continuous_logreg":LogisticRegression(max_iter=700, C=4),
                   "O_continuous_tree":DecisionTreeClassifier(max_depth=8,min_samples_leaf=15,random_state=seed),
                   "O_continuous_RF":RandomForestClassifier(n_estimators=100, min_samples_leaf=3,random_state=seed,n_jobs=3)}
                for tag,clf in clf_dict.items():
                    clf.fit(o[tr],y[tr])
                    standard.append(dict(activation=act, surrogate=tag, **scores(clf.predict(o[te]),y[te])))
                for metric in ("cosine","euclidean"):
                    standard.append(dict(activation=act,surrogate=f"W_continuous_{metric}_1NN",
                                     **scores(continuous_w(o[te],w,metric),y[te])))
                standard.append(dict(activation=act,surrogate="O_dot_W_plus_bias",**scores((o[te]@w.T+b).argmax(1),y[te])))
        print("survey",act,flush=True)
    pd.DataFrame(all_rows).to_csv(OUT/"threshold_survey.csv",index=False)
    pd.DataFrame(standard).to_csv(OUT/"surrogates.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired_delta.csv",index=False)
    dump("thresholds.json",thresholds)
    dump("choices.json",choices)
    return choices,thresholds


def get_thresholds(thresholds, act, seed, method):
    vals = thresholds[f"{act}_{seed}"][method]
    return np.array(vals["O"]), np.array(vals["W"])


def fca_and_stability(d, ch, thr):
    tr,va,te = (d[k] for k in ("train","val","test"))
    names = labels()
    rng = np.random.default_rng(601)
    records, stab, examples = [], [], {}
    for act in ACTS:
        seed = SEEDS[0]
        o,w,b,y = read(act,seed)
        winner = ch[act][str(seed)]["winner"]
        done = {}
        for method in dict.fromkeys((*BASE,"contrast_mi",winner)):
            do,dw = get_thresholds(thr,act,seed,method)
            ob,wb = scale(o,do),scale(w,dw)
            print("FCA",act,method,flush=True)
            ctx, isets, rows = concept_rows(ob[tr],"O",y[tr])
            wctx, wisets, wrows = concept_rows(wb,"W")
            for kind, rr, sets, cc in (("O",rows,isets,ctx),("W",wrows,wisets,wctx)):
                idx = tr if kind=="O" else np.arange(len(w))
                modes = ("main","pure","weak") if kind=="O" else ("main",)
                for mode in modes:
                    pick = select(rr,mode)
                    ev = evaluate_selection(pick,literals(ob[te]) if kind=="O" else cc,y[te] if kind=="O" else None)
                    train = evaluate_selection(pick,cc,y[tr] if kind=="O" else None)
                    records.append(dict(activation=act,scaling=method,kind=kind,mode=mode,
                                 frequent_concepts=len(sets),bounded_concepts=len(rr),
                                 **{f"train_{k}":v for k,v in train.items()},**{f"eval_{k}":v for k,v in ev.items()}))
                    if mode == "main":
                        done[method,kind] = {r["intent"] for r in pick}
                    if method == winner:
                        nr = [named(r,names) | {"extent_ids":idx[extent(cc,r["intent"])].tolist()} for r in pick]
                        # Root is included only for display and order, never for coverage metrics.
                        root = min(rr,key=lambda r: len(r["intent"]))
                        graph = [root]+[r for r in pick if r["intent"] != root["intent"]]
                        ex = {"selected":nr,"nodes":[named(r,names) for r in graph],
                              "edges":covers(graph,sets), "frequent_concepts":len(sets),
                              "bounded_concepts":len(rr)}
                        if mode=="main":
                            ex["implications"] = implications(cc,kind,literals(ob[te]) if kind=="O" else None)
                            print("rules",act,kind,len(ex["implications"]),flush=True)
                        examples[act,kind,mode] = ex
            if method == winner:
                np.savez_compressed(OUT/"models"/f"{act}_{seed}_symbolic.npz",
                  O_D=literals(ob),W_D=literals(wb),literal_names=names,
                  background=d["class_attributes"],class_names=d["classes"],attribute_names=d["attrs"])
                dump(f"{act}_semantics.json",discover(wb,d["class_attributes"],d["classes"].tolist(),d["attrs"].tolist()))
        for kind in ("O","W"):
            for mode in (("main","pure","weak") if kind=="O" else ("main",)):
                dump(f"{act}_{kind}_{mode}.json",examples[act,kind,mode])
        pd.DataFrame(records).to_csv(OUT/"fca_metrics.csv",index=False)
        # Recompute each competitor with the SAME method won by seed 17.
        do,dw = get_thresholds(thr,act,seed,winner)
        ob,wb = scale(o,do),scale(w,dw)
        ref_o,ref_w = done[winner,"O"],done[winner,"W"]
        ref = fit_symbolic(ob[tr],y[tr],wb,seed)
        fid_ref = {name:scores(clf.predict(ob[te]),y[te]) for name,clf in ref.items()}
        for s in SEEDS[1:]:
            oo,ww,_,yy = read(act,s)
            ddo,ddw = get_thresholds(thr,act,s,winner)
            obb,wbb = scale(oo,ddo),scale(ww,ddw)
            corr = np.nan_to_num(np.corrcoef(o[tr].T,oo[tr].T)[:16,16:], nan=0.)
            ii,jj = linear_sum_assignment(-np.abs(corr))
            signs = corr[ii,jj] < 0
            aligned_o,aligned_w = obb[:,jj] ^ signs, wbb[:,jj] ^ signs
            # Close and rank in original coordinates so tie-breaking does not depend on the alignment.
            mapping = {int(j):int(i + 16*neg) for i,j,neg in zip(ii,jj,signs)}
            mapping |= {j+16:(i+16)%32 for j,i in list(mapping.items())}
            so = {frozenset(mapping[i] for i in r["intent"]) for r in select(concept_rows(obb[tr],"O",yy[tr])[2])}
            sw = {frozenset(mapping[i] for i in r["intent"]) for r in select(concept_rows(wbb,"W")[2])}
            stab.append(dict(activation=act,scaling=winner,axis="training", run=s,
                          intent_j_O=jaccard(ref_o,so),intent_j_W=jaccard(ref_w,sw),
                          aligned_abs_corr=float(np.abs(corr[ii,jj]).mean()),
                          O_code_agreement=float((ob[te]==aligned_o[te]).mean()),
                          W_code_agreement=float((wb==aligned_w).mean()),
                          teacher_agreement=float((y[te]==yy[te]).mean())))
        for shift in (-.10,-.05,.05,.10):
            obb,wbb = scale(o,do+shift*o[tr].std(axis=0)),scale(w,dw+shift*w.std(axis=0))
            so = {r["intent"] for r in select(concept_rows(obb[tr],"O",y[tr])[2])}
            sw = {r["intent"] for r in select(concept_rows(wbb,"W")[2])}
            clfs = fit_symbolic(obb[tr],y[tr],wbb,seed)
            delta = {f"delta_{name}_{metric}": v-fid_ref[name][metric] for name,clf in clfs.items()
                                            for metric,v in scores(clf.predict(obb[te]),y[te]).items()}
            stab.append(dict(activation=act,scaling=winner,axis="threshold",run=shift,
                          intent_j_O=jaccard(ref_o,so),intent_j_W=jaccard(ref_w,sw),**delta))
        for repeat in range(8):
            sample = rng.choice(tr,len(tr),replace=True)
            so = {r["intent"] for r in select(concept_rows(ob[sample],"O",y[sample])[2])}
            stab.append(dict(activation=act,scaling=winner,axis="bootstrap",run=repeat,
                             intent_j_O=jaccard(ref_o,so)))
        pd.DataFrame(stab).to_csv(OUT/"stability.csv",index=False)
        print("stability",act,flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["survey","fca","all"],default="all",nargs="?")
    args = parser.parse_args()
    d = np.load(OUT/"splits.npz")
    if args.stage in ("survey","all"):
        survey(d)
    if args.stage in ("fca","all"):
        ch = json.loads((OUT/"choices.json").read_text())
        thr = json.loads((OUT/"thresholds.json").read_text())
        fca_and_stability(d,ch,thr)

if __name__=="__main__":
    main()
