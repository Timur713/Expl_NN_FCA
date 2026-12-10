"""Class-level background context and subgroup discovery with held-out classes."""
import numpy as np
import pandas as pd
import pysubgroup as ps
from .symbolic import literals, labels


def discover(wb, attributes, class_names, attr_names, seed=110):
    wl = labels(wb.shape[1])
    al = [f"a:{x}" for x in attr_names] + [f"!a:{x}" for x in attr_names]
    xx = pd.DataFrame(np.column_stack([literals(wb), literals(attributes)]),
                      columns=wl+al, index=class_names)
    ix = np.random.default_rng(seed).permutation(len(xx))
    tr, te = xx.iloc[ix[:40]], xx.iloc[ix[40:]]
    rules = []
    for direction, selector_names, target_names in (("AwA_to_W", al, wl), ("W_to_AwA", wl, al)):
        selectors = [ps.EqualitySelector(col, True) for col in selector_names]
        for target in target_names:
            base = tr[target].mean()
            if not (0 < base < 1):
                continue
            task = ps.SubgroupDiscoveryTask(tr, ps.BinaryTarget(target, True), selectors,
                           result_set_size=10, depth=2, qf=ps.WRAccQF(),
                           constraints=[ps.MinSupportConstraint(5)], min_quality=0.)
            found = ps.BeamSearch(beam_width=12).execute(task).results
            for quality, desc, _ in found:
                premise = sorted({s.attribute_name for s in desc.selectors})
                if not premise:
                    continue
                masks = [df[premise].all(axis=1) for df in (tr, te, xx)]
                row = {"direction": direction, "premise": premise, "conclusion": target,
                       "wracc": float(quality), "baseline": float(base)}
                for split, df, mask in zip(("discovery", "holdout", "all"), (tr,te,xx), masks):
                    n = int(mask.sum())
                    correct = int((mask & df[target]).sum())
                    row.update({f"n_{split}":n, f"joint_n_{split}":correct, f"support_{split}":correct/len(df),
                                f"confidence_{split}":correct/n if n else None})
                if row["confidence_discovery"] >= .50 and row["confidence_discovery"]/base >= 1.15:
                    rules.append(row)
    rules.sort(key=lambda r: (r["direction"], -r["wracc"], r["conclusion"], r["premise"]))
    # Symmetric pairwise relationship on the discovery fold, both literals included.
    relations = []
    for u in wl:
        for v in al:
            lhs, rhs = tr[u], tr[v]
            i, union = int((lhs & rhs).sum()), int((lhs | rhs).sum())
            jac = i/union if union else 1.0
            if i >= 5 and jac >= .50:
                h_l, h_r = te[u], te[v]
                h_i, h_union = int((h_l & h_r).sum()), int((h_l | h_r).sum())
                relations.append({"neuron_literal": u, "attribute_literal": v,
                                  "jaccard_discovery": jac, "joint_n_discovery": i,
                                  "jaccard_holdout": h_i/h_union if h_union else None})
    return {"discovery_classes": tr.index.tolist(), "holdout_classes": te.index.tolist(),
            "rules": rules, "relations": sorted(relations, key=lambda x: -x["jaccard_discovery"])}
