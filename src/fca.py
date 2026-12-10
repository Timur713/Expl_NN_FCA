"""Constrained exact FCA using Caspailleur on binary incidence matrices."""
from itertools import combinations
import math
from caspailleur.base_functions import extension, intention
from bitarray import bitarray
from bitarray.util import ones, count_and
import numpy as np
from .symbolic import literals, labels

MIN_SUPPORT = {"O": .035, "W": .10}
MAX_INTENT = 6
TOP = 20
ALPHA = .80


def extent(context, intent):
    idx = np.array(sorted(intent), dtype=int)
    return context[:, idx].all(axis=1)


def incidence_columns(ctx):
    return [bitarray(c.tolist()) for c in ctx.T]


def all_intents(bits, kind):
    """Support-pruned Close-by-One with Caspailleur derivation operators."""
    ctx = literals(bits)
    cols = incidence_columns(ctx)
    support = math.ceil(MIN_SUPPORT[kind]*len(bits))
    n = len(cols)
    root = ones(len(bits))
    result = []
    def visit(a, b, start):
        result.append(frozenset(b.search(True)))
        for j in range(start, n):
            if b[j]:
                continue
            e = a & cols[j]
            if e.count() < support:
                continue
            closure = intention(e, cols)
            if closure[:j] == b[:j]:
                visit(e, closure, j+1)
    visit(root, intention(root, cols), 0)
    return ctx, result


def concept_rows(bits, kind, teacher=None):
    ctx, isets = all_intents(bits, kind)
    out = []
    cols = incidence_columns(ctx)
    by_class = ({int(k):bitarray((teacher==k).tolist()) for k in np.unique(teacher)} if teacher is not None else {})
    for intent in isets:
        if len(intent) > MAX_INTENT:
            continue
        e = extension(intent, cols)
        supp = e.count()
        assert supp >= math.ceil(MIN_SUPPORT[kind]*len(ctx))
        row = dict(intent=intent, n=supp, support=supp/len(ctx))
        if teacher is not None:
            k, b = max(((k, count_and(e,v)) for k,v in by_class.items()), key=lambda pair: pair[1])
            purity = b/supp
            prior = by_class[k].count()/len(ctx)
            lift = purity/prior
            row.update(target=k, purity=purity, lift=lift, quality=(supp/len(ctx))*(purity-prior))
        out.append(row)
    return ctx, isets, out


def key(r):
    return (-r.get("quality", r["support"]), -r["support"], len(r["intent"]), tuple(sorted(r["intent"])))


def select(rows, mode="main"):
    candidates = [r for r in rows if r["intent"] and (
            mode == "main" or r["purity"] >= (1 if mode == "pure" else ALPHA))]
    return sorted(candidates, key=key)[:TOP]


def covers(rows, all_sets):
    """Cover relation of the *induced poset*, mark edges also globally covering."""
    intents = [r["intent"] for r in rows]
    out = []
    for i, a in enumerate(intents):
        for j, b in enumerate(intents):
            if a < b and not any(a < x < b for x in intents):
                # If an intermediate intent exists it is at least as frequent as b.
                # Any immediate successor of a inside b is closure(a ∪ {literal}).
                globally = not any(a < x < b for x in all_sets if len(a) < len(x) < len(b))
                out.append({"parent": i, "child": j, "support_ratio": rows[j]["n"]/rows[i]["n"],
                            "global_cover": globally})
    return out


def evaluate_selection(rows, ctx, teacher=None):
    passed = np.zeros(len(ctx), dtype=bool)
    purities, counts, correct = [], [], []
    for r in rows:
        mask = extent(ctx, r["intent"])
        passed |= mask
        if teacher is not None and mask.any():
            cnt = int(mask.sum())
            ok = int((teacher[mask] == r["target"]).sum())
            purities.append(ok/cnt)
            counts.append(cnt)
            correct.append(ok)
    return {"coverage": float(passed.mean()), "n": len(rows),
            "mean_intent": float(np.mean([len(r["intent"]) for r in rows])) if rows else None,
            "mean_purity": float(np.mean(purities)) if purities else None,
            "weighted_purity": float(sum(correct)/sum(counts)) if counts else None}


def implications(ctx, kind, other=None, min_support=None, max_premise=3):
    """Proper-premise unit conclusions grouped by premise, using FCA closure.

    An attribute q outside P is novel if q belongs to cl(P), but not to
    cl(Q) for any proper Q ⊂ P. By monotonicity only immediate subsets are needed.
    """
    names = labels(ctx.shape[1]//2)
    cols = incidence_columns(ctx)
    rate = (.08 if kind == "O" else .16) if min_support is None else min_support
    limit = math.ceil(rate*len(ctx))
    closure = {(): intention(ones(len(ctx)), cols)}
    result = []
    for length in range(1, max_premise+1):
        for p in combinations(range(len(cols)), length):
            e = extension(p, cols)
            n = e.count()
            if n < limit:
                continue
            cl = intention(e, cols)
            closure[p] = cl
            already = bitarray(len(cols))
            already.setall(False)
            for k in range(length):
                already |= closure[p[:k]+p[k+1:]]
            for j in p:
                already[j] = True
            q = list((cl & ~already).search(True))
            if not q:
                continue
            row = {"premise": [names[i] for i in p], "conclusion": [names[i] for i in q],
                   "n_train": n, "support_train": n/len(ctx), "confidence_train": 1.0}
            if other is not None:
                a, b = extent(other,p),extent(other,q)
                row.update(n_test=int(a.sum()), support_test=float((a & b).mean()),
                           confidence_test=float((a & b).sum()/a.sum()) if a.any() else None)
            result.append(row)
    return sorted(result, key=lambda r: (-r["support_train"], r["premise"], r["conclusion"]))


def named(row, name_list):
    return row | {"intent": [name_list[i] for i in sorted(row["intent"])]}


def jaccard(a, b):
    return len(a & b)/len(a | b) if a or b else 1.
