"""Dichotomic scaling and symbolic surrogates."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.tree import DecisionTreeClassifier

METHODS = ("zero", "mean", "median", "neuron_median", "contrast_mi", "mi_o_only", "center_w_only")
BASE = METHODS[:4]


def fit_thresholds(o, w, teacher, method):
    n = o.shape[1]
    if method in ("zero", "mean", "median"):
        fun = {"zero": lambda _: 0., "mean": np.mean, "median": np.median}[method]
        return np.full(n, fun(o)), np.full(n, fun(w))
    if method == "neuron_median":
        return np.median(o, axis=0), np.median(w, axis=0)
    if method == "center_w_only":
        return np.full(n, np.median(o)), w.mean(axis=0)
    if method not in ("contrast_mi", "mi_o_only"):
        raise ValueError(method)
    # Choose the cut with maximum information about the teacher under a
    # uniform prior over teacher classes. Candidates are train quantiles.
    _, y = np.unique(teacher, return_inverse=True)
    counts = np.bincount(y)
    candidates = np.quantile(o, np.linspace(.15, .85, 15), axis=0)
    cuts = []
    for j in range(n):
        best = (-np.inf, -np.inf)
        cut = candidates[7, j]
        for q, v in enumerate(candidates[:, j]):
            p = np.bincount(y, weights=(o[:, j] > v), minlength=len(counts))/counts
            hist = np.column_stack((p, 1-p))
            prior = np.maximum(hist.mean(axis=0), 1e-12)
            score = (hist*np.log(np.maximum(hist, 1e-12)/prior)).sum(axis=1).mean()
            key = (float(score), -abs(q-7))
            if key > best:
                best, cut = key, v
        cuts.append(cut)
    dw = w.mean(axis=0) if method == "contrast_mi" else np.full(n, np.median(w))
    return np.array(cuts), dw


def scale(a, thresholds):
    return a > thresholds


def literals(bits):
    return np.concatenate([bits, ~bits], axis=1)


def labels(n=16):
    return [f"n{i:02}" for i in range(1, n+1)] + [f"!n{i:02}" for i in range(1, n+1)]


def codes(bits):
    return (bits.astype(np.uint32) @ (1 << np.arange(bits.shape[1], dtype=np.uint32))).astype(np.int32)


class Hamming1NN:
    """Exact binary 1-NN via the hypercube distance transform, first row wins ties."""
    def fit(self, bits, y):
        grid = np.arange(1 << bits.shape[1])
        ids = np.full(len(grid), len(bits), dtype=np.int32)
        dist = np.full(len(grid), bits.shape[1]+1, dtype=np.int32)
        co = codes(bits)
        np.minimum.at(ids, co, np.arange(len(bits)))
        dist[co] = 0
        for bit in range(bits.shape[1]):
            other = grid ^ (1 << bit)
            candidate = dist[other]+1
            take = (candidate < dist) | ((candidate == dist) & (ids[other] < ids))
            dist[take] = candidate[take]
            ids[take] = ids[other[take]]
        self.lookup = np.asarray(y)[ids]
        return self

    def predict(self, bits):
        return self.lookup[codes(bits)]


def fit_symbolic(bits, pred, wb, seed=17):
    return {
        "symbolic_1nn": Hamming1NN().fit(bits, pred),
        "symbolic_tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=15, random_state=seed).fit(bits, pred),
        "W_hamming_1nn": Hamming1NN().fit(wb, np.arange(len(wb))),
    }


def fidelity(a, b):
    good = np.asarray(a) == np.asarray(b)
    _, ids = np.unique(b, return_inverse=True)
    per = np.bincount(ids, weights=good)/np.bincount(ids)
    return float(good.mean()), float(per.mean())


def separation(wb):
    _, inverse, counts = np.unique(codes(wb), return_inverse=True, return_counts=True)
    return {"distinct_fraction": len(counts)/len(wb), "unique_fraction": float((counts[inverse] == 1).mean()),
            "collision_groups": int((counts > 1).sum()), "unique_codes": len(counts)}


def continuous_w(o, w, metric):
    ds = cdist(o, w, metric)
    return np.nan_to_num(ds, nan=np.inf).argmin(axis=1)
