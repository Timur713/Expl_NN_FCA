from pathlib import Path
import json
from itertools import product
import numpy as np
from scipy.spatial.distance import cdist
import pandas as pd
import pytest
import torch
from src.data import split
from src.model import MLP
from src.symbolic import Hamming1NN, literals, scale, fidelity, labels
from src.fca import all_intents, extent, implications
from src.rules_extra import long_implications

OUT=Path("build")


def test_exact_hamming_ties():
    rng=np.random.default_rng(16)
    a=rng.integers(2,size=(75,8)).astype(bool)
    b=rng.integers(2,size=(100,8)).astype(bool)
    np.testing.assert_array_equal(Hamming1NN().fit(a,np.arange(len(a))).predict(b),
                                  cdist(b,a,"hamming").argmin(1))


def test_boundary_literals_and_micro_macro():
    bit=scale(np.array([[0,1],[-1,0]]),0)
    assert bit.tolist()==[[False,True],[False,False]]
    assert np.all(literals(bit)[:,:2] ^ literals(bit)[:,2:])
    assert fidelity([0,0,0,0],[0,0,0,1])==(.75,.5)


def test_dedup_removes_conflict_before_split():
    rng=np.random.default_rng(14)
    x=rng.random((1002,8),dtype=np.float32)
    y=np.r_[np.repeat(np.arange(50),20),0,1]
    x[-2]=x[0]
    x[-1]=x[0]
    files=np.array([f"{i:04d}" for i in range(len(x))])
    parts,audit=split(x,y,files)
    assert set(parts["excluded"])=={0,1000,1001}
    assert audit["conflicting_groups"]==1


def test_cbo_against_brute_force_and_caspailleur():
    import caspailleur as cp
    bits=np.array([[1,0,1],[1,1,1],[1,0,1],[0,0,0],[0,1,0]],dtype=bool)
    ctx,intents=all_intents(bits,"W")
    brute=set()
    for flag in product((False,True),repeat=6):
        a=extent(ctx,np.flatnonzero(flag))
        if a.any():
            brute.add(frozenset(np.flatnonzero(ctx[a].all(axis=0))))
    assert set(intents)==brute and len(intents)==len(brute)
    expected=cp.mine_concepts(pd.DataFrame(ctx,columns=list("ABCabc")),to_compute=["intent"],min_support=1)
    assert {frozenset("ABCabc".index(v) for v in m) for m in expected.intent}==brute
    rules=implications(ctx,"W",ctx)
    assert any(r["premise"]==["n01"] and "n03" in r["conclusion"] for r in rules)
    assert all(r["confidence_test"]==1. for r in rules)


@pytest.fixture(scope="module")
def ds():
    return np.load(OUT/"splits.npz")


def test_saved_split_and_audit(ds):
    tot=np.r_[ds["train"],ds["val"],ds["test"],ds["excluded"]]
    np.testing.assert_array_equal(np.sort(tot), np.arange(len(ds["y"])))
    assert ds["class_attributes"].shape==(50,85)
    assert len(ds["excluded"])==84
    assert all(len(set(ds["y"][ds[k]]))==50 for k in ("train","val","test"))


@pytest.mark.parametrize("act",["relu","swish","tanh"])
def test_views_and_checkpoints(act,ds):
    thresholds=json.loads((OUT/"thresholds.json").read_text())
    choices=json.loads((OUT/"choices.json").read_text())
    for seed in [17,29,43]:
        view=np.load(OUT/"models"/f"{act}_{seed}_views.npz")
        assert np.isfinite(view["O"]).all() and np.isfinite(view["W"]).all()
        m=MLP(act)
        m.load_state_dict(torch.load(OUT/"models"/f"{act}_{seed}.pt",weights_only=True,map_location="cpu")["state_dict"])
        np.testing.assert_array_equal(m.head.weight.detach(),view["W"])
        with torch.no_grad():
            p=m.head(torch.from_numpy(view["O"])).argmax(1).numpy()
        np.testing.assert_array_equal(p,view["pred"])
        if seed==17:
            t=thresholds[f"{act}_{seed}"][choices[act][str(seed)]["winner"]]
            v=np.load(OUT/"models"/f"{act}_{seed}_symbolic.npz")
            np.testing.assert_array_equal(v["O_D"],literals(scale(view["O"],t["O"])))
            np.testing.assert_array_equal(v["W_D"],literals(scale(view["W"],t["W"])))
            for how in ["O","W"]:
                subset=ds["train"] if how=="O" else np.arange(50)
                ctx=v[f"{how}_D"][subset]
                frag=json.loads((OUT/f"{act}_{how}_main.json").read_text())
                for r in frag["selected"]:
                    b=r["intent"]; mask=extent(ctx,[labels().index(l) for l in b])
                    np.testing.assert_array_equal(subset[mask],r["extent_ids"])
                    assert [l for l,i in zip(labels(),ctx[mask].all(0)) if i]==b
                supplement=json.loads((OUT/f"{act}_rules_supplement.json").read_text())
                if how=="O":
                    assert len(supplement["O_long"])>0
                    premise=ctx
                    for r in supplement["O_long"][:3]:
                        mask=extent(premise,[labels().index(j) for j in r["premise"]])
                        end=extent(premise,[labels().index(j) for j in r["conclusion"]])
                        assert mask.any() and (end & mask).sum()==mask.sum()==r["n_train"]


def test_all_metrics_complete():
    f=pd.read_csv(OUT/"threshold_survey.csv")
    assert len(f)==3*3*7*3*2 and f[["micro","macro"]].notna().all().all()
    assert len(pd.read_csv(OUT/"stability.csv"))==3*(2+4+8)
    assert len(pd.read_csv(OUT/"local_comparison.csv"))==3*50*4
    assert len(pd.read_csv(OUT/"fca_metrics.csv"))==3*5*4
