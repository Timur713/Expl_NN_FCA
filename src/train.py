import json
from pathlib import Path
import numpy as np
import torch
from .data import load, split
from .model import train, infer

ACTS = ("relu", "swish", "tanh")
SEEDS = (17, 29, 43)


def main():
    out = Path("build")
    models = out / "models"
    models.mkdir(exist_ok=True, parents=True)
    x, y, files, classes, attrs, a, checksums = load()
    parts, audit = split(x, y, files)
    t = parts["train"]
    mu, sd = x[t].mean(axis=0), np.maximum(x[t].std(axis=0), 1e-6)
    x -= mu
    x /= sd
    np.savez_compressed(out / "splits.npz", y=y, files=files, classes=classes, attrs=attrs, class_attributes=a, **parts)
    np.savez_compressed(models / "preprocess.npz", mean=mu, scale=sd)
    (out / "data_audit.json").write_text(json.dumps({**audit, "sha256": checksums,
                    "counts": {k: len(v) for k, v in parts.items()}, "shape": list(x.shape)}, indent=2))
    stats = []
    for act in ACTS:
        for seed in SEEDS:
            key = f"{act}_{seed}"
            m, epoch, hist = train(x, y, t, parts["val"], act, seed)
            o, w, b, pred = infer(m, x)
            # Check the numerical conceptual view against the actual forward pass.
            with torch.no_grad():
                logits = m(torch.from_numpy(x[parts["val"][:256]])).numpy()
            np.testing.assert_allclose((o @ w.T + b)[parts["val"][:256]], logits, atol=1e-5, rtol=1e-5)
            torch.save({"activation": act, "width": 16, "seed": seed, "epoch": epoch,
                        "state_dict": m.state_dict()}, models / f"{key}.pt")
            np.savez_compressed(models / f"{key}_views.npz", O=o, W=w, bias=b, pred=pred)
            stat = {"activation": act, "seed": seed, "best_epoch": epoch, "history": hist,
                    **{f"{k}_accuracy": float((pred[parts[k]] == y[parts[k]]).mean())
                       for k in ("train", "val", "test")}}
            stats.append(stat)
            (out / "training.json").write_text(json.dumps(stats, indent=2))
            print(key, epoch, stat["val_accuracy"], stat["test_accuracy"], flush=True)


if __name__ == "__main__":
    main()
