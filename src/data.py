"""Load official AwA2 archives, audit exact duplicates, construct splits."""
import hashlib
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import numpy as np
from sklearn.model_selection import train_test_split

URL = "https://cvml.ista.ac.at/AwA2/"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(root="data"):
    root = Path(root)
    base, features = [root / f"AwA2-{name}.zip" for name in ("base", "features")]
    checksums = {p.name: digest(p) for p in (base, features)}
    with ZipFile(base) as z:
        def names(file):
            rows = z.read("Animals_with_Attributes2/" + file).decode().splitlines()
            return [x.split(maxsplit=1)[1] for x in rows if x.strip()]
        classes, attrs = names("classes.txt"), names("predicates.txt")
        with z.open("Animals_with_Attributes2/predicate-matrix-binary.txt") as f:
            a = np.loadtxt(f, dtype=bool)
    with ZipFile(features) as z:
        def member(suffix):
            return next(n for n in z.namelist() if n.endswith("/" + suffix))
        with z.open(member("AwA2-features.txt")) as f:
            x = np.loadtxt(f, dtype=np.float32)
        with z.open(member("AwA2-labels.txt")) as f:
            y = np.loadtxt(f, dtype=np.int64) - 1
        with z.open(member("AwA2-filenames.txt")) as f:
            files = np.array(f.read().decode().splitlines())
    assert x.shape == (37322, 2048) and y.shape == files.shape == (len(x),)
    assert a.shape == (50, 85) and len(classes) == 50 and len(attrs) == 85
    assert np.isfinite(x).all() and set(y) == set(range(50))
    return x, y, files, classes, attrs, a, checksums


def split(x, y, files, seed=2026):
    groups = defaultdict(list)
    for i, row in enumerate(x):
        h = hashlib.blake2b(row, digest_size=16).digest()
        groups[h].append(i)
    clean, excluded = [], []
    for group in groups.values():
        # Any label conflict invalidates the duplicate cluster.
        if len(set(y[group])) != 1:
            excluded.extend(group)
        else:
            clean.append(min(group, key=lambda i: (files[i], i)))
            excluded.extend(i for i in group if i != clean[-1])
    ix = np.sort(clean)
    tr, rem = train_test_split(ix, test_size=.30, stratify=y[ix], random_state=seed)
    va, te = train_test_split(rem, test_size=.50, stratify=y[rem], random_state=seed)
    out = {k: np.sort(v) for k, v in zip(("train", "val", "test", "excluded"), (tr, va, te, excluded))}
    assert all(len(set(y[out[k]])) == 50 for k in ("train", "val", "test"))
    return out, {"duplicate_groups": sum(len(g) > 1 for g in groups.values()),
                 "duplicate_rows_removed": len(excluded),
                 "conflicting_groups": sum(len(set(y[g])) > 1 for g in groups.values()),
                 "unique_filenames": len(set(files))}
