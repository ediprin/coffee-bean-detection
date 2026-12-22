"""Exploratory transfer of spatial hole cues. Works from the exported CSV files."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

FOCUS = np.array([0, 1, 11])
ARMS = {
    "G": ("g_", ""),
    "GI": ("gi_", ""),
    "GID": ("gid_", ""),
    "GID640": ("gid_", "640"),
}
SEEDS = (0, 1, 2)
NULL = 21


def read(d, g, arm):
    letters, suffix = ARMS[arm]
    x = pd.read_csv(d / f"{g}{suffix}.csv.gz")
    x = x[[k for k in x if k[0] in letters and k[1] == "_"]]
    assert x.shape[1] == {"G": 37, "GI": 54, "GID": 89, "GID640": 89}[arm]
    return x.to_numpy()


def learn(x, y, target, labels, seed):
    keep = np.isin(y, labels)
    clf = ExtraTreesClassifier(
        n_estimators=256,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        max_features="sqrt",
        n_jobs=1,
    )
    clf.fit(x[keep], y[keep])
    assert np.array_equal(clf.classes_, labels)
    return clf.predict_proba(target)


def relabel(base, prob):
    new = FOCUS[prob.argmax(axis=1)]
    active = np.isin(base, FOCUS) & (prob.max(axis=1) >= 0.5)
    return np.where(active, new, base)


def aligned_new(base, roi, new):
    good = roi >= 0
    out = base.copy()
    out[good] = new[roi[good]]
    return out


def run(d, task):
    det = task == "det_BC"
    src, tgt = task[-2:]
    inventory = pd.read_csv(d / "patterns.csv")
    train = inventory.loc[inventory.group == src].reset_index(drop=True)
    test = inventory.loc[inventory.group == tgt].reset_index(drop=True)
    assert set(train.image).isdisjoint(test.image)
    y = train.class_id.to_numpy()
    if det:
        index = pd.read_csv(d / "det_pairs.csv")
        allbase = pd.read_csv(d / "base_proposals.csv")
        assert np.all(allbase.roi == np.arange(len(allbase)))
        full = allbase[["roi", "image", "proposal"]].copy()
    else:
        index = pd.read_csv(d / f"gt_{src}{tgt}.csv")
        assert test[["image", "gt", "class_id"]].equals(
            index[["image", "gt", "class_id"]]
        )
        index["roi"] = np.arange(len(test))
        index = index.rename(
            columns={f"{src}{tgt}_raw_raw_s{s}": f"base_s{s}" for s in SEEDS}
        )
        index = index[
            ["image", "gt", "class_id", "roi", *[f"base_s{s}" for s in SEEDS]]
        ].merge(
            test[["image", "gt", "id"]], on=["image", "gt"], how="left", validate="1:1"
        )
        full = None
    for arm in ARMS:
        x = read(d, src, arm)
        target = read(d, "P" if det else tgt, arm)
        assert len(x) == len(y) and len(target) == (len(allbase) if det else len(test))
        for seed in SEEDS:
            base_key = f"base_s{seed}"
            curr = (allbase if det else index)[base_key].to_numpy()
            p3 = learn(x, y, target, FOCUS, seed)
            p21 = learn(x, y, target, np.arange(21), seed)
            choices = {"special": relabel(curr, p3), "all": p21.argmax(axis=1)}
            if not det:
                # These are evaluated only on the known GT subsets in the report.
                p2 = learn(x, y, target, FOCUS[:2], seed)
                choices.update(
                    two=p2.argmax(axis=1),
                    three=FOCUS[p3.argmax(axis=1)],
                    merged=(p3[:, :2].sum(axis=1) >= p3[:, 2]).astype(int),
                )
            for mode, labels in choices.items():
                col = f"{mode}_{arm}_s{seed}"
                sel = index if not det else index.loc[index.seed == seed]
                old = sel.base.to_numpy() if det else sel[base_key].to_numpy()
                new = aligned_new(old, sel.roi.to_numpy(), labels)
                if det:
                    full[col] = labels
                    index.loc[index.seed == seed, f"{mode}_{arm}"] = new
                else:
                    index[col] = new
        print(task, arm, flush=True)
    if det:
        full.to_csv(d / "det_labels.csv.gz", index=False)
        final = index
    else:
        chunks = []
        for seed in SEEDS:
            key = f"_s{seed}"
            chunk = index[
                ["image", "gt", "class_id", "id", "roi"]
                + [c for c in index if c.endswith(key)]
            ].copy()
            chunk.columns = [k.removesuffix(key) for k in chunk]
            chunk["seed"] = seed
            chunks.append(chunk)
        final = pd.concat(chunks, ignore_index=True)
    for col in final.columns:
        if col != "image":
            final[col] = final[col].astype(int)
    final.to_csv(d / f"{task}_pred.csv.gz", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("d", type=Path)
    p.add_argument("tasks", nargs="+", choices=["gt_BC", "gt_CB", "det_BC"])
    a = p.parse_args()
    for task in a.tasks:
        run(a.d, task)
