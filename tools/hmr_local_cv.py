"""Exploratory mixed-domain 3-fold CV on GT crops. Split by photo or visual block."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_stats import cm_for, counts
from hmr_local_study import SEEDS, learn, read
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def shared_blocks(q):
    im, names = pd.factorize(q.image, sort=True)
    pat, numbers = pd.factorize(q.cluster90, sort=True)
    mat = coo_matrix(
        (np.ones(len(q)), (im, pat)), shape=(len(names), len(numbers))
    ).tocsr()
    return connected_components(mat @ mat.T, directed=False)[1][im]


def splits(q, key, seed=261223, k=3):
    # Balance 42 group/class counts plus the two group image counts, no model scores.
    rng = np.random.default_rng(seed)
    i, units = pd.factorize(q[key], sort=True)
    group = (q.group == "C").astype(int).to_numpy()
    n = np.zeros((len(units), 44))
    np.add.at(n, (i, group * 21 + q.class_id.to_numpy()), 1)
    first = ~q.image.duplicated().to_numpy()
    np.add.at(n, (i[first], 42 + group[first]), 1)
    goal = n.sum(0) / k
    scale = np.maximum(1, goal)
    size = np.sum((n / scale) ** 2, axis=1)
    order = np.lexsort((rng.random(len(units)), -size))
    matrix = np.zeros((k, 44))
    out = np.full(len(units), -1)
    for j in order:
        opportunity = (
            ((matrix + n[j] - goal) / scale) ** 2 - ((matrix - goal) / scale) ** 2
        ).sum(1)
        dest = rng.choice(
            np.flatnonzero(
                np.isclose(opportunity, opportunity.min(), atol=1e-12, rtol=1e-12)
            )
        )
        matrix[dest] += n[j]
        out[j] = dest
    assert (out >= 0).all() and np.all(matrix[:, :21] + matrix[:, 21:42] > 0)
    return out[i]


def run(d):
    q = pd.read_csv(d / "patterns.csv")
    q["block"] = shared_blocks(q)
    assert (q.id == np.arange(len(q))).all() and q.group.is_monotonic_increasing
    summary = []
    for name, unit in [("photo", "image"), ("blocked", "block")]:
        q[name] = splits(q, unit)
        assert q.groupby("image")[name].nunique().max() == 1
        for fold in range(3):
            test = q[q[name] == fold]
            train = q[q[name] != fold]
            assert not set(train.image) & set(test.image)
            repeated = test.cluster90.isin(train.cluster90)
            if name == "blocked":
                assert not repeated.any()
            summary.append(
                [
                    name,
                    fold,
                    len(test),
                    test.image.nunique(),
                    test.class_id.nunique(),
                    test.loc[test.group == "B", "image"].nunique(),
                    test.loc[test.group == "C", "image"].nunique(),
                    int(repeated.sum()),
                    int((repeated & (test.class_id < 2)).sum()),
                ]
            )
    q.to_csv(d / "cv_membership.csv", index=False)
    pd.DataFrame(
        summary,
        columns=[
            "design",
            "fold",
            "n",
            "photos",
            "classes",
            "B",
            "C",
            "shared_patterns_objects",
            "shared_patterns_holes",
        ],
    ).to_csv(d / "cv_folds.csv", index=False)
    y = q.class_id.to_numpy()
    arms = ["G", "GI", "GID", "GID640"]
    features = {arm: np.concatenate([read(d, g, arm) for g in "BC"]) for arm in arms}

    def work(job):
        name, arm, seed = job
        x = features[arm]
        p = np.full(len(q), -1)
        for f in range(3):
            ix = (q[name] == f).to_numpy()
            p[ix] = learn(x[~ix], y[~ix], x[ix], np.arange(21), seed).argmax(1)
        assert (p >= 0).all()
        print(name, arm, seed, flush=True)
        return f"{name}_{arm}_s{seed}", p

    jobs = [
        (name, arm, s) for name in ["photo", "blocked"] for arm in arms for s in SEEDS
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        pred = pd.DataFrame(dict(pool.map(work, jobs)))
    pred.to_csv(d / "cv_predictions.csv.gz", index_label="id")
    out = []
    for name, arm, s in jobs:
        v = pred[f"{name}_{arm}_s{s}"].to_numpy()
        for group, subset in [
            ("BC", np.ones(len(q), bool)),
            ("B", q.group == "B"),
            ("C", q.group == "C"),
        ]:
            for tag, sel in [("all", subset)] + [
                (str(f), subset & (q[name] == f)) for f in range(3)
            ]:
                m = counts(cm_for(y[sel], v[sel]))
                out.append(
                    {
                        "design": name,
                        "arm": arm,
                        "seed": s,
                        "group": group,
                        "fold": tag,
                        **m,
                    }
                )
    out = pd.DataFrame(out)
    out.to_csv(d / "cv_scores.csv", index=False)
    out[out.fold == "all"].drop(columns=["fold", "seed"]).groupby(
        ["design", "group", "arm"]
    ).mean().reset_index().to_csv(d / "cv_means.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
