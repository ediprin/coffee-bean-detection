"""Post-hoc controls for repeated source examples and changed feature dimensionality."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_groups import components
from hmr_local_stats import effects, measures, subsets
from hmr_local_study import SEEDS, aligned_new, read
from sklearn.ensemble import ExtraTreesClassifier


def weights(ids, labels, edges):
    # Use only within-source shortlists, which were retrieved independently.
    inside = edges[edges.i.isin(ids) & edges.j.isin(ids)].copy()
    lookup = dict(zip(ids, range(len(ids)), strict=True))
    inside.i = inside.i.map(lookup)
    inside.j = inside.j.map(lookup)
    z = pd.DataFrame(
        {"class_id": labels, "cluster": components(len(labels), inside, 0.90)}
    )
    k = z.groupby(["class_id", "cluster"]).cluster.transform("size")
    n = z.groupby("class_id").cluster.transform("size")
    u = z.groupby("class_id").cluster.transform("nunique")
    w = n / (k * u)
    np.testing.assert_allclose(
        w.groupby(z.class_id).sum(), z.class_id.value_counts().sort_index()
    )
    return w.to_numpy()


def fit(d):
    meta = pd.read_csv(d / "patterns.csv")
    edges = pd.read_csv(d / "neighbors.csv.gz")
    for direction in ["BC", "CB"]:
        source, target = direction
        z = meta[meta.group == source]
        y = z.class_id.to_numpy()
        w = weights(z.id.to_numpy(), y, edges)
        sources = [source, target] + (["P"] if target == "C" else [])
        data = {name: [read(d, name, arm) for arm in ["GI", "GID"]] for name in sources}
        predictions = {}
        for seed in SEEDS:
            rng = np.random.default_rng(7500 + seed)
            noise = [
                np.c_[data[name][0], rng.random((len(data[name][0]), 35))]
                for name in sources
            ]
            for model, idx, limit, balance in [
                ("GI_equal", 0, "sqrt", True),
                ("GID_equal", 1, "sqrt", True),
                ("GID_limit7", 1, 7, False),
                ("GI_noise", None, "sqrt", False),
            ]:
                x = noise if idx is None else [data[g][idx] for g in sources]
                clf = ExtraTreesClassifier(
                    n_estimators=256,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=seed,
                    max_features=limit,
                    n_jobs=1,
                )
                clf.fit(x[0], y, sample_weight=w if balance else None)
                for g, a in zip(sources[1:], x[1:], strict=True):
                    predictions[g, seed, model] = clf.predict(a)
            print(direction, seed, flush=True)
        for task in ["gt_" + direction] + (
            ["det_BC", "fixed_BC"] if target == "C" else []
        ):
            t = pd.read_csv(d / f"{task}_pred.csv.gz")
            cols = [
                "seed",
                "image",
                "gt",
                "id",
                "roi",
                "class_id",
                "base",
                "all_GI",
                "all_GID",
            ]
            t = t[cols].copy()
            for k in ["GI_equal", "GID_equal", "GID_limit7", "GI_noise"]:
                t[k] = 21
                for seed in SEEDS:
                    sel = t.seed == seed
                    t.loc[sel, k] = aligned_new(
                        t.loc[sel, "base"].to_numpy(),
                        t.loc[sel, "roi"].to_numpy(),
                        predictions[target if task.startswith("gt") else "P", seed, k],
                    )
            t.to_csv(d / f"{task}_control.csv.gz", index=False)


def analyse(d):
    stats = []
    intervals = []
    meta = pd.read_csv(d / "patterns.csv")
    for task in ["gt_BC", "gt_CB", "det_BC", "fixed_BC"]:
        data = pd.read_csv(d / f"{task}_control.csv.gz")
        exclusions = subsets(meta, d, task[-1])
        for name in (
            ["all", "no_top2_multi", "no_repeated_holes"]
            if task == "det_BC"
            else ["all"]
        ):
            t = data[~data.image.isin(exclusions[name])]
            v = measures(
                t,
                [
                    "base",
                    "all_GI",
                    "all_GID",
                    "GI_equal",
                    "GID_equal",
                    "GID_limit7",
                    "GI_noise",
                ],
            )
            v["subset"] = name
            v["task"] = task
            stats.append(v)
            # Contrast controls with their respective reference.
            for base, others in [
                ("all_GI", ["all_GID", "GID_limit7", "GI_noise", "GI_equal"]),
                ("all_GID", ["GID_equal"]),
            ]:
                tab = t[["seed", "image", "class_id", base, *others]].rename(
                    columns={base: "base", **{v: "cmp_" + v for v in others}}
                )
                z = effects(tab, ["base", *["cmp_" + v for v in others]])
                z.model = z.model.str.removeprefix("cmp_")
                z["reference"] = base
                z["subset"] = name
                z["task"] = task
                intervals.append(z)
    pd.concat(intervals).to_csv(d / "control_intervals.csv", index=False)
    ref = pd.concat(stats)
    ref.to_csv(d / "control_seeds.csv", index=False)
    ref.drop(columns="seed").groupby(
        ["task", "subset", "model"]
    ).mean().reset_index().to_csv(d / "control_means.csv", index=False)


if __name__ == "__main__":
    d = Path(sys.argv[1])
    fit(d)
    analyse(d)
