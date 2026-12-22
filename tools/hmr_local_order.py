"""Separate the distribution of contrast from angular order, on unchanged candidates."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_features import RADII
from hmr_local_stats import effects, measures
from hmr_local_study import SEEDS, aligned_new, learn


def reorder(frame, data, mode, random=None):
    x = frame.copy()
    v = data["values"].astype(float)
    ix = data["index"]
    owner = data["owner"]
    rad = data["radius"]
    q = np.sort(v, axis=1)[:, 3]
    if mode == "unordered":
        score = q
    else:
        if mode == "shuffle":
            v = random.permuted(v, axis=1)
        harmonics = np.abs(np.fft.rfft(v, axis=1) / 16)
        for k in (1, 2):
            for j in range(5):
                x[f"d_h{k}_{j}"] = np.where(ix[:, j] < 0, 0, harmonics[ix[:, j], k])
        score = q - harmonics[:, 2]
    selected = np.where(ix < 0, 0, score[ix])
    for j in range(5):
        x[f"d_score_{j}"] = selected[:, j]
    for r in RADII:
        out = np.zeros(len(x))
        sel = rad == r
        np.maximum.at(out, owner[sel], score[sel])
        x[f"d_best_r{r}"] = out
    for t in (25, 50, 80):
        x[f"d_count{t}"] = (selected > t).sum(axis=1)
    ranks = -np.sort(-selected, axis=1)
    for j in range(3):
        x[f"d_max{j}"] = ranks[:, j]
    if mode == "unordered":
        x = x[[col for col in x if not col.startswith(("d_h1_", "d_h2_", "d_score_"))]]
        assert x.shape[1] == 74
    return x.to_numpy()


def main(d):
    names = ["unordered", *[f"shuffle{k}" for k in range(5)]]
    arrays = {}
    for group in "BCP":
        df = pd.read_csv(d / f"{group}.csv.gz")
        with np.load(d / f"spokes_{group}.npz") as rec:
            data = dict(rec)
        np.testing.assert_allclose(
            reorder(df, data, "original"), df.to_numpy(), rtol=1e-7, atol=1e-7
        )
        for k, name in enumerate(names):
            arrays[group, name] = reorder(
                df,
                data,
                "unordered" if name == "unordered" else "shuffle",
                np.random.default_rng([261223, ord(group), k]),
            )
    meta = pd.read_csv(d / "patterns.csv")
    all_runs = []
    intervals = []
    for direction in ["BC", "CB"]:
        src, tgt = direction
        y = meta.loc[meta.group == src, "class_id"].to_numpy()
        predictions = {}
        for name in names:
            a = arrays[tgt, name]
            v = np.concatenate([a, arrays["P", name]]) if direction == "BC" else a
            for s in SEEDS:
                p = learn(arrays[src, name], y, v, np.arange(21), s).argmax(1)
                predictions[tgt, name, s] = p[: len(a)]
                if direction == "BC":
                    predictions["P", name, s] = p[len(a) :]
            print(direction, name, flush=True)
        for task in ["gt_" + direction] + (
            ["det_BC", "fixed_BC"] if direction == "BC" else []
        ):
            t = pd.read_csv(d / f"{task}_pred.csv.gz")[
                ["image", "id", "seed", "roi", "class_id", "base", "all_GI", "all_GID"]
            ]
            group = tgt if task.startswith("gt") else "P"
            for name in names:
                t[name] = 21
                for s in SEEDS:
                    ix = t.seed == s
                    t.loc[ix, name] = aligned_new(
                        t.loc[ix, "base"].to_numpy(),
                        t.loc[ix, "roi"].to_numpy(),
                        predictions[group, name, s],
                    )
            t.to_csv(d / f"{task}_order.csv.gz", index=False)
            results = measures(t, ["all_GI", "all_GID", *names])
            results["task"] = task
            all_runs.append(results)
            z = t[
                ["image", "class_id", "seed", "unordered", "all_GI", "all_GID"]
            ].rename(columns={"unordered": "base", "all_GI": "GI", "all_GID": "GID"})
            v = effects(z, ["base", "GI", "GID"])
            v["task"] = task
            v["reference"] = "unordered"
            intervals.append(v)
    out = pd.concat(all_runs)
    out.to_csv(d / "order_seeds.csv", index=False)
    out["kind"] = out.model.str.replace(r"shuffle[0-9]", "shuffle", regex=True)
    out.drop(columns=["seed", "model"]).groupby(
        ["task", "kind"]
    ).mean().reset_index().to_csv(d / "order_means.csv", index=False)
    pd.concat(intervals).to_csv(d / "order_intervals.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
