"""Post hoc robustness. Keep all photos connected by a retrieved pattern together."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_stats import image_features, reduce_metrics
from hmr_local_study import SEEDS
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def blocks(meta):
    result = []
    for group, t in meta.groupby("group"):
        i, names = pd.factorize(t.image, sort=True)
        data = {"image": names, "group": group}
        for suffix in (80, 90, 95):
            j, patterns = pd.factorize(t[f"cluster{suffix}"], sort=True)
            a = coo_matrix(
                (np.ones(len(i)), (i, j)), shape=(len(names), len(patterns))
            ).tocsr()
            _, z = connected_components(a @ a.T, directed=False)
            data[f"block{suffix}"] = z
        result.append(pd.DataFrame(data))
    return pd.concat(result, ignore_index=True)


def table(t, unit, models):
    n = t[unit].max() + 1
    samples = []
    for s in SEEDS:
        frame = t.loc[t.seed == s]
        ids = frame[unit].to_numpy()
        samples.append(
            [
                image_features(ids, frame.class_id.to_numpy(), frame[k].to_numpy(), n)
                for k in models
            ]
        )
    return np.array(samples).transpose(2, 0, 1, 3).copy()


def run(d):
    meta = pd.read_csv(d / "patterns.csv")
    assignment = blocks(meta)
    assignment.to_csv(d / "photo_blocks.csv", index=False)
    summary = []
    leave = []
    for task in ["gt_BC", "gt_CB", "det_BC", "fixed_BC"]:
        df = pd.read_csv(d / f"{task}_pred.csv.gz")
        t = df.merge(assignment, on="image", validate="m:1")
        assert len(t) == len(df)
        models = ["base", "all_GI", "all_GID"]
        for threshold in (80, 90, 95):
            unit = f"block{threshold}"
            a = table(t, unit, models)
            n = len(a)
            rng = np.random.default_rng(261223)
            weights = rng.exponential(1, (5000, n))
            # Normalization by sum of weights cancels in ratios.
            dist = reduce_metrics(
                (weights @ a.reshape(n, -1)).reshape(-1, *a.shape[1:])
            )
            observed = reduce_metrics(a.sum(0))
            loo = reduce_metrics(a.sum(0, keepdims=True) - a)
            sizes = t.groupby(unit).image.nunique()
            for metric, orig in observed.items():
                for ref in ["all_GI", "base"]:
                    r = models.index(ref)
                    obs = 100 * (orig[:, 2] - orig[:, r]).mean()
                    wl = 100 * (dist[metric][:, :, 2] - dist[metric][:, :, r]).mean(1)
                    zz = 100 * (loo[metric][:, :, 2] - loo[metric][:, :, r]).mean(1)
                    lo, hi = np.quantile(wl, [0.025, 0.975])
                    summary.append(
                        [
                            task,
                            threshold,
                            metric,
                            "all_GID",
                            ref,
                            obs,
                            n,
                            sizes.max(),
                            lo,
                            hi,
                            np.nanmin(zz),
                            np.nanmax(zz),
                            np.isfinite(zz).sum(),
                        ]
                    )
                    if threshold == 90 and ref == "all_GI":
                        leave.extend(
                            [
                                [task, metric, i, int(sizes[i]), v]
                                for i, v in enumerate(zz)
                            ]
                        )
    pd.DataFrame(
        summary,
        columns=[
            "task",
            "corr_x100",
            "metric",
            "model",
            "ref",
            "delta_pp",
            "blocks",
            "max_photos",
            "weighted_low",
            "weighted_high",
            "loo_min",
            "loo_max",
            "loo_valid",
        ],
    ).to_csv(d / "blocks.csv", index=False)
    pd.DataFrame(
        leave, columns=["task", "metric", "omitted_block", "photos_removed", "delta_pp"]
    ).to_csv(d / "leave_one_block.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
