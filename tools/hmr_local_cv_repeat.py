"""Sensitivity of pooled out-of-fold results to four additional partition seeds."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_cv import splits
from hmr_local_stats import cm_for, counts
from hmr_local_study import SEEDS, learn, read


def run(d):
    q = pd.read_csv(d / "cv_membership.csv")
    ref = pd.read_csv(d / "cv_predictions.csv.gz")
    y = q.class_id.to_numpy()
    arms = ["G", "GI", "GID"]
    models = {arm: np.concatenate([read(d, g, arm) for g in "BC"]) for arm in arms}
    parts = q[["id", "image", "block", "cluster90", "class_id"]].copy()
    stats = []
    predictions = {}
    for r in range(5):
        seed = 261223 + r
        for name, key in [("photo", "image"), ("blocked", "block")]:
            fold = splits(q, key, seed)
            if r == 0:
                np.testing.assert_array_equal(fold, q[name])
            cp = q.assign(fold=fold)
            shared = cp.groupby("cluster90").fold.transform("nunique") > 1
            if name == "blocked":
                assert not shared.any()
            tag = f"{name}_{seed}"
            parts[tag] = fold

            def work(job, f=fold, design=name, rep=r):
                arm, s = job
                if rep == 0:
                    return arm, s, ref[f"{design}_{arm}_s{s}"].to_numpy()
                xx = models[arm]
                pred = np.full(len(y), -1)
                for k in range(3):
                    sel = f == k
                    pred[sel] = learn(
                        xx[~sel], y[~sel], xx[sel], np.arange(21), s
                    ).argmax(1)
                assert np.all(pred >= 0)
                return arm, s, pred

            with ThreadPoolExecutor(max_workers=3) as pool:
                for arm, s, pred in pool.map(
                    work, [(arm, s) for arm in arms for s in SEEDS]
                ):
                    predictions[f"{tag}_{arm}_{s}"] = pred
                    vals = counts(cm_for(y, pred))
                    stats.append(
                        {
                            "design": name,
                            "split_seed": seed,
                            "arm": arm,
                            "seed": s,
                            "shared": shared.sum(),
                            "shared_holes": (shared & (y < 2)).sum(),
                            **vals,
                        }
                    )
            print(tag, flush=True)
    parts.to_csv(d / "cv5_membership.csv.gz", index=False)
    pd.DataFrame(predictions).to_csv(d / "cv5_predictions.csv.gz", index_label="id")
    z = pd.DataFrame(stats)
    z.to_csv(d / "cv5_scores.csv", index=False)
    z.drop(columns="seed").groupby(
        ["design", "split_seed", "arm"]
    ).mean().reset_index().to_csv(d / "cv5_summary.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
