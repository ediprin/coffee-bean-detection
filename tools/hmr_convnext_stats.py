"""Paired performance and sensitivity, repeated splits and seeds kept together."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_convnext_eval import metrics, read_predictions
from hmr_convnext_models import ARMS, SEEDS, SPLITS
from hmr_local_stats import cm_for, image_features, reduce_metrics


def weighted_effects(array, reps=5000):
    # [trial, arm, cluster, #sufficient statistics] with common multipliers.
    tt, aa, n, width = array.shape
    cols = array.transpose(2, 0, 1, 3).reshape(n, -1)
    full = reduce_metrics(array.sum(2))
    rng = np.random.default_rng(261223)
    units = []
    for j in range(0, reps, 80):
        w = rng.exponential(1, size=(min(80, reps - j), n))
        draw = (w @ cols).reshape(-1, tt, aa, width)
        units.append({k: v.mean(1) for k, v in reduce_metrics(draw).items()})
    out = []
    comparisons = [("S_GID", r) for r in ("S_GI", "S", "S_U", "S_perm", "GID")] + [
        ("S_GI", "S"),
        ("S_U", "S_GI"),
    ]
    for metric, values in full.items():
        draws = np.concatenate([v[metric] for v in units])
        for a, b in comparisons:
            i, k = ARMS.index(a), ARMS.index(b)
            ds = 100 * (values[:, i] - values[:, k])
            low, high = np.quantile(100 * (draws[:, i] - draws[:, k]), [0.025, 0.975])
            out.append(
                {
                    "model": a,
                    "ref": b,
                    "metric": metric,
                    "delta_pp": ds.mean(),
                    "low": low,
                    "high": high,
                    "blocks": n,
                    "trial_min": ds.min(),
                    "trial_max": ds.max(),
                }
            )
    return pd.DataFrame(out)


def paired_data(y, block, values):
    i, _ = pd.factorize(block, sort=True)
    return np.array([image_features(i, y, p, i.max() + 1) for p in values])


def sensitivity(d, o, head="mlp"):
    prefix = "" if head == "mlp" else "ridge_"
    all_scores = pd.read_csv(o / "object_predictions.csv.gz")
    q = pd.read_csv(d / "patterns.csv")
    imgs = pd.read_csv(d / "photo_blocks.csv")
    assert imgs.image.is_unique
    cluster_blocks = pd.read_csv(d / "cv5_membership.csv.gz")
    outputs = []
    subsets = []
    patterns = []
    classes = []
    changes = []
    dup = q.groupby("cluster90").group.nunique()
    both = set(q[q.cluster90.isin(dup[dup > 1].index)].image)
    ov = pd.read_csv(d / "overlap.csv.gz")
    conflict = set(ov.loc[(ov.mask_iou >= 0.8) & ov.conflict, "image"])
    big = (
        q[(q.group == "C") & (q.class_id == 0)]
        .cluster90.value_counts()
        .nlargest(2)
        .index
    )
    assert set(big) == {1109, 1112}
    remove = set(q[q.cluster90.isin(big)].image)
    assert len(remove) == 20
    for task in ["fixed", "lin55", "gt_BC", "gt_CB"]:
        t = all_scores[all_scores.task == task].merge(
            imgs[["image", "block90"]], on="image", validate="m:1"
        )
        t = t.merge(q[["id", "cluster90"]], on="id", how="left", validate="m:1")
        assert len(t) == sum(all_scores.task == task)
        store = []
        for seed, z in t.groupby("seed"):
            y = z.class_id.to_numpy()
            cols = [head + "__" + v for v in ARMS]
            store.append(paired_data(y, z.block90, [z[k].to_numpy() for k in cols]))
            for arm in ARMS:
                p = z[head + "__" + arm].to_numpy()
                cm = cm_for(y, p)
                for j in range(21):
                    pred = cm[:, j].sum()
                    gt = cm[j].sum()
                    tp = cm[j, j]
                    classes.append(
                        [task, seed, arm, j, gt, pred, tp, 2 * tp / (gt + pred)]
                    )
            for a, b in [
                ("S_GID", "S_GI"),
                ("S_GID", "S"),
                ("S_GID", "S_U"),
                ("S_GID", "S_perm"),
            ]:
                new = z[head + "__" + a].to_numpy()
                ref = z[head + "__" + b].to_numpy()
                for key, ix in [
                    ("holes", y < 2),
                    ("multi", y == 0),
                    ("one", y == 1),
                    ("broken", y == 11),
                    ("other15", (y < 18) & (y > 1) & (y != 11)),
                    ("main18", y < 18),
                ]:
                    gain = ((new == y) & (ref != y) & ix).sum()
                    loss = ((new != y) & (ref == y) & ix).sum()
                    changes.append(
                        [task, seed, a, b, key, int(ix.sum()), gain, loss, gain - loss]
                    )
            for label, omitted in [
                ("all", set()),
                ("no_cross", both),
                ("no_conflict", conflict),
                ("no_top2", remove),
            ]:
                if label == "no_top2" and task == "gt_CB":
                    continue
                sel = (~z.image.isin(omitted)).to_numpy()
                ref = z[head + "__S_GI"].to_numpy()[sel]
                for arm in ARMS:
                    p = z[head + "__" + arm].to_numpy()[sel]
                    subsets.append(
                        dict(
                            task=task,
                            seed=seed,
                            arm=arm,
                            subset=label,
                            photos=z.loc[sel, "image"].nunique(),
                            **metrics(y[sel], p, ref),
                        )
                    )
            for c in [0, 1, 11]:
                ss = z[z.class_id == c]
                for grp, example in ss.groupby("cluster90"):
                    correct = {
                        arm: int(np.sum(example[head + "__" + arm] == c))
                        for arm in ARMS
                    }
                    patterns.append(
                        dict(
                            task=task,
                            seed=seed,
                            class_id=c,
                            pattern=int(grp),
                            n=len(example),
                            **correct,
                        )
                    )
        effects = weighted_effects(np.array(store))
        effects["task"] = task
        outputs.append(effects)
        print(task, flush=True)
    for design in ("blocked", "photo"):
        store = []
        y = q.class_id.to_numpy()
        for s in SPLITS:
            for seed in SEEDS:
                data = read_predictions(o, f"cv_{design}_{s}", seed)
                store.append(
                    paired_data(
                        y, cluster_blocks.block, [data[head + "__" + k] for k in ARMS]
                    )
                )
        effects = weighted_effects(np.array(store))
        effects["task"] = design
        outputs.append(effects)
        print(design, flush=True)
    pd.concat(outputs).to_csv(o / f"{prefix}paired.csv", index=False)
    ss = pd.DataFrame(subsets)
    ss.to_csv(o / f"{prefix}sensitivity_runs.csv", index=False)
    ss.drop(columns="seed").groupby(
        ["task", "arm", "subset"]
    ).mean().reset_index().to_csv(o / f"{prefix}sensitivity.csv", index=False)
    pd.DataFrame(patterns).to_csv(o / f"{prefix}patterns.csv", index=False)
    pd.DataFrame(
        classes,
        columns=[
            "task",
            "seed",
            "arm",
            "class_id",
            "true",
            "predicted",
            "correct",
            "f1",
        ],
    ).to_csv(o / f"{prefix}class_metrics.csv", index=False)
    pd.DataFrame(
        changes,
        columns=["task", "seed", "arm", "ref", "group", "n", "gain", "loss", "net"],
    ).to_csv(o / f"{prefix}corrections.csv", index=False)


if __name__ == "__main__":
    for head in ("mlp", "ridge"):
        sensitivity(Path(sys.argv[1]), Path(sys.argv[2]), head)
