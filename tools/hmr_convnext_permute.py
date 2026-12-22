"""Post-hoc order sensitivity of the deterministic linear readout. Not a label test."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_convnext_models import SPLITS, fit_ridge, standard
from hmr_local_order import reorder
from hmr_local_stats import cm_for, counts
from hmr_local_study import aligned_new


def test_order(d, o, first, end):
    q = pd.read_csv(d / "patterns.csv")
    y = q.class_id.to_numpy()
    folds = pd.read_csv(d / "cv5_membership.csv.gz")
    f = pd.read_csv(d / "fixed_BC_pred.csv.gz").query("seed == 0")
    t = pd.read_csv(o / "object_predictions.csv.gz").query("task=='fixed' and seed==0")
    np.testing.assert_array_equal(t.roi, f.roi)
    im = q.loc[q.cluster90.isin([1109, 1112]), "image"].unique()
    assert len(im) == 20
    sel = ~q.image.isin(im).to_numpy()
    fsel = ~f.image.isin(im).to_numpy()
    arrays = []
    parts = {}
    sem = []
    for g in "BCP":
        df = pd.read_csv(d / f"{g}.csv.gz")
        with np.load(d / f"spokes_{g}.npz") as z:
            parts[g] = (df, dict(z))
        sem.append(np.load(o / f"{g}_embedding.npy"))
        arrays.append(df.to_numpy())
    semantic = np.concatenate(sem)
    b = np.flatnonzero(q.group == "B")
    c = np.flatnonzero(q.group == "C")
    partitions = {}
    for s in SPLITS:
        fold = folds[f"blocked_{s}"].to_numpy()
        for i in range(3):
            partitions[s, i] = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
    partitions["BC"] = b, np.r_[c, np.arange(len(y), len(semantic))]
    partitions["CB"] = c, b
    info = {}
    for k, (src, dst) in partitions.items():
        info[k] = (
            standard(semantic, src, dst),
            len(src) / (21 * np.bincount(y[src], minlength=21)),
        )
    rows = []
    preds = {}
    for permutation in range(first, end):
        if permutation == 0:
            local = np.concatenate(arrays).astype("float32")
        else:
            local = np.concatenate(
                [
                    reorder(
                        *parts[g],
                        "shuffle",
                        np.random.default_rng([261223, ord(g), permutation]),
                    )
                    for g in "BCP"
                ]
            ).astype("float32")

        def fit(k, local=local):
            src, dst = partitions[k]
            st, w = info[k]
            return (
                fit_ridge(st, standard(local, src, dst), y[src], w, "S_GID")
                .argmax(1)
                .astype("int16")
            )

        def record(task, s, target, pred, keep, permutation=permutation):
            preds[f"{permutation}_{task}_{s}"] = pred
            for subset, m in [("all", np.ones(len(target), bool)), ("no_top2", keep)]:
                if task == "gt_CB" and subset == "no_top2":
                    continue
                rows.append(
                    dict(
                        permutation=permutation,
                        task=task,
                        split=s,
                        subset=subset,
                        **counts(cm_for(target[m], pred[m])),
                    )
                )

        for s in SPLITS:
            labels = np.full(len(q), -1, dtype=np.int16)
            for k in range(3):
                labels[partitions[s, k][1]] = fit((s, k))
            assert (labels >= 0).all()
            record("blocked", s, y, labels, sel)
        bc = fit("BC")
        proposals = bc[len(c) :]
        fixed = aligned_new(
            np.full(len(f), 21, dtype=np.int16), f.roi.to_numpy(), proposals
        )
        record("fixed", 0, f.class_id.to_numpy(), fixed, fsel)
        record("gt_BC", 0, y[c], bc[: len(c)], sel[c])
        record("gt_CB", 0, y[b], fit("CB"), sel[b])
        if permutation == 0:
            np.testing.assert_array_equal(fixed, t.ridge__S_GID)
        if 1 <= permutation <= 3:
            fp = pd.read_csv(o / "object_predictions.csv.gz")
            np.testing.assert_array_equal(
                fixed,
                fp.loc[
                    (fp.task == "fixed") & (fp.seed == permutation - 1), "ridge__S_perm"
                ],
            )
        print("order", permutation, flush=True)
    pd.DataFrame(rows).to_csv(o / f"shuffle_{first}.csv", index=False)
    np.savez_compressed(o / f"shuffle_{first}.npz", **preds)


def aggregate(o):
    q = pd.concat([pd.read_csv(o / f"shuffle_{k}.csv") for k in (0, 11, 21)])
    assert q.permutation.nunique() == 31
    a = (
        q.drop(columns="split")
        .groupby(["task", "subset", "permutation"])
        .mean()
        .reset_index()
    )
    assert len(a) == 31 * 7
    a.to_csv(o / "order30.csv", index=False)
    out = []
    for (task, subset), s in a.groupby(["task", "subset"]):
        for key in ["mean_f1_holes", "macro18", "correct_holes", "multi_ok", "one_ok"]:
            real = float(s.loc[s.permutation == 0, key].iloc[0])
            values = s.loc[s.permutation > 0, key].to_numpy()
            out.append(
                {
                    "task": task,
                    "subset": subset,
                    "metric": key,
                    "original": real,
                    "shuffled_mean": values.mean(),
                    "min": values.min(),
                    "max": values.max(),
                    "shuffled_at_least_original": int((values >= real).sum()),
                }
            )
    pd.DataFrame(out).to_csv(o / "order30_summary.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        aggregate(Path(sys.argv[1]))
    else:
        test_order(
            Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        )
