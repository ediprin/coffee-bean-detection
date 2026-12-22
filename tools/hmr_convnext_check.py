"""Recompute object scores with scikit-learn and check consistency of all splits and heads."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_convnext_eval import read_predictions
from hmr_convnext_models import ARMS, SEEDS, SPLITS, Fusion
from hmr_convnext_predict import predict_arrays
from sklearn.metrics import f1_score


def independent(y, p, record):
    assert len(y) == len(p) and np.all(p >= 0) and np.all(p <= 21)
    s = f1_score(y, p, labels=np.arange(18), average=None, zero_division=0)
    np.testing.assert_allclose(
        [s.mean(), s[:2].mean(), s[11]],
        [record.macro18, record.mean_f1_holes, record.f1_broken],
        rtol=0,
        atol=1e-10,
    )
    assert ((p == y) & (y < 2)).sum() == record.correct_holes
    assert ((p == y) & (y < 18)).sum() == record.correct


def check(d, o):
    torch.set_num_threads(1)
    meta = pd.read_csv(d / "patterns.csv")
    folds = pd.read_csv(d / "cv5_membership.csv.gz")
    assert np.array_equal(meta.id, folds.id)
    for s in SPLITS:
        assert folds.groupby("cluster90")[f"blocked_{s}"].nunique().max() == 1
        assert folds.groupby("image")[f"photo_{s}"].nunique().max() == 1
    y = meta.class_id.to_numpy()
    cv = pd.read_csv(o / "cv_runs.csv").query("group=='BC'")
    assert len(cv) == 2 * 5 * 3 * 2 * len(ARMS)
    for (design, s, seed), z in cv.groupby(["design", "split", "seed"]):
        preds = read_predictions(o, f"cv_{design}_{s}", seed)
        for row in z.itertuples():
            independent(y, preds[row.head + "__" + row.arm], row)
    print("CV metric rows checked", len(cv), flush=True)
    tab = pd.read_csv(o / "object_predictions.csv.gz")
    stats = pd.read_csv(o / "transfer_runs.csv")
    assert len(stats) == 4 * 3 * 2 * len(ARMS)
    for row in stats.itertuples():
        a = tab[(tab.task == row.task) & (tab.seed == row.seed)]
        p = a[row.head + "__" + row.arm].to_numpy()
        if row.task in ["fixed", "lin55"]:
            assert (p == 21).sum() == (a.roi < 0).sum()
            assert np.all(p[a.roi < 0] == 21)
        independent(a.class_id.to_numpy(), p, row)
    print("Transfer metric rows checked", len(stats), flush=True)
    sem = np.concatenate([np.load(o / f"{k}_embedding.npy") for k in "CP"])
    local = pd.concat([pd.read_csv(d / f"{k}.csv.gz") for k in "CP"]).to_numpy(
        dtype="float32"
    )
    with np.load(o / "heads/ridge_B.npz") as z:
        np.testing.assert_array_equal(
            predict_arrays(z, sem, local),
            read_predictions(o, "transfer_BC", 0)["ridge__S_GID"],
        )
    for k in SEEDS:
        rec = torch.load(
            o / "heads" / f"S_GID_s{k}.pt", map_location="cpu", weights_only=True
        )
        model = Fusion()
        model.load_state_dict(rec["model"])
        model.eval()

        def inputs(a, part, record=rec):
            return torch.tensor(
                np.clip(
                    (a - record["mean_" + part].numpy())
                    / record["std_" + part].numpy(),
                    -5,
                    5,
                ),
                dtype=torch.float32,
            )

        with torch.no_grad():
            p = model(inputs(sem, "s"), inputs(local, "l")).argmax(1).numpy()
        np.testing.assert_array_equal(
            p, read_predictions(o, "transfer_BC", k)["mlp__S_GID"]
        )
    print("Exported classifiers checked on", len(sem), "examples each.")
    order = pd.read_csv(o / "order30.csv")
    assert order.permutation.nunique() == 31
    assert len(order) == 7 * 31
    checks = pd.read_csv(o / "inference_check.csv")
    assert np.array_equal(checks.expected, checks.live_label)
    print(
        "Stored inference checks",
        checks.image.nunique(),
        "photos",
        len(checks),
        "boxes",
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
