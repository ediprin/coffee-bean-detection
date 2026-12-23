"""Post-hoc class audit from saved per-object labels, cross-checked against full matrices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run(results, output):
    if not __debug__:
        raise RuntimeError("Do not disable validation checks")
    output.mkdir(exist_ok=False, parents=True)
    frame = pd.read_csv(results / "fusion_classes.csv")
    totals = pd.read_csv(results / "fusion.csv")
    names = (
        frame[["id", "class_name"]]
        .drop_duplicates()
        .set_index("id")
        .class_name.to_dict()
    )
    assert sorted(names) == list(range(21))
    names[21] = "unmatched"
    groups = {
        "main": range(18),
        "beans": range(12),
        "husks": range(12, 18),
        "holes": range(2),
        "local": range(3),
        "normal": [10],
    }
    rows = []
    trans = []
    with np.load(results / "fusion_stats.npz", allow_pickle=False) as z:
        for name in ["bc_iso", "group_a"]:
            obs = pd.read_csv(results / f"fusion_{name}_objects.csv")
            y = obs.class_id.to_numpy()
            for seed in range(3):
                for mode in ["MIX", "ROI", "MIX_FIX", "ROI_FIX"]:
                    pred = obs[f"{mode}_s{seed}"].to_numpy()
                    assert ((0 <= pred) & (pred <= 21)).all() and (
                        (0 <= y) & (y < 21)
                    ).all()
                    cm = z[f"{name}_{mode}_s{seed}_cm"]
                    counts = np.bincount(y * 22 + pred, minlength=21 * 22).reshape(
                        21, 22
                    )
                    np.testing.assert_array_equal(cm[:21], counts)
                    n = counts.sum(1)
                    correct = np.diag(counts)
                    positives = counts[:, :21].sum(0) + cm[21, :21]
                    f = 2 * correct / (n + positives)
                    table = frame.query(
                        "split==@name and mode==@mode and seed==@seed"
                    ).sort_values("id")
                    np.testing.assert_allclose(table.f1, f, rtol=1e-10)
                    np.testing.assert_array_equal(table.fp, positives - correct)
                    met = totals.query(
                        "split==@name and mode==@mode and seed==@seed"
                    ).iloc[0]
                    assert np.isclose(met.macro_f1, f[:18].mean()) and np.isclose(
                        met.macro_local, f[:3].mean()
                    )
                    for i in range(21):
                        for j in range(22):
                            trans.append(
                                [
                                    name,
                                    seed,
                                    mode,
                                    i,
                                    names[i],
                                    j,
                                    names[j],
                                    int(counts[i, j]),
                                ]
                            )
                    for group, ids in groups.items():
                        rows.append(
                            [
                                name,
                                seed,
                                mode,
                                group,
                                n[ids].sum(),
                                correct[ids].sum(),
                                f[ids].mean(),
                            ]
                        )
    tab = pd.DataFrame(
        rows, columns=["split", "seed", "mode", "group", "gt", "correct", "macro_f1"]
    )
    tab.to_csv(output / "subsets.csv", index=False)
    tab.drop(columns="seed").groupby(["split", "mode", "group"]).mean().to_csv(
        output / "subsets_means.csv"
    )
    tx = pd.DataFrame(
        trans,
        columns=[
            "split",
            "seed",
            "mode",
            "gt_id",
            "gt_name",
            "pred_id",
            "pred_name",
            "count",
        ],
    )
    tx.to_csv(output / "transitions.csv", index=False)
    tx.drop(columns="seed").groupby(
        ["split", "mode", "gt_id", "gt_name", "pred_id", "pred_name"]
    )["count"].mean().to_csv(output / "transitions_means.csv")
    agg = (
        frame.query("id < 18 and mode in ['MIX','ROI']")
        .groupby(["split", "id", "class_name", "mode"])[
            ["gt", "tp", "fp", "f1", "mask_ap"]
        ]
        .mean()
        .unstack()
    )
    delta = agg.copy()
    delta.columns = [k + "_" + m for k, m in delta.columns]
    delta["delta_f1_pp"] = 100 * (agg.f1.ROI - agg.f1.MIX)
    delta["delta_tp"] = agg.tp.ROI - agg.tp.MIX
    delta.to_csv(output / "by_class.csv")
    print(
        "Cross-checked 24 matrices against per-object decisions and verified 18-class/local F1."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.results, args.output)
