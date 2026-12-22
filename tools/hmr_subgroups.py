"""Paired nonparametric intervals for changes in the number of correctly labelled objects."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def contrasts(root):
    with np.load(root / "top1.npz") as r:
        labels = r["images"]
        top = r["stats"]
    n = len(labels)
    mult = np.random.default_rng(26019).multinomial(n, np.full(n, 1 / n), size=5000)
    runs = {"top1": top}
    for name in ("orig_55", "raw_55", "low_55"):
        vals = []
        for seed in range(3):
            with np.load(root / f"{name}_s{seed}.npz") as r:
                if not np.array_equal(labels, r["images"]) or not np.array_equal(
                    top[:, 2], r["stats"][:, 2]
                ):
                    raise ValueError("Validation membership mismatch")
                vals.append(r["stats"])
        runs[name] = np.mean(vals, axis=0)
    rows = []
    for name, part in [
        ("all", slice(0, 18)),
        ("bean", slice(0, 12)),
        ("skin", slice(12, 18)),
        ("local", slice(0, 3)),
        ("other_bean", slice(3, 12)),
    ]:
        gt = top[:, 2, part].sum(1)
        for b in ("top1", "low_55", "raw_55"):
            v = runs["orig_55"][:, 0, part].sum(1)
            u = runs[b][:, 0, part].sum(1)
            den = mult @ gt
            delta = 100 * (mult @ (v - u))[den > 0] / den[den > 0]
            rows.append(
                [
                    name,
                    b,
                    gt.sum(),
                    v.sum(),
                    u.sum(),
                    100 * (v - u).sum() / gt.sum(),
                    *np.percentile(delta, [2.5, 97.5]),
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "subset",
            "reference",
            "n",
            "orig_correct",
            "reference_correct",
            "diff_pp",
            "low_pp",
            "high_pp",
        ],
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    d = contrasts(root)
    print(d.round(3).to_string(index=False))
    d.to_csv(root / "subgroups.csv", index=False)
