"""Descriptive paired perturbation of evaluation weights, conditional on fixed models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_abc_audit import BLOCK_SHA, checked_file, required
from hmr_abc_eval import PAIRS
from hmr_abc_fit import SEEDS, VIEWS, dataset


def stats(y, pred, group):
    n = group.max() + 1
    z = np.zeros((n, 3, 21), dtype=np.float64)
    tp = y == pred
    np.add.at(z[:, 0], (group[tp], y[tp]), 1)
    np.add.at(z[:, 1], (group, pred), 1)
    np.add.at(z[:, 2], (group, y), 1)
    return z[:, :, :18].reshape(n, 54)


def macro(z, weights):
    # First row has unit weights and reproduces the unweighted score.
    sums = (weights @ z).reshape(len(weights), 3, 18)
    return (2 * sums[:, 0] / (sums[:, 1] + sums[:, 2])).mean(1)


def analyze(abc, reference, out):
    checked_file(reference / "membership.csv", BLOCK_SHA)
    blocks = pd.read_csv(reference / "membership.csv")[
        ["image", "block"]
    ].drop_duplicates()
    required(blocks.image.is_unique, "Block ambiguity")
    t = dataset(abc / "audit")
    df = pd.read_csv(abc / "results/predictions.csv.gz")
    table = df.query("role=='test' and set=='official' and view=='NATIVE'").sort_values(
        "object_id"
    )
    np.testing.assert_array_equal(table.object_id, t.index)
    np.testing.assert_array_equal(table.y, t.class_id)
    np.testing.assert_array_equal(table.fold, t.group)
    t["unit"] = t.image.map(blocks.set_index("image").block)
    required(t.unit.isna().eq(t.group.eq("A")).all(), "Block coverage changed")
    expected = (
        pd.read_csv(abc / "results/contrasts.csv")
        .query("role=='test' and set=='official' and view=='NATIVE'")
        .set_index(["fold", "comparison"])
    )
    rng = np.random.default_rng(241226)
    output = []
    for fold, n in zip("ABC", (1351, 273, 54), strict=True):
        d = t[t.group == fold]
        rows = table[table.fold == fold]
        units = d.image if fold == "A" else d.unit
        group, labels = pd.factorize(units, sort=True)
        required(len(labels) == n and min(group) >= 0, "Unit count mismatch")
        weights = np.vstack([np.ones((1, n)), rng.exponential(size=(5000, n))])
        y = rows.y.to_numpy()
        scores = {}
        for mode in VIEWS:
            scores[mode] = np.mean(
                [
                    macro(stats(y, rows[f"{mode}_s{seed}"].to_numpy(), group), weights)
                    for seed in SEEDS
                ],
                axis=0,
            )
        for a, b in PAIRS:
            name = a + "-" + b
            values = 100 * (scores[a] - scores[b])
            np.testing.assert_allclose(
                values[0], expected.loc[(fold, name), "macro18_pp"], atol=1e-9, rtol=0
            )
            lo, hi = np.quantile(values[1:], [0.025, 0.975])
            output.append(
                {
                    "fold": fold,
                    "unit": "photo" if fold == "A" else "visual block",
                    "n": n,
                    "draws": 5000,
                    "comparison": name,
                    "delta_pp": values[0],
                    "p025_pp": lo,
                    "p975_pp": hi,
                }
            )
    pd.DataFrame(output).to_csv(out, index=False, float_format="%.10g", mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("abc", "reference", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    analyze(a.abc, a.reference, a.out)
