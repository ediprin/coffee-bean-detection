"""Independent checks of post-hoc strata and native comparisons in the published experiment."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hmr_res1280_strata import nearest

ROOT = (
    Path(__file__).resolve().parents[1] / "docs/evidence/auliya-1280-2026-12-24/results"
)


def test_equal_distance_to_training_size():
    eps = 1e-5
    m = 1 / np.sqrt(2.0)
    assert nearest([0.25, m - eps, m, m + eps, 1.0, 2.0]).tolist() == [
        "near1280",
        "near1280",
        "tie",
        "near640",
        "near640",
        "near640",
    ]
    for x in (np.nan, 0.0, -0.1, np.inf):
        with pytest.raises(ValueError):
            nearest([x])


@pytest.mark.parametrize(
    "split,aggregate,areas,n",
    [("bc_iso", "BC", ("B", "C"), 302), ("group_a", "A", ("V1", "V2"), 1160)],
)
def test_membership_and_counts(split, aggregate, areas, n):
    base = pd.read_csv(ROOT / split / "objects.csv")
    where = pd.read_csv(ROOT / "strata" / "ratios.csv")
    u = where[where.group.isin(areas)]
    keys = ["image", "gt_index", "class_id"]
    table = base[base.class_id < 18].merge(
        u[keys + ["ratio", "closer"]], on=keys, validate="one_to_one"
    )
    assert len(u) == len(table) == n
    assert (table.closer == "near1280").equals(table.ratio**2 < 0.5)
    published = pd.read_csv(ROOT / "strata" / "summary.csv").set_index(
        ["subset", "closer"]
    )
    for name, sub in [(aggregate, table), *table.groupby("group")]:
        for k, c in [("all", sub), *sub.groupby("closer")]:
            r = published.loc[(name, k), :]
            assert r.n == len(c)
            for size in ("640", "1280"):
                pred = c["YOLO" + size]
                assert r["correct" + size] == (pred == c.class_id).sum()
                assert r["miss" + size] == (pred == 21).sum()
                assert (
                    r["weak_only" + size]
                    == ((pred == 21) & c["YOLO" + size + "_found001"]).sum()
                )
            assert r.gain - r.loss == r.net == r.correct1280 - r.correct640
            assert r.ROI640_correct == pytest.approx(
                np.mean(
                    [(c[f"ROI640_s{seed}"] == c.class_id).sum() for seed in range(3)]
                )
            )
    if split == "group_a":
        np.testing.assert_array_equal(table.YOLO640_found001, table.YOLO1280_found001)


@pytest.mark.parametrize("split", ["bc_iso", "group_a"])
def test_reported_macro_includes_unmatched_predictions(split):
    frame = pd.read_csv(ROOT / split / "seeds.csv")
    tab = pd.read_csv(ROOT / split / "objects.csv")
    with np.load(ROOT / split / "stats.npz", allow_pickle=False) as z:
        for row in frame.itertuples():
            name = row.mode if row.seed < 0 else f"{row.mode}_s{row.seed}"
            c = z[name + "_cm"]
            truth = c[:18].sum(axis=1)
            predicted = c[:, :18].sum(axis=0)
            f1 = 2 * np.diag(c)[:18] / (truth + predicted)
            assert f1.mean() == pytest.approx(row.macro_f1)
            assert f1[:3].mean() == pytest.approx(row.macro_local)
            assert row.unmatched == c[21, :21].sum()
            np.testing.assert_array_equal(
                z[name + "_stats"].sum(axis=0),
                np.stack([np.diag(c)[:18], predicted, truth]),
            )
            assert (
                row.correct == ((tab[name] == tab.class_id) & (tab.class_id < 18)).sum()
            )
