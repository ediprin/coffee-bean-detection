"""Verify the published ROI study without importing training or scoring code."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence/auliya-roi-local-2026-12-24"
KEY = ["head", "mode", "arm", "seed"]
ARMS = ("ZERO", "BASIC", "LOCAL", "SHUFFLE")


@pytest.mark.parametrize("seed", range(3))
def test_complete_fit_traces(seed):
    t = pd.read_csv(ROOT / f"fit/train_s{seed}.csv")
    assert len(t) == 200 and t.seed.eq(seed).all() and np.isfinite(t.loss).all()
    assert not t.duplicated(["head", "arm", "epoch"]).any()
    assert set(t.epoch) == set(range(1, 26)) and set(t.arm) == set(ARMS)
    assert (
        t.groupby(["head", "epoch"])[["order", "dropout_rng", "init"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    with np.load(ROOT / f"fit/params_s{seed}.npz", allow_pickle=False) as w:
        for head, arm in product(("original", "refit"), ARMS):
            a = w[f"{head}_{arm}_weight"]
            assert a.shape == (52, 21) and np.isfinite(a).all()
            assert (np.count_nonzero(a) == 0) == (arm == "ZERO")
            if arm == "BASIC":
                assert not np.count_nonzero(a[17:])
            last = t[(t["head"] == head) & (t.arm == arm) & (t.epoch == 25)]
            assert last.norm.item() == pytest.approx(np.linalg.norm(a), rel=1e-6)


@pytest.mark.parametrize(
    "split,n,gt,k", [("bc_iso", 119, 376, 302), ("group_a", 1351, 1352, 1160)]
)
def test_independent_recount(split, n, gt, k):
    d = ROOT / "results" / split
    obj = pd.read_csv(d / "objects.csv")
    table = pd.read_csv(d / "seeds.csv").set_index(KEY)
    means = pd.read_csv(d / "means.csv").set_index(KEY[:-1])
    y = obj.class_id.to_numpy()
    assert obj.image.nunique() == n and len(obj) == gt and (y < 18).sum() == k
    assert len(table) == 48 and len(means) == 16
    assert not table.index.has_duplicates and not means.index.has_duplicates
    byclass = pd.read_csv(d / "classes.csv").set_index(KEY + ["id"]).sort_index()
    with np.load(d / "stats.npz", allow_pickle=False) as z:
        for key, r in table.iterrows():
            tag = "_".join(key[:3]) + f"_s{key[3]}"
            pred = obj[tag].to_numpy()
            cm = z[tag + "_confusion"]
            assert cm.shape == (22, 22) and cm[21, 21] == 0
            counts = np.zeros((22, 22), dtype=int)
            np.add.at(counts, (y, pred), 1)
            np.testing.assert_array_equal(cm[:21], counts[:21])
            tp = np.diag(cm)[:18]
            p = cm[:, :18].sum(0)
            g = cm[:18, :].sum(1)
            f1 = 2 * tp / (p + g)
            assert cm[21, :].sum() == r.unmatched
            assert tp.sum() == r.correct and tp[:3].sum() == r.correct_local
            assert r.correct + r.wrong + r.missed == k
            assert r.missed == cm[:18, 21].sum()
            assert r.macro_f1 == pytest.approx(f1.mean())
            assert r.macro_local == pytest.approx(f1[:3].mean())
            assert r.macro_holes == pytest.approx(f1[:2].mean())
            assert r.f1_normal == pytest.approx(f1[10])
            assert r.mask18 == pytest.approx(byclass.loc[key].iloc[:18].mask_ap.mean())
            np.testing.assert_array_equal(
                z[tag + "_stats"].sum(0), np.stack([tp, p, g])
            )
    expected = table.groupby(level=[0, 1, 2]).mean()
    pd.testing.assert_frame_equal(
        expected.sort_index(),
        means.sort_index(),
        check_dtype=False,
        atol=1e-10,
        rtol=1e-10,
    )
    changes = pd.read_csv(d / "changes.csv")
    assert len(changes) == 60
    for r in changes.itertuples():
        a = obj[f"{r.head}_{r.mode}_{r.arm}_s{r.seed}"].to_numpy()
        b = obj[f"{r.head}_{r.mode}_{r.ref}_s{r.seed}"].to_numpy()
        assert np.sum((a == y) & (b != y) & (y < 18)) == r.corrected
        assert np.sum((a != y) & (b == y) & (y < 18)) == r.damaged
        assert r.corrected - r.damaged == r.net
        assert np.sum((a != b) & (y < 18)) == r.changed
