"""Guard the ABC test boundaries, object order and paired intervention schedule."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hmr_abc_audit import SHAPES, check_roles, paths
from hmr_abc_features import VIEWS, digest, inventory, three_views
from hmr_abc_fit import dataset, fit, partition, plan
from hmr_abc_prepare import spec

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence/auliya-abc-2026-12-24"


def test_abc_inventory_and_rotation():
    images, t = inventory(ROOT / "audit")
    assert len(images) == images.digest.nunique() == 2146
    assert (len(t), (t.class_id < 18).sum()) == (3858, 3306)
    assert t[["fold_A", "fold_B", "fold_C"]].eq("test").sum(1).eq(1).all()
    assert not t.duplicated(["image", "gt_index"]).any()
    counts = pd.read_csv(ROOT / "audit" / "support.csv")
    for k in SHAPES:
        for role in ("train", "val", "test"):
            group = counts[(counts.fold == k) & (counts.role == role)]
            real = t[t["fold_" + k] == role]
            np.testing.assert_array_equal(
                group.n, np.bincount(real.class_id, minlength=21)
            )


@pytest.mark.parametrize("fold", list(SHAPES))
def test_only_development_can_fit(fold):
    t = dataset(ROOT / "audit")
    dev, config = spec(ROOT / "audit", fold, "development")
    holdout, _ = spec(ROOT / "audit", fold, "holdout")
    assert "test" not in config
    assert len(dev["train"]) == SHAPES[fold][0] and len(dev["val"]) == SHAPES[fold][1]
    assert set(holdout) == {"test"} and len(holdout["test"]) == SHAPES[fold][2]
    for category in ["official", "purged"]:
        roles = [
            t.iloc[partition(t, fold, category, r)] for r in ["train", "val", "test"]
        ]
        a, b, c = (set(s.image) for s in roles)
        assert a.isdisjoint(b | c) and b.isdisjoint(c)
        assert sum(map(len, roles)) == (3858 if category == "official" else 3840)
        assert not ((roles[0].group == fold).any() or (roles[1].group == fold).any())
        assert roles[2].group.eq(fold).all()


def test_detected_file_or_role_overlap_raises():
    img, _ = inventory(ROOT / "audit")
    t = img.reset_index()
    a = t.index[t.fold_A == "train"][0]
    b = t.index[t.fold_A == "test"][0]
    ta = t.copy()
    ta.loc[a, "digest"] = ta.loc[b, "digest"]
    with pytest.raises(ValueError, match="Identical"):
        check_roles(ta)
    t.loc[a, "fold_A"] = "test"
    with pytest.raises(ValueError, match="unique"):
        check_roles(t)


def test_source_paths_cannot_escape():
    with pytest.raises(ValueError):
        paths(Path("."), "source/../images/x.jpg")


def test_paired_interventions():
    patch = np.full((224, 224, 3), 25, dtype=np.uint8)
    before = digest(patch)
    native, scale, low = three_views(patch)
    np.testing.assert_array_equal(native, patch)
    assert digest(patch) == before
    assert (scale[:32] == 114).all() and (scale[192:] == 114).all()
    assert (scale[32:192, 32:192] == 25).all()
    assert (low == 25).all()
    with pytest.raises(ValueError):
        three_views(patch[1:])


def test_exposures_and_seeds():
    a = list(plan(77, 0))
    b = list(plan(77, 1))
    assert not torch.equal(a[0][0], b[0][0])
    assert len(a) == 24 and torch.stack([q for _, q in a]).sum(0).eq(12).all()
    for i, (p, m) in enumerate(a):
        assert torch.equal(p.sort().values, torch.arange(77))
        if i % 2:
            assert torch.equal(m, ~a[i - 1][1])


def test_same_pixels_give_same_head_across_treatments():
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        x = np.random.default_rng(887).normal(size=(42, 1, 768)).astype("float32")
        y = np.arange(42) % 21
        outputs = [fit(x.repeat(3, axis=1), y, 0, mode) for mode in VIEWS]
        for w, b, log in outputs[1:]:
            np.testing.assert_array_equal(w, outputs[0][0])
            np.testing.assert_array_equal(b, outputs[0][1])
            assert [e["order_mask"] for e in log] == [
                e["order_mask"] for e in outputs[0][2]
            ]
        with pytest.raises(ValueError, match="Invalid training features"):
            fit(np.full((42, 3, 768), np.nan), y, 0, "NATIVE")
    finally:
        torch.set_num_threads(old)
