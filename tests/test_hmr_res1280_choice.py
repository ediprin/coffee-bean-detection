"""Recount the two-label diagnostic without reusing its summary code."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hmr_res1280_choice import intervals, join_tables
from hmr_res1280_choice_verify import assign, select

ROOT = (
    Path(__file__).resolve().parents[1]
    / "docs/evidence/auliya-1280-2026-12-24/results/choice"
)


def test_assignment_first_preserves_cardinality_then_overlap():
    # Choosing the single largest IoU greedily would miss the second GT.
    box = np.array([[0.9, 0.6, 0.92], [0.8, 0.2, 0.93], [0.1, 0.4, 0.98]])
    take = assign(box, np.array([0.25, 0.9, 0.249]))
    np.testing.assert_array_equal(take, [1, 0, -1])
    np.testing.assert_array_equal(select(np.array([3, 4, 1]), take), [4, 3, 21])


def test_empty_proposal_set_keeps_misses():
    choice = assign(np.zeros((2, 0)), np.zeros(0))
    np.testing.assert_array_equal(select(np.zeros(0), choice), [21, 21])


@pytest.mark.parametrize("name", ["BC", "A"])
def test_recount_all_seed_gains_and_losses(name):
    tab = pd.read_csv(ROOT / "objects.csv")
    summary = pd.read_csv(ROOT / "summary.csv")
    part = tab[tab.split == name]
    assert not part.duplicated(["image", "gt_index"]).any()
    assert not part.duplicated(["image", "order640"]).any()
    a, b = part.YOLO640, part.YOLO1280
    y = part.class_id
    np.testing.assert_array_equal(part.either, (a == y) | (b == y))
    np.testing.assert_array_equal(part.both_found, (a < 21) & (b < 21))
    for row in summary[summary.split == name].itertuples():
        u = part if row.scope == "all" else part[part.both_found]
        assert row.n == len(u)
        best = u.either.to_numpy()
        assert row.either == sum(best)
        assert row.neither == sum(~best)
        assert row.both_correct + row.only640 + row.only1280 == row.either
        outcomes = np.column_stack(
            [u[f"{row.mode}_s{k}"] == u.class_id for k in range(3)]
        )
        assert row.mean_correct == pytest.approx(outcomes.sum() / 3)
        assert row.mean_added == pytest.approx(outcomes[~best].sum() / 3)
        assert row.mean_lost == pytest.approx((~outcomes[best]).sum() / 3)
        assert row.mean_correct - row.either == pytest.approx(row.mean_delta)
        assert row.mean_added - row.mean_lost == pytest.approx(row.mean_delta)
        assert row.added_all_seeds == outcomes[~best].all(1).sum()
        assert row.lost_all_seeds == (~outcomes[best]).all(1).sum()
        assert row.delta_pp == pytest.approx(100 * row.mean_delta / len(u))
        if row.mode.endswith("_FIX"):
            for k in range(3):
                np.testing.assert_array_equal(
                    u.YOLO640 == 21, u[f"{row.mode}_s{k}"] == 21
                )


def test_block_weights_include_absent_blocks_and_never_match_wrong_ids():
    df = pd.read_csv(ROOT / "objects.csv")
    t = df[df.split == "BC"].copy()
    blocks = t.block.unique()
    extra = np.append(blocks, blocks.max() + 1)
    res = intervals(t, len(extra), universe=extra)
    assert len(res) == 8
    assert all(-100 <= v["lo"] <= v["hi"] <= 100 for v in res.values())
    with pytest.raises(ValueError, match="Unknown"):
        intervals(t, len(blocks) - 1, universe=blocks[1:])


def test_matching_uses_photo_and_loader_index():
    low = pd.DataFrame({"image": ["a", "a"], "order640": [0, 1], "gt_index": [1, 0]})
    high = pd.DataFrame({"image": ["a", "a"], "order": [0, 2]})
    with pytest.raises(ValueError, match="Unmatched"):
        join_tables(low, high, "order")
