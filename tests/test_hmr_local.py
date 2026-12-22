"""Synthetic validation. No access to the pilot images is required."""

import numpy as np
import pandas as pd
from hmr_local_blocks import blocks
from hmr_local_control import weights
from hmr_local_features import features
from hmr_local_groups import components
from hmr_local_overlap import polygon_iou
from hmr_local_stats import cm_for, counts, image_features, reduce_metrics
from hmr_local_study import aligned_new, relabel
from hmr_local_trace import extract


def test_special_gate_before_ground_truth():
    base = np.array([0, 11, 7, 1, 11])
    p = np.array(
        [
            [0.1, 0.5, 0.4],
            [0.34, 0.36, 0.30],
            [0.7, 0.2, 0.1],
            [0.25, 0.1, 0.65],
            [0.9, 0.1, 0],
        ]
    )
    np.testing.assert_array_equal(relabel(base, p), [1, 11, 7, 11, 0])
    np.testing.assert_array_equal(base, [0, 11, 7, 1, 11])


def test_missed_is_not_last_candidate():
    np.testing.assert_array_equal(
        aligned_new(
            np.array([21, 1, 2, 21]), np.array([-1, 0, 1, -1]), np.array([3, 6])
        ),
        [21, 3, 6, 21],
    )


def test_full_confusion_penalizes_unmatched_and_off_class():
    y = np.r_[np.arange(18), 0, 1, 21, 18, 0]
    p = np.r_[np.arange(18), 1, 0, 0, 1, 21]
    val = counts(cm_for(y, p))
    assert (
        val["correct_holes"] == 2
        and val["wrong_subtype"] == 2
        and val["merged_tp"] == 4
    )
    assert val["pred_holes"] == 6 and val["holes_miss"] == 1 and val["n"] == 21
    assert val["merged_f1"] == 8 / 11
    z = image_features(np.arange(len(y)) % 3, y, p, 3)
    for k, x in reduce_metrics(z.sum(0)).items():
        np.testing.assert_allclose(val[k], x)


def test_contrasts_center_and_trace():
    im = np.full((224, 224, 3), 176, "uint8")
    grid = np.indices((224, 224))
    im[((grid - 112) ** 2).sum(0) < 64] = 18
    vals, top = features((im, np.zeros(4)))
    assert len(vals) == 89 and np.isfinite(list(vals.values())).all()
    assert np.linalg.norm(top[0, :2] - 112) <= 2 and top[0, 3] > 70
    centres, idx, radius, v = extract(im)
    np.testing.assert_allclose(centres, top)
    assert radius[idx[0]] == top[0, 2]
    np.testing.assert_allclose(v[idx[0]].mean(), top[0, 3], atol=1e-4)


def test_empty_padding():
    vals, top = features((np.full((224, 224, 3), 114, "uint8"), np.zeros(4)))
    assert np.isfinite(list(vals.values())).all()
    assert (top == 0).all()


def test_within_source_weights_ignore_cross_links():
    e = pd.DataFrame(
        {
            "i": [0, 1, 2, 3],
            "j": [1, 4, 4, 5],
            "texture_corr": [0.98] * 4,
            "mae": [5] * 4,
        }
    )
    w = weights(np.arange(4), [0, 0, 0, 1], e)
    np.testing.assert_allclose(w, [0.75, 0.75, 1.5, 1])


def test_similar_clusters_are_transitive_and_require_both_gates():
    e = pd.DataFrame(
        {
            "i": [0, 1, 2, 3],
            "j": [1, 2, 3, 4],
            "texture_corr": [0.95, 0.94, 0.92, 0.89],
            "mae": [1, 1, 11, 1],
        }
    )
    c = components(5, e, 0.9)
    assert c[0] == c[2] and len(set(c)) == 3


def test_photo_connected_blocks():
    t = pd.DataFrame(
        {
            "group": ["C"] * 5,
            "image": list("abbcd"),
            **{f"cluster{x}": [1, 1, 2, 2, 3] for x in [80, 90, 95]},
        }
    )
    q = blocks(t).set_index("image")
    assert q.loc["a", "block90"] == q.loc["c", "block90"] != q.loc["d", "block90"]


def test_polygon_iou():
    a = np.array([[1, 1], [9, 1], [9, 9], [1, 9]])
    assert polygon_iou(a, a) == 1
    assert polygon_iou(a, a + 14) == 0


def test_grouped_split_transitive_no_visually_linked_neighbor():
    from hmr_local_cv import shared_blocks, splits

    # Every block has every class in this small deterministic fixture.
    rows = []
    for j in range(9):
        for k in range(21):
            for g in ["B", "C"]:
                rows.append([g, f"{g}{j}", k, j * 21 + k])
    q = pd.DataFrame(rows, columns=["group", "image", "class_id", "cluster90"])
    q["block"] = shared_blocks(q)
    q["fold"] = splits(q, "block")
    assert q["block"].nunique() == 9 and q.fold.nunique() == 3
    assert q.groupby("cluster90").fold.nunique().max() == 1
    assert q.groupby("image").fold.nunique().max() == 1
    np.testing.assert_array_equal(q.fold, splits(q, "block"))
