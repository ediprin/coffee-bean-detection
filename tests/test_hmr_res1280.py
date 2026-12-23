"""Verification of alignment, scale diagnostics, checkpoint integrity and paired counts."""

import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from hmr_replay import audit
from hmr_res1280_checkpoint import validate
from hmr_res1280_eval import diagnostics, metrics
from hmr_res1280_iso import cached_fields
from hmr_res1280_order import match_boxes, project
from hmr_res1280_scale import direction, family, typical


def test_order_handles_permuted_same_class_and_padding():
    b = np.array(
        [
            [100.0, 200.0, 200.0, 400.0],
            [800.0, 500.0, 850.0, 870.0],
            [501.0, 900.0, 532.0, 960.0],
        ]
    )
    shown = project(b, 3000, 4000, [1312, 992], 1280)
    np.testing.assert_allclose(shown[0], [48, 80, 80, 144])
    y = np.array([1, 1, 0])
    p = [2, 1, 0]
    idx, gap = match_boxes(shown, y, shown[p], y[p])
    np.testing.assert_array_equal(idx, p)
    assert not gap.any()


def test_order_rejects_ambiguous_wrong_class_and_bad_boxes():
    u = np.ones((2, 4))
    gt = np.array([0, 0])
    for c, v in [(gt, u), (np.array([0, 1]), u), (gt, u + 1)]:
        with pytest.raises(ValueError):
            match_boxes(u, gt, v, c)


def test_geometry_grid_and_sizes_do_not_change_assignment_threshold():
    r = {
        "box": np.array([[0.60, 0], [0, 0.97]]),
        "conf": np.array([0.25, 0.05]),
        "gt": np.array([0, 1]),
    }
    a = diagnostics([r])
    np.testing.assert_allclose(a[:, 2], [1, 1])
    assert a[0, 0] == 0.25 and np.isnan(a[1, 0])


def test_class_aware_and_agnostic_ap_and_lost_objects():
    rows = []
    for i in range(21):
        rows.append(
            {
                "gt": np.array([i]),
                "conf": np.array([0.9 if i != 4 else 0.08]),
                "cls": np.array([1 if i == 0 else i]),
                "box": np.array([[0.96]]),
                "mask": np.array([[0.96]]),
            }
        )
    m, cm, _, df = metrics(rows)
    assert m["correct"] == 16 and m["wrong"] == 1 and m["missed"] == 1
    assert (
        m["agn_mask"] > m["mask18"]
        and m["single_to_multi"] == 0
        and m["multi_to_single"] == 1
    )
    assert cm[0, 1] == cm[4, 21] == df.iloc[1].fp == 1


def test_size_reference_rejects_validation_or_repeated_targets():
    t = pd.DataFrame(
        {
            "fold_a_role": ["train"] * 3,
            "group": ["B", "C", "B"],
            "image": ["b", "c", "b"],
            "gt": [0, 1, 2],
            "class_id": [1, 2, 1],
            "long_640": [20.0, 44.0, 40.0],
        }
    )
    assert typical(t).loc[1, "median"] == 30
    with pytest.raises(ValueError):
        typical(t.assign(fold_a_role="val"))
    with pytest.raises(ValueError):
        typical(pd.concat([t, t]))


def test_scale_change_does_not_rank_indices_or_misses():
    a = np.array([0, 1, 2, 3])
    b = np.array([1, 0, 3, 2])
    np.testing.assert_array_equal(
        direction(a, b, np.array([50, 25, 35, 35])), [-1, 1, 0, 0]
    )
    with pytest.raises(ValueError):
        direction(a, np.array([21, 0, 2, 3]), np.arange(21))


def test_husk_exits_are_separate():
    t = pd.DataFrame(
        {"YOLO640": [13, 12, 13, 17, 14], "YOLO1280": [12, 14, 15, 12, 14]}
    )
    x = family(t, [13, 14, 12])
    assert x["total"] == 5 and x["both_in_family"] == 3
    assert (
        x["higher"]
        == x["lower"]
        == x["same"]
        == x["left_family"]
        == x["entered_family"]
        == 1
    )


def test_checkpoint_rejects_unknown_content_and_changed_labels():
    buf = io.BytesIO()
    d = {
        "key": "a",
        "gt": [0],
        "gt_boxes": [[0, 0, 1, 1]],
        "boxes": [[0, 0, 1, 1]],
        "input_hw": [1312, 992],
        "box": [[0.9]],
        "mask": [[0.91]],
        "cls": [0],
        "conf": [0.9],
    }
    np.savez(buf, **d)
    validate(buf.getvalue(), ("a", [0]))
    with pytest.raises(ValueError):
        validate(buf.getvalue(), ("a", [1]))
    with pytest.raises(ValueError):
        validate(buf.getvalue(), ("b", [0]))
    new = io.BytesIO()
    np.savez(new, **d, orig=[1])
    with pytest.raises(ValueError):
        validate(new.getvalue(), ("a", [0]))


def test_cached_iso_matches_original_across_shapes_and_images():
    pipe, _ = audit.load_pipeline()
    f = pipe.raw_field
    gen = torch.Generator().manual_seed(18)
    inputs = [
        torch.rand((3, h, w), generator=gen) for h, w in [(40, 32), (32, 40), (40, 32)]
    ]
    expected = [pipe.transform(x, "ISO") for x in inputs]
    with cached_fields(pipe):
        for x, z in zip(inputs, expected, strict=True):
            assert torch.equal(pipe.transform(x, "ISO"), z)
    assert pipe.raw_field is f


def test_cache_is_reset_when_values_disagree():
    pipeline = SimpleNamespace(raw_field=lambda *_: torch.zeros(4))
    original = pipeline.raw_field
    f = torch.ones((6, 6), dtype=torch.complex64)
    g = torch.ones((6, 6))
    idx = torch.arange(6)
    with pytest.raises(ValueError), cached_fields(pipeline):
        pipeline.raw_field((f, g, g, idx, idx, 1, 4, 4), 0.12, 0.0)
    assert pipeline.raw_field is original
