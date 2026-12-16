from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from coffee_detector.auliya_roi_classifier import (
    ROIFineGrainedClassifier,
    compute_geom_features,
    crop_roi_rgb,
    extract_gt_boxes_from_label,
    fuse_stage1_and_stage2_scores,
    normalize_roi_batch,
)


def test_extract_gt_boxes_supports_polygon_and_bbox(tmp_path):
    lbl = tmp_path / "sample.txt"
    lbl.write_text(
        "5 0.1 0.2 0.3 0.2 0.3 0.4 0.1 0.4\n"
        "12 0.5 0.5 0.2 0.4\n",
        encoding="utf-8",
    )
    boxes = extract_gt_boxes_from_label(lbl, img_w=1000, img_h=500)
    assert len(boxes) == 2
    assert boxes[0][0] == 5 and np.allclose(boxes[0][1], (100.0, 100.0, 300.0, 200.0))
    assert boxes[1][0] == 12 and np.allclose(boxes[1][1], (400.0, 150.0, 600.0, 350.0))


def test_compute_geom_features_is_rotation_invariant_and_orders_size():
    g_landscape = compute_geom_features((100, 100, 300, 200), img_w=4000, img_h=3000)
    g_portrait = compute_geom_features((100, 100, 200, 300), img_w=3000, img_h=4000)
    assert np.allclose(g_landscape, g_portrait)

    g_small = compute_geom_features((0, 0, 150, 150), img_w=4000, img_h=3000)
    g_large = compute_geom_features((0, 0, 300, 300), img_w=4000, img_h=3000)
    assert g_large[0] > g_small[0]


def test_crop_roi_rgb_and_classifier_forward_backward():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    img[50:150, 80:220, 0] = 200
    crop1 = crop_roi_rgb(img, (80.0, 50.0, 220.0, 150.0))
    crop_edge = crop_roi_rgb(img, (0.0, 0.0, 40.0, 30.0))
    assert crop1.shape == (224, 224, 3) and crop1.dtype == np.uint8
    assert crop_edge.shape == (224, 224, 3)

    batch_img = normalize_roi_batch(np.stack([crop1, crop_edge], axis=0), "cpu")
    geom = torch.from_numpy(
        np.stack(
            [
                compute_geom_features((80.0, 50.0, 220.0, 150.0), 400, 300),
                compute_geom_features((0.0, 0.0, 40.0, 30.0), 400, 300),
            ],
            axis=0,
        )
    )
    model = ROIFineGrainedClassifier(num_classes=21, pretrained=False)
    logits = model(batch_img, geom)
    assert logits.shape == (2, 21)
    loss = logits.sum()
    loss.backward()
    assert torch.isfinite(loss)
    assert model.head[-1].weight.grad is not None and torch.count_nonzero(model.head[-1].weight.grad) > 0


def test_fuse_stage1_and_stage2_scores_vetoes_spurious_override_and_resolves_ties():
    # Row 0: Stage-1 confident on class 15 (0.94), near-zero on class 8 (0.002).
    # Stage-2 confuses class 15 -> class 8 (0.91 vs 0.08).
    # Row 1: Stage-1 unsure between class 13 (0.42) and 14 (0.45).
    # Stage-2 confident on class 13 (0.92 vs 0.05).
    s1 = torch.full((2, 21), 0.001)
    s1[0, 15], s1[0, 8] = 0.94, 0.002
    s1[1, 13], s1[1, 14] = 0.42, 0.45

    s2 = torch.full((2, 21), 0.001)
    s2[0, 8], s2[0, 15] = 0.91, 0.08
    s2[1, 13], s2[1, 14] = 0.92, 0.05
    s2 = s2 / s2.sum(dim=1, keepdim=True)

    for mode in ("fused21_poe_40", "fused21_poe_50", "fused21_lin_45"):
        conf, cls = fuse_stage1_and_stage2_scores(s1, s2, mode)
        assert cls.tolist() == [15, 13]
        assert bool((conf > 0.25).all())
