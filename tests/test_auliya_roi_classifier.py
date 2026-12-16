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
    match_stage1_21_probs,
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

    for mode in ("fused21_poe_40", "fused21_poe_50", "fused21_lin_45", "lin_45", "poe_45", "logit_45", "gated_70_lin_50"):
        conf, cls = fuse_stage1_and_stage2_scores(s1, s2, mode)
        assert cls.tolist() == [15, 13]
        assert bool((conf > 0.25).all())


def test_match_stage1_21_probs_handles_direct_and_reordered_rows():
    s21_all = torch.full((10, 21), 0.001)
    s21_all[3, 15] = 0.90
    s21_all[7, 4] = 0.60
    s21_all[7, 3] = 0.40

    topk_idx = torch.tensor([[7], [3], [0], [1]])
    det_native = torch.tensor(
        [
            [10.0, 20.0, 30.0, 40.0, 0.60, 4.0],
            [50.0, 60.0, 70.0, 80.0, 0.90, 15.0],
            [1.0, 1.0, 2.0, 2.0, 0.0005, 0.0],
            [2.0, 2.0, 3.0, 3.0, 0.0002, 0.0],
        ]
    )

    # Direct matching (same order as det_native > 0.001)
    pred_direct = {
        "bboxes": det_native[:2, :4],
        "conf": det_native[:2, 4],
        "cls": det_native[:2, 5],
    }
    out_direct = match_stage1_21_probs(det_native, s21_all, pred_direct, conf_thres=0.001, max_det=10, topk_anchor_idx_i=topk_idx)
    assert torch.allclose(out_direct[0], s21_all[7])
    assert torch.allclose(out_direct[1], s21_all[3])

    # Reordered / NMS-filtered fallback (only row 1 kept first, or order swapped)
    pred_reordered = {
        "bboxes": det_native[[1, 0], :4],
        "conf": det_native[[1, 0], 4],
        "cls": det_native[[1, 0], 5],
    }
    out_reordered = match_stage1_21_probs(det_native, s21_all, pred_reordered, conf_thres=0.001, max_det=10, topk_anchor_idx_i=topk_idx)
    assert torch.allclose(out_reordered[0], s21_all[3])
    assert torch.allclose(out_reordered[1], s21_all[7])


def test_match_stage1_21_probs_handles_dense_non_end2end_tensor():
    from ultralytics.utils.ops import xywh2xyxy

    num_anchors = 12
    dense = torch.zeros((4 + 21 + 32, num_anchors))
    # Anchor 5: center (100, 120), w=40, h=60 -> xyxy (80, 90, 120, 150)
    dense[:4, 5] = torch.tensor([100.0, 120.0, 40.0, 60.0])
    dense[4 + 15, 5] = 0.88
    dense[4 + 8, 5] = 0.02

    # Anchor 9: center (200, 220), w=20, h=30 -> xyxy (190, 205, 210, 235)
    dense[:4, 9] = torch.tensor([200.0, 220.0, 20.0, 30.0])
    dense[4 + 1, 9] = 0.72

    s21_all = dense[4 : 4 + 21, :].transpose(0, 1)
    boxes_xyxy = xywh2xyxy(dense[:4, :].transpose(0, 1))
    pred = {
        "bboxes": boxes_xyxy[[9, 5]],
        "conf": torch.tensor([0.72, 0.88]),
        "cls": torch.tensor([1.0, 15.0]),
    }
    out = match_stage1_21_probs(dense, s21_all, pred, conf_thres=0.001, max_det=300)
    assert torch.allclose(out[0], s21_all[9])
    assert torch.allclose(out[1], s21_all[5])
