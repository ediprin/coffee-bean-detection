"""Regression tests for the shared v2/v3 Stage-2 input path, no dataset or weights."""
import numpy as np
import pytest
import torch
from ultralytics.utils.ops import process_mask

from coffee_detector.auliya_roi_classifier import (
    compute_geom_features,
    crop_mask_guided_roi_rgb,
    crop_roi_rgb,
    match_stage1_21_probs,
    predicted_roi_batch,
)


@pytest.mark.parametrize("stride", [1, 2, 4])
@pytest.mark.parametrize("intrinsic", [False, True])
def test_network_box_and_native_prototype_raster(stride, intrinsic):
    rgb = np.full((640, 640, 3), 240, dtype=np.uint8)
    boxes = torch.tensor([[240., 240., 400., 400.]])
    initial = boxes.clone()
    mask = process_mask(torch.ones(1, 640 // stride, 640 // stride), torch.ones(1, 1), boxes, (640, 640))
    before = mask.clone()
    crops, geom = predicted_roi_batch(
        rgb, boxes, mask, input_hw=(640, 640), ratio_pad=((1., 1.), (0, 0)), bg_alpha=0.35, intrinsic=intrinsic,
    )
    assert torch.equal(boxes, initial) and torch.equal(mask, before)
    assert int(mask.sum()) == (160 // stride) ** 2
    assert crops.shape == (1, 224, 224, 3)
    assert crops[0, 112, 112, 0] == 240
    assert crops[0, 8, 8, 0] == int(240 * 0.35 + 114 * 0.65)
    if intrinsic:
        # cv2.contourArea measures the distance between outer pixel centers.
        side = 160 // stride
        assert np.exp(geom[0, 1]) - 1e-4 == pytest.approx((side - 1) ** 2 / side**2, abs=1e-6)
    else:
        np.testing.assert_allclose(geom[0], compute_geom_features(initial[0].tolist(), 640, 640))


@pytest.mark.parametrize("stride", [2, 4])
def test_padded_rectangular_input_clipped_context_and_nonuniform_gain(stride):
    rgb = np.full((160, 256, 3), 240, dtype=np.uint8)
    # Content is 128 x 192 in a 160 x 256 network input with left/top padding (32,16).
    # Both crops cross a source-image boundary. The second is at the bottom right.
    boxes = torch.tensor([[32., 16., 104., 80.], [152., 80., 224., 144.]])
    masks = torch.zeros(2, 160 // stride, 256 // stride)
    masks[0, 16 // stride:80 // stride, 32 // stride:80 // stride] = 1
    masks[1, 80 // stride:144 // stride, 176 // stride:224 // stride] = 1
    crops, _ = predicted_roi_batch(
        rgb, boxes, masks, input_hw=(160, 256), ratio_pad=((0.8, 0.75), (32, 16)),
        bg_alpha=0.35, intrinsic=True,
    )
    # Independent source-resolution polygon reference, including asymmetric masks.
    for i, (box, x, y) in enumerate([((0, 0, 96, 80), 0, 0), ((160, 80, 256, 160), 192, 80)]):
        poly = np.array([[x, y], [x+63, y], [x+63, y+79], [x, y+79]], dtype=np.float32)
        np.testing.assert_array_equal(crops[i], crop_mask_guided_roi_rgb(rgb, box, polygon_xy=poly))


def test_empty_masks_and_invalid_grids():
    rgb = np.full((96, 128, 3), 235, dtype=np.uint8)
    boxes = torch.tensor([[32., 24., 92., 74.]])
    masks = torch.zeros(1, 48, 64)
    config = dict(input_hw=(96, 128), ratio_pad=((1., 1.), (0, 0)), bg_alpha=0.35, intrinsic=True)
    crops, geom = predicted_roi_batch(rgb, boxes, masks, **config)
    np.testing.assert_array_equal(crops[0], crop_roi_rgb(rgb, boxes[0].tolist()))
    assert np.isfinite(geom).all()
    crops, geom = predicted_roi_batch(rgb, boxes[:0], masks[:0], **config)
    assert crops.shape == (0, 224, 224, 3) and geom.shape == (0, 4)
    with pytest.raises(ValueError, match="matching"):
        predicted_roi_batch(rgb, boxes, masks[:0], **config)
    with pytest.raises(ValueError, match="grid"):
        predicted_roi_batch(rgb, boxes, masks[:, :0], **config)
    with pytest.raises(ValueError, match="ratio_pad"):
        predicted_roi_batch(rgb, boxes, masks, **dict(config, ratio_pad=((1., 1.), (32, 0))))


@pytest.mark.parametrize("column", [True, False])
def test_topk_equal_confidence_reordering_and_strides(column):
    scores = torch.full((5, 21), 0.01)
    scores[2, 1] = scores[4, 1] = 0.8
    scores[2, 3] = 0.5
    indices = torch.tensor([2, 4])
    if column:
        indices = indices[:, None]
    native = torch.tensor([[20., 20., 40., 40., 0.8, 1.], [50., 50., 70., 70., 0.8, 1.]])
    for order in ([1, 0], [0, 1], [1]):
        pred = dict(bboxes=native[order, :4], conf=native[order, 4], cls=native[order, 5])
        out = match_stage1_21_probs(native, scores, pred, 0.001, 300, indices)
        torch.testing.assert_close(out, scores[[2, 4]][order])
