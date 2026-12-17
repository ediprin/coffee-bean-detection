"""Stage-2 high-resolution RGB + geometric ROI fine-grained classifier for 21 SNI classes."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

ROI_ARM = "TWO_STAGE_ROI_CONVNEXT_TINY"
ROI_PROTOCOL = "auliya-official-fold-a-two-stage-roi-v1"
ROI_MASK_MAPPING = "letterbox-grid-v1"
ROI_EVAL_DIR = "evaluation_grid2_aligned_v1"
ROI_SIZE = 224
CONTEXT_PAD = 0.14
GEOM_DIM = 4
INTRINSIC_GEOM_DIM = 4
NUM_CLASSES = 21

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def extract_gt_boxes_from_label(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Parse YOLO polygon or box label lines into (class_id, (x1, y1, x2, y2)) pixels."""
    return [(cls_id, box) for cls_id, box, _ in extract_gt_instances_from_label(label_path, img_w, img_h)]


def extract_gt_instances_from_label(
    label_path: Path,
    img_w: int,
    img_h: int,
) -> list[tuple[int, tuple[float, float, float, float], np.ndarray | None]]:
    """Parse YOLO polygon or box label lines into (class_id, xyxy_box, polygon_xy_or_None)."""
    if not label_path.is_file():
        return []
    instances: list[tuple[int, tuple[float, float, float, float], np.ndarray | None]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        poly: np.ndarray | None = None
        if len(coords) == 4:
            xc, yc, bw, bh = coords
            x1 = max(0.0, (xc - 0.5 * bw) * img_w)
            y1 = max(0.0, (yc - 0.5 * bh) * img_h)
            x2 = min(float(img_w), (xc + 0.5 * bw) * img_w)
            y2 = min(float(img_h), (yc + 0.5 * bh) * img_h)
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            pts = np.column_stack(
                (
                    np.array([coords[i] * img_w for i in range(0, len(coords), 2)], dtype=np.float32),
                    np.array([coords[i + 1] * img_h for i in range(0, len(coords), 2)], dtype=np.float32),
                )
            )
            x1 = max(0.0, float(pts[:, 0].min()))
            y1 = max(0.0, float(pts[:, 1].min()))
            x2 = min(float(img_w), float(pts[:, 0].max()))
            y2 = min(float(img_h), float(pts[:, 1].max()))
            poly = pts
        else:
            continue
        if x2 > x1 + 1.0 and y2 > y1 + 1.0:
            instances.append((cls_id, (x1, y1, x2, y2), poly))
    return instances


def compute_geom_features(box_xyxy: tuple[float, float, float, float], img_w: int, img_h: int) -> np.ndarray:
    """Rotation-invariant normalized size & aspect descriptor for an object box."""
    x1, y1, x2, y2 = box_xyxy
    w = max(1.0, float(x2) - float(x1))
    h = max(1.0, float(y2) - float(y1))
    img_area = max(1.0, float(img_w) * float(img_h))
    major = max(w, h)
    minor = min(w, h)
    major_frac = major / max(1.0, float(max(img_w, img_h)))
    minor_frac = minor / max(1.0, float(max(img_w, img_h)))
    area_frac = (w * h) / img_area
    return np.array(
        [
            math.log(area_frac + 1e-6),
            math.log(major_frac + 1e-4),
            math.log(minor_frac + 1e-4),
            math.log(major / minor),
        ],
        dtype=np.float32,
    )


def compute_intrinsic_mask_geom_features(
    box_xyxy: tuple[float, float, float, float],
    *,
    polygon_xy: np.ndarray | None = None,
    letterbox_mask: np.ndarray | None = None,
    letterbox_box_xyxy: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Compute shape features. A raster mask and its reference box must use the same pixel grid."""
    x1, y1, x2, y2 = box_xyxy
    w = max(1.0, float(x2) - float(x1))
    h = max(1.0, float(y2) - float(y1))
    major = max(w, h)
    minor = min(w, h)
    aspect_log = math.log(major / minor)

    box_area = w * h
    fill_ratio = 1.0
    circularity = (4.0 * math.pi * box_area) / max(1.0, (2.0 * (w + h)) ** 2)
    solidity = 1.0

    cnt: np.ndarray | None = None
    ref_area = box_area
    if polygon_xy is not None and len(polygon_xy) >= 3:
        cnt = polygon_xy.astype(np.float32).reshape(-1, 1, 2)
    elif letterbox_mask is not None and letterbox_box_xyxy is not None:
        lx1, ly1, lx2, ly2 = letterbox_box_xyxy
        lw = max(1.0, float(lx2) - float(lx1))
        lh = max(1.0, float(ly2) - float(ly1))
        ref_area = lw * lh
        binary = (letterbox_mask > 0.5).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)

    if cnt is not None and len(cnt) >= 3:
        area = float(cv2.contourArea(cnt))
        perim = float(cv2.arcLength(cnt, True))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if area > 0.0 and perim > 0.0 and hull_area > 0.0:
            fill_ratio = min(max(area / max(1e-3, ref_area), 1e-4), 1.5)
            circularity = min(max((4.0 * math.pi * area) / max(1e-3, perim * perim), 1e-4), 1.5)
            solidity = min(max(area / max(1e-3, hull_area), 1e-4), 1.5)

    return np.array(
        [
            aspect_log,
            math.log(fill_ratio + 1e-4),
            math.log(circularity + 1e-4),
            math.log(solidity + 1e-4),
        ],
        dtype=np.float32,
    )


def crop_roi_rgb(
    image_rgb: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    *,
    context_pad: float = CONTEXT_PAD,
    out_size: int = ROI_SIZE,
) -> np.ndarray:
    """Crop full-resolution RGB ROI with aspect-preserving square letterbox padding."""
    img_h, img_w = image_rgb.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = 0.5 * bw * (1.0 + 2.0 * context_pad)
    half_h = 0.5 * bh * (1.0 + 2.0 * context_pad)

    cx1 = max(0, int(math.floor(cx - half_w)))
    cy1 = max(0, int(math.floor(cy - half_h)))
    cx2 = min(img_w, int(math.ceil(cx + half_w)))
    cy2 = min(img_h, int(math.ceil(cy + half_h)))
    crop = image_rgb[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.full((out_size, out_size, 3), 114, dtype=np.uint8)

    ch, cw = crop.shape[:2]
    scale = out_size / max(ch, cw)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    canvas = np.full((out_size, out_size, 3), 114, dtype=np.uint8)
    top = (out_size - new_h) // 2
    left = (out_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def _padded_crop_rect(
    box_xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    context_pad: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box_xyxy
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = 0.5 * bw * (1.0 + 2.0 * context_pad)
    half_h = 0.5 * bh * (1.0 + 2.0 * context_pad)
    return (
        max(0, int(math.floor(cx - half_w))),
        max(0, int(math.floor(cy - half_h))),
        min(img_w, int(math.ceil(cx + half_w))),
        min(img_h, int(math.ceil(cy + half_h))),
    )


def crop_mask_guided_roi_rgb(
    image_rgb: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    *,
    polygon_xy: np.ndarray | None = None,
    letterbox_mask: np.ndarray | None = None,
    letterbox_box_xyxy: tuple[float, float, float, float] | None = None,
    mask_indices: tuple[np.ndarray, np.ndarray] | None = None,
    context_pad: float = CONTEXT_PAD,
    out_size: int = ROI_SIZE,
    bg_alpha: float = 0.35,
    dilate_frac: float = 0.05,
) -> np.ndarray:
    """Attenuate background using a polygon or an aligned predicted mask.

    mask_indices maps RGB pixel centers to mask rows and columns. A directly
    supplied letterbox_box_xyxy must already be in mask pixels (legacy callers).
    """
    img_h, img_w = image_rgb.shape[:2]
    cx1, cy1, cx2, cy2 = _padded_crop_rect(box_xyxy, img_w, img_h, context_pad)
    crop = image_rgb[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.full((out_size, out_size, 3), 114, dtype=np.uint8)

    ch, cw = crop.shape[:2]
    fg_mask: np.ndarray | None = None
    if polygon_xy is not None and len(polygon_xy) >= 3:
        local_poly = np.round(polygon_xy - np.array([[cx1, cy1]], dtype=np.float32)).astype(np.int32)
        fg_mask = np.zeros((ch, cw), dtype=np.uint8)
        cv2.fillPoly(fg_mask, [local_poly], 1)
    elif letterbox_mask is not None and mask_indices is not None:
        rows, cols = mask_indices
        fg_mask = (letterbox_mask[np.ix_(rows[cy1:cy2], cols[cx1:cx2])] > 0.5).astype(np.uint8)
    elif letterbox_mask is not None and letterbox_box_xyxy is not None:
        mh, mw = letterbox_mask.shape[:2]
        mx1, my1, mx2, my2 = _padded_crop_rect(letterbox_box_xyxy, mw, mh, context_pad)
        m_crop = letterbox_mask[my1:my2, mx1:mx2]
        if m_crop.size > 0:
            fg_mask = cv2.resize((m_crop > 0.5).astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST)

    if fg_mask is not None and np.any(fg_mask):
        k = max(3, int(round(max(ch, cw) * dilate_frac)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated = cv2.dilate(fg_mask, kernel)
        weight = np.where(dilated > 0, 1.0, float(bg_alpha)).astype(np.float32)[..., None]
        neutral = 114.0
        crop = np.clip(crop.astype(np.float32) * weight + neutral * (1.0 - weight), 0.0, 255.0).astype(np.uint8)

    scale = out_size / max(ch, cw)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    canvas = np.full((out_size, out_size, 3), 114, dtype=np.uint8)
    top = (out_size - new_h) // 2
    left = (out_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def predicted_roi_batch(
    image_rgb: np.ndarray,
    boxes: torch.Tensor,
    masks: torch.Tensor,
    *,
    input_hw: tuple[int, int],
    ratio_pad: tuple[tuple[float, float], tuple[float, float]],
    bg_alpha: float,
    intrinsic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build v2/v3 ROIs in detection order without changing the detector's boxes or masks."""
    if boxes.ndim != 2 or boxes.shape[1] != 4 or masks.ndim != 3 or len(masks) != len(boxes):
        raise ValueError("Expected matching N x 4 boxes and N x H x W masks")
    ih, iw = input_hw
    mh, mw = masks.shape[-2:]
    h, w = image_rgb.shape[:2]
    (gy, gx), (px, py) = ratio_pad
    if min(ih, iw, mh, mw, h, w, gy, gx) <= 0 or not np.isfinite([gy, gx, py, px]).all():
        raise ValueError("Invalid ROI image, grid or gains")
    if not len(boxes):
        dim = INTRINSIC_GEOM_DIM if intrinsic else GEOM_DIM
        return np.empty((0, ROI_SIZE, ROI_SIZE, 3), np.uint8), np.empty((0, dim), np.float32)

    # The padded network input and the prototype raster span the same field of view.
    # Map RGB centers directly, so clipping a context crop at an image edge never
    # stretches letterbox padding into that crop. No full-resolution masks needed.
    sy, sx = mh / ih, mw / iw
    rows = np.floor(((np.arange(h) + 0.5) * gy + py) * sy).astype(np.intp)
    cols = np.floor(((np.arange(w) + 0.5) * gx + px) * sx).astype(np.intp)
    if rows[0] < 0 or cols[0] < 0 or rows[-1] >= mh or cols[-1] >= mw:
        raise ValueError("RGB image and ratio_pad do not fit the network input")
    # Use both gains (resize rounding can make them slightly different).
    lb_boxes = boxes.detach().float().cpu().numpy()
    orig_boxes = lb_boxes.copy()
    orig_boxes[:, 0::2] = ((lb_boxes[:, 0::2] - px) / gx).clip(0, w)
    orig_boxes[:, 1::2] = ((lb_boxes[:, 1::2] - py) / gy).clip(0, h)
    crops, geoms = [], []
    for orig, lb, mask in zip(orig_boxes.tolist(), lb_boxes.tolist(), masks.detach().cpu().numpy(), strict=True):
        box = tuple(orig)
        crops.append(crop_mask_guided_roi_rgb(
            image_rgb, box, letterbox_mask=mask, mask_indices=(rows, cols), bg_alpha=bg_alpha,
        ))
        if intrinsic:
            # Contour area is measured in mask pixels, not in 640-input pixels.
            mask_box = (lb[0] * sx, lb[1] * sy, lb[2] * sx, lb[3] * sy)
            geoms.append(compute_intrinsic_mask_geom_features(
                box, letterbox_mask=mask, letterbox_box_xyxy=mask_box,
            ))
        else:
            geoms.append(compute_geom_features(box, w, h))
    return np.stack(crops), np.stack(geoms)


class ClassBalancedFocalLoss(nn.Module):
    """Multi-class Focal Cross-Entropy with optional per-class weighting and label smoothing."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.03,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight.clone().float() if weight is not None else None)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        ce = F.cross_entropy(
            logits,
            target,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        probs = F.softmax(logits.detach(), dim=1)
        pt = probs.gather(1, target[:, None]).squeeze(1).clamp(1e-6, 1.0)
        focal = (1.0 - pt).pow(self.gamma)
        return (focal * ce).mean()


def normalize_roi_batch(crops_uint8: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 RGB batch into ImageNet-normalized (N, 3, H, W) float32."""
    tensor = torch.from_numpy(crops_uint8).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (tensor - mean) / std


class ROIFineGrainedClassifier(nn.Module):
    """ConvNeXt-Tiny visual encoder fused with explicit normalized object-size MLP."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.25,
        geom_dim: int = GEOM_DIM,
    ) -> None:
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        feat_dim = backbone.classifier[2].in_features
        backbone.classifier = nn.Sequential(backbone.classifier[0], backbone.classifier[1])
        self.backbone = backbone
        self.geom_mlp = nn.Sequential(
            nn.LayerNorm(geom_dim),
            nn.Linear(geom_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim + 64),
            nn.Dropout(dropout),
            nn.Linear(feat_dim + 64, num_classes),
        )

    def forward(self, images: torch.Tensor, geom: torch.Tensor) -> torch.Tensor:
        vis = self.backbone(images)
        geo = self.geom_mlp(geom)
        return self.head(torch.cat((vis, geo), dim=1))


def fuse_stage1_and_stage2_scores(
    s1_probs: torch.Tensor,
    s2_probs: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine Stage-1 21-class sigmoid probabilities with Stage-2 21-class softmax probabilities."""
    if s1_probs.shape != s2_probs.shape:
        raise ValueError(f"Shape mismatch between Stage-1 {s1_probs.shape} and Stage-2 {s2_probs.shape}")
    s1_top_conf, s1_cls = s1_probs.max(dim=1)
    s2_top_conf, s2_cls = s2_probs.max(dim=1)
    if mode == "label_only":
        return s1_top_conf, s2_cls
    if mode == "geomean":
        return s1_top_conf.clamp_min(1e-6).pow(0.3) * s2_top_conf.clamp_min(1e-6).pow(0.7), s2_cls
    if mode == "blend":
        return 0.5 * s1_top_conf + 0.5 * s2_top_conf, s2_cls
    if mode == "fused21_poe_40":
        fused = s1_probs.clamp_min(1e-6).pow(0.60) * s2_probs.clamp_min(1e-6).pow(0.40)
        return fused.max(dim=1)
    if mode == "fused21_poe_50":
        fused = s1_probs.clamp_min(1e-6).pow(0.50) * s2_probs.clamp_min(1e-6).pow(0.50)
        return fused.max(dim=1)
    if mode == "fused21_lin_45":
        fused = 0.55 * s1_probs + 0.45 * s2_probs
        return fused.max(dim=1)
    if mode.startswith("lin_"):
        w2 = float(int(mode.split("_")[1])) / 100.0
        fused = (1.0 - w2) * s1_probs + w2 * s2_probs
        return fused.max(dim=1)
    if mode.startswith("poe_"):
        w2 = float(int(mode.split("_")[1])) / 100.0
        fused = s1_probs.clamp_min(1e-6).pow(1.0 - w2) * s2_probs.clamp_min(1e-6).pow(w2)
        return fused.max(dim=1)
    if mode.startswith("logit_"):
        w2 = float(int(mode.split("_")[1])) / 100.0
        l1 = torch.logit(s1_probs.clamp(1e-5, 1.0 - 1e-5))
        l2 = torch.log(s2_probs.clamp_min(1e-6))
        fused = torch.sigmoid((1.0 - w2) * l1 + w2 * l2)
        return fused.max(dim=1)
    if mode.startswith("gated_"):
        # Format: gated_<s1_thresh_pct>_lin_<w2_pct>
        parts = mode.split("_")
        thresh = float(int(parts[1])) / 100.0
        w2 = float(int(parts[3])) / 100.0
        fused_conf, fused_cls = (((1.0 - w2) * s1_probs) + (w2 * s2_probs)).max(dim=1)
        keep_s1 = s1_top_conf >= thresh
        out_conf = torch.where(keep_s1, s1_top_conf, fused_conf)
        out_cls = torch.where(keep_s1, s1_cls, fused_cls)
        return out_conf, out_cls
    raise ValueError(f"Unknown Stage-1/Stage-2 fusion mode: {mode}")


def match_stage1_21_probs(
    det_native_i: torch.Tensor,
    s21_all_i: torch.Tensor,
    pred: dict[str, torch.Tensor],
    conf_thres: float,
    max_det: int,
    topk_anchor_idx_i: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recover per-row 21-class Stage-1 probabilities for both end2end and dense YOLO outputs."""
    from ultralytics.utils.ops import xywh2xyxy

    num_classes = int(s21_all_i.shape[-1])
    n_pred = int(pred["cls"].shape[0])
    if n_pred == 0:
        return s21_all_i.new_zeros((0, num_classes))

    # Dense format: (4 + nc + nm, num_anchors) from non-end2end / fused head.
    # Note: Ultralytics non_max_suppression converts det_native[:, :4] from xywh to xyxy
    # in-place on a transposed view; accept both already-xyxy and raw xywh tensors.
    if det_native_i.ndim == 2 and det_native_i.shape[0] >= 4 + num_classes and det_native_i.shape[1] == s21_all_i.shape[0]:
        raw_boxes = det_native_i[:4, :].transpose(0, 1).float().to(pred["bboxes"].device)
        dense_s21 = det_native_i[4 : 4 + num_classes, :].transpose(0, 1).float().to(pred["conf"].device)
        pred_cls = pred["cls"].long().to(dense_s21.device)
        anchor_cls_scores = dense_s21[:, pred_cls].T
        conf_dist = (pred["conf"].float()[:, None] - anchor_cls_scores).abs()

        best_anchor = None
        best_max_err = float("inf")
        for cand_boxes in (raw_boxes, xywh2xyxy(raw_boxes.clone())):
            box_dist = (pred["bboxes"].float()[:, None, :] - cand_boxes[None, :, :]).abs().amax(dim=-1)
            cost = box_dist + 1e3 * conf_dist
            cand_idx = cost.argmin(dim=1)
            cand_err = float(cost[torch.arange(n_pred, device=cost.device), cand_idx].max().item())
            if cand_err < best_max_err:
                best_max_err = cand_err
                best_anchor = cand_idx
        if best_max_err > 1.0 or best_anchor is None:
            raise RuntimeError(f"Failed to align dense Stage-1 21-class rows (max cost={best_max_err:.4f})")
        return dense_s21[best_anchor].to(s21_all_i.device)

    # End2end top-k format: (k, 6 + nm) with [x1, y1, x2, y2, conf, cls, mask_coeff...].
    if topk_anchor_idx_i is None:
        raise ValueError("topk_anchor_idx_i is required for end2end det_native format")
    # Some Ultralytics releases return per-image (K,), others (K, 1).
    if topk_anchor_idx_i.shape not in ((len(det_native_i),), (len(det_native_i), 1)):
        raise ValueError("Expected one anchor index per end-to-end prediction")
    anchors = topk_anchor_idx_i.reshape(-1)
    keep_mask = det_native_i[:, 4] > conf_thres
    kept_rows = keep_mask.nonzero(as_tuple=False).view(-1)[:max_det]
    if (
        len(kept_rows) == n_pred
        and torch.equal(det_native_i[kept_rows, 5], pred["cls"])
        and torch.equal(det_native_i[kept_rows, :4], pred["bboxes"])
    ):
        cand_anchors = anchors[kept_rows]
        cand_scores = s21_all_i[cand_anchors]
        if torch.allclose(
            cand_scores.max(dim=1).values.to(pred["conf"].device),
            pred["conf"].float(),
            atol=1e-4,
        ):
            return cand_scores

    native_boxes = det_native_i[:, :4].float().to(pred["bboxes"].device)
    native_conf = det_native_i[:, 4].float().to(pred["conf"].device)
    native_cls = det_native_i[:, 5].float().to(pred["cls"].device)
    box_dist = (pred["bboxes"].float()[:, None, :] - native_boxes[None, :, :]).abs().amax(dim=-1)
    conf_dist = (pred["conf"].float()[:, None] - native_conf[None, :]).abs()
    cls_mismatch = (pred["cls"].float()[:, None] != native_cls[None, :]).float() * 1e6
    cost = box_dist + 1e3 * conf_dist + cls_mismatch
    best_native_idx = cost.argmin(dim=1)
    best_err = cost[torch.arange(n_pred, device=cost.device), best_native_idx]
    if float(best_err.max().item()) > 1.0:
        raise RuntimeError(f"Failed to align end2end Stage-1 21-class rows (max cost={float(best_err.max().item()):.4f})")
    matched_anchors = anchors[best_native_idx.to(anchors.device)]
    return s21_all_i[matched_anchors]
