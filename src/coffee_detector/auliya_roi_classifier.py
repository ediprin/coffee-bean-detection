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
ROI_SIZE = 224
CONTEXT_PAD = 0.14
GEOM_DIM = 4
NUM_CLASSES = 21

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def extract_gt_boxes_from_label(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Parse YOLO polygon or box label lines into (class_id, (x1, y1, x2, y2)) pixels."""
    if not label_path.is_file():
        return []
    boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        if len(coords) == 4:
            xc, yc, bw, bh = coords
            x1 = max(0.0, (xc - 0.5 * bw) * img_w)
            y1 = max(0.0, (yc - 0.5 * bh) * img_h)
            x2 = min(float(img_w), (xc + 0.5 * bw) * img_w)
            y2 = min(float(img_h), (yc + 0.5 * bh) * img_h)
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs = [coords[i] * img_w for i in range(0, len(coords), 2)]
            ys = [coords[i + 1] * img_h for i in range(0, len(coords), 2)]
            x1 = max(0.0, min(xs))
            y1 = max(0.0, min(ys))
            x2 = min(float(img_w), max(xs))
            y2 = min(float(img_h), max(ys))
        else:
            continue
        if x2 > x1 + 1.0 and y2 > y1 + 1.0:
            boxes.append((cls_id, (x1, y1, x2, y2)))
    return boxes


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


def normalize_roi_batch(crops_uint8: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Convert (N, H, W, 3) uint8 RGB batch into ImageNet-normalized (N, 3, H, W) float32."""
    tensor = torch.from_numpy(crops_uint8).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return (tensor - mean) / std


class ROIFineGrainedClassifier(nn.Module):
    """ConvNeXt-Tiny visual encoder fused with explicit normalized object-size MLP."""

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        feat_dim = backbone.classifier[2].in_features
        backbone.classifier = nn.Sequential(backbone.classifier[0], backbone.classifier[1])
        self.backbone = backbone
        self.geom_mlp = nn.Sequential(
            nn.LayerNorm(GEOM_DIM),
            nn.Linear(GEOM_DIM, 64),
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
    keep_mask = det_native_i[:, 4] > conf_thres
    kept_rows = keep_mask.nonzero(as_tuple=False).view(-1)[:max_det]
    if len(kept_rows) == n_pred:
        cand_anchors = topk_anchor_idx_i[kept_rows, 0]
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
    matched_anchors = topk_anchor_idx_i[best_native_idx.to(topk_anchor_idx_i.device), 0]
    return s21_all_i[matched_anchors]
