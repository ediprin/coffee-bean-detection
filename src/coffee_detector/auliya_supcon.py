"""Feature-space Supervised Contrastive (SupCon) loss on YOLO26 Segment26 pre-cls embeddings."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from ultralytics.nn.modules.head import Segment26
from ultralytics.utils import loss as _ultralytics_loss
from ultralytics.utils.loss import E2ELoss

from coffee_detector.auliya_mask2 import HaarMask2Model

_BaseSegmentLoss = getattr(_ultralytics_loss, "SegmentLoss26", _ultralytics_loss.v8SegmentationLoss)

SUPCON_ARM = "HAAR_MASK2_SUPCON"
SUPCON_PROTOCOL = "auliya-official-fold-a-haar-mask2-supcon-v1"
SUPCON_WEIGHT = 0.05
SUPCON_TEMPERATURE = 0.10
SUPCON_MAX_ANCHORS = 1536
SUPCON_CONTRACT = {
    "kind": "positive_anchor_precls_supcon_p3_p5",
    "relative_to_native_cls_gain": SUPCON_WEIGHT,
    "temperature": SUPCON_TEMPERATURE,
    "max_anchors": SUPCON_MAX_ANCHORS,
    "branches": ["one2many", "one2one"],
}


class _PreClsCaptureHook:
    """Picklable forward pre-hook capturing penultimate cv3 features during training."""

    def __init__(self, head: Segment26, branch: str, level_index: int) -> None:
        self.head = head
        self.branch = branch
        self.level_index = level_index

    def __call__(self, module, inputs) -> None:
        if not self.head.training:
            return
        cache = getattr(self.head, "_supcon_cache", None)
        if cache is None:
            cache = {}
            self.head._supcon_cache = cache
        if self.level_index == 0:
            cache[self.branch] = []
        feat = inputs[0]
        bs, ch = feat.shape[:2]
        cache[self.branch].append(feat.reshape(bs, ch, -1))


def positive_supcon_loss(
    embeddings: torch.Tensor,
    foreground: torch.Tensor,
    target_gt_index: torch.Tensor,
    batch: dict,
    *,
    temperature: float = SUPCON_TEMPERATURE,
    max_anchors: int = SUPCON_MAX_ANCHORS,
) -> torch.Tensor:
    """AMP-safe SupCon over L2-normalized pre-cls embeddings of positive anchors (P3-P5)."""
    if not torch.any(foreground):
        return embeddings.sum() * 0.0

    image_index = batch["batch_idx"].reshape(-1).to(device=embeddings.device, dtype=torch.long)
    gt_classes = batch["cls"].reshape(-1).to(device=embeddings.device, dtype=torch.long)
    counts = torch.bincount(image_index, minlength=embeddings.shape[0])
    offsets = counts.cumsum(0) - counts
    labels = gt_classes[(target_gt_index.long() + offsets[:, None])[foreground]]
    feats = embeddings.transpose(1, 2)[foreground].float()

    n = int(feats.shape[0])
    if n < 2:
        return embeddings.sum() * 0.0
    if n > max_anchors:
        step = max(1, n // max_anchors)
        feats = feats[::step][:max_anchors]
        labels = labels[::step][:max_anchors]
        n = int(feats.shape[0])

    z = F.normalize(feats, dim=1, eps=1e-6)
    sim = (z @ z.T) / float(temperature)
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    pos_mask = (labels[:, None] == labels[None, :]) & ~self_mask
    pos_count = pos_mask.sum(dim=1)
    valid = pos_count > 0
    if not torch.any(valid):
        return embeddings.sum() * 0.0

    logits = sim.masked_fill(self_mask, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos_log_prob = log_prob.masked_fill(~pos_mask, 0.0)
    mean_log_pos = pos_log_prob.sum(dim=1)[valid] / pos_count[valid].float()
    return -mean_log_pos.mean()


class SupConSegmentLoss(_BaseSegmentLoss):
    """Add feature-space SupCon regularization onto SegmentLoss26 classification branch."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self._head = model.model[-1]
        self._branch = "one2one" if tal_topk2 is not None else "one2many"

    def get_assigned_targets_and_loss(self, preds, batch):
        assignment, loss, items = super().get_assigned_targets_and_loss(preds, batch)
        if not self._head.training:
            return assignment, loss, items
        cache = getattr(self._head, "_supcon_cache", None)
        if not cache or self._branch not in cache or len(cache[self._branch]) != self._head.nl:
            raise RuntimeError(f"Missing pre-cls embeddings for branch {self._branch}")
        embeddings = torch.cat(cache.pop(self._branch), dim=-1)
        foreground, target_gt_index = assignment[:2]
        supcon = positive_supcon_loss(embeddings, foreground, target_gt_index, batch)
        cls = loss[1] + self.hyp.cls * SUPCON_WEIGHT * supcon
        updated_loss = torch.stack((loss[0], cls, loss[2]))
        if isinstance(items, dict):
            updated_items = {**items, "cls_loss": cls.detach()}
        else:
            updated_items = updated_loss.detach()
        return assignment, updated_loss, updated_items


class HaarMask2SupConModel(HaarMask2Model):
    """Exact HaarMask2Model architecture/weights with pre-cls SupCon training objective."""

    def __init__(self, cfg, *, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        head = self.model[-1]
        if type(head) is not Segment26 or getattr(head, "one2one_cv3", None) is None:
            raise TypeError("Expected the native dual-branch YOLO26 Segment26 head")
        self.frequency_arm = SUPCON_ARM
        self._register_precls_hooks(head)

    @staticmethod
    def _register_precls_hooks(head: Segment26) -> None:
        head._supcon_cache = {}
        for branch, cls_heads in (("one2many", head.cv3), ("one2one", head.one2one_cv3)):
            for level_idx, seq in enumerate(cls_heads):
                seq[-1].register_forward_pre_hook(_PreClsCaptureHook(head, branch, level_idx))

    def init_criterion(self):
        return E2ELoss(self, SupConSegmentLoss)
