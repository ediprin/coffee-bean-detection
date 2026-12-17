"""Detached-neck Supervised Contrastive (SupCon) loss confined to YOLO26 Segment26 cv3 heads."""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn
from ultralytics.nn.modules.head import Segment26
from ultralytics.utils import loss as _ultralytics_loss
from ultralytics.utils.loss import E2ELoss

from coffee_detector.auliya_mask2 import HaarMask2Model
from coffee_detector.auliya_supcon import SUPCON_MAX_ANCHORS, SUPCON_TEMPERATURE, positive_supcon_loss

_BaseSegmentLoss = getattr(_ultralytics_loss, "SegmentLoss26", _ultralytics_loss.v8SegmentationLoss)

SUPCON_DETACHED_ARM = "HAAR_MASK2_SUPCON_DETACHED"
SUPCON_DETACHED_PROTOCOL = "auliya-official-fold-a-haar-mask2-supcon-detached-v1"
SUPCON_DETACHED_WEIGHT = 0.025
SUPCON_DETACHED_CONTRACT = {
    "kind": "detached_neck_precls_supcon_p3_p5",
    "relative_to_native_cls_gain": SUPCON_DETACHED_WEIGHT,
    "temperature": SUPCON_TEMPERATURE,
    "max_anchors": SUPCON_MAX_ANCHORS,
    "branches": ["one2many", "one2one"],
    "backbone_proto_shielded": True,
}


class _DetachedInputHook:
    """Picklable forward pre-hook caching detached neck features entering cv3[level][0]."""

    def __init__(self, head: Segment26, branch: str, level_index: int) -> None:
        self.head = head
        self.branch = branch
        self.level_index = level_index

    def __call__(self, module, inputs) -> None:
        if not self.head.training:
            return
        cache = getattr(self.head, "_supcon_inputs", None)
        if cache is None:
            cache = {}
            self.head._supcon_inputs = cache
        if self.level_index == 0:
            cache[self.branch] = []
        cache[self.branch].append(inputs[0].detach())


@contextmanager
def _freeze_bn_running_stats(cls_heads: nn.ModuleList):
    """Prevent double-counting BatchNorm running stats when recomputing cv3[:2] for detached SupCon."""
    saved = []
    for level in cls_heads:
        for seq in level[:2]:
            for mod in seq.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    saved.append((mod, mod.momentum, mod.num_batches_tracked.clone() if mod.num_batches_tracked is not None else None))
                    mod.momentum = 0.0
    try:
        yield
    finally:
        for mod, mom, nbt in saved:
            mod.momentum = mom
            if nbt is not None and mod.num_batches_tracked is not None:
                mod.num_batches_tracked.copy_(nbt)


class DetachedSupConSegmentLoss(_BaseSegmentLoss):
    """Apply SupCon purely inside cv3 / one2one_cv3 without flowing gradients to backbone/proto."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self._head = model.model[-1]
        self._branch = "one2one" if tal_topk2 is not None else "one2many"

    def get_assigned_targets_and_loss(self, preds, batch):
        assignment, loss, items = super().get_assigned_targets_and_loss(preds, batch)
        if not self._head.training:
            return assignment, loss, items

        cache = getattr(self._head, "_supcon_inputs", None)
        if not cache or self._branch not in cache or len(cache[self._branch]) != self._head.nl:
            raise RuntimeError(f"Missing detached cv3 inputs for branch {self._branch}")
        neck_inputs = cache.pop(self._branch)
        cls_heads = self._head.one2one_cv3 if self._branch == "one2one" else self._head.cv3

        feats = []
        with _freeze_bn_running_stats(cls_heads):
            for seq, x_det in zip(cls_heads, neck_inputs, strict=True):
                h = seq[:-1](x_det)
                feats.append(h.reshape(h.shape[0], h.shape[1], -1))

        embeddings = torch.cat(feats, dim=-1)
        foreground, target_gt_index = assignment[:2]
        supcon = positive_supcon_loss(embeddings, foreground, target_gt_index, batch)
        cls = loss[1] + self.hyp.cls * SUPCON_DETACHED_WEIGHT * supcon
        updated_loss = torch.stack((loss[0], cls, loss[2]))
        updated_items = {**items, "cls_loss": cls.detach()} if isinstance(items, dict) else updated_loss.detach()
        return assignment, updated_loss, updated_items


class HaarMask2DetachedSupConModel(HaarMask2Model):
    """Exact HaarMask2Model architecture/weights with backbone-shielded SupCon in cv3."""

    def __init__(self, cfg, *, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        head = self.model[-1]
        if type(head) is not Segment26 or getattr(head, "one2one_cv3", None) is None:
            raise TypeError("Expected the native dual-branch YOLO26 Segment26 head")
        self.frequency_arm = SUPCON_DETACHED_ARM
        self._register_detached_hooks(head)

    @staticmethod
    def _register_detached_hooks(head: Segment26) -> None:
        head._supcon_inputs = {}
        for branch, cls_heads in (("one2many", head.cv3), ("one2one", head.one2one_cv3)):
            for level_idx, seq in enumerate(cls_heads):
                seq[0].register_forward_pre_hook(_DetachedInputHook(head, branch, level_idx))

    def init_criterion(self):
        return E2ELoss(self, DetachedSupConSegmentLoss)
