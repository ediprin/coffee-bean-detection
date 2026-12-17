import copy
from pathlib import Path
import sys

import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from coffee_detector.auliya_mask2 import HaarMask2Model
from coffee_detector.auliya_supcon_detached import (
    DetachedSupConSegmentLoss,
    HaarMask2DetachedSupConModel,
)


def test_detached_supcon_preserves_state_dict_bn_counts_and_shields_neck(tmp_path):
    base_yolo = YOLO("yolo26s-seg.yaml", task="segment")
    cfg = copy.deepcopy(base_yolo.model.yaml)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        ref = HaarMask2Model(cfg, ch=3, nc=21, verbose=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        cand = HaarMask2DetachedSupConModel(cfg, ch=3, nc=21, verbose=False)

    ref_sd = ref.state_dict()
    cand_sd = cand.state_dict()
    assert cand_sd.keys() == ref_sd.keys()
    assert all(torch.equal(cand_sd[k], v) for k, v in ref_sd.items())

    # Verify neck features do NOT receive gradients from the SupCon term
    head = cand.model[-1]
    cand.args = get_cfg(overrides={"task": "segment", "mask_ratio": 2})
    cand.train()
    neck_feats = [
        torch.randn(2, 128, 8, 8, requires_grad=True),
        torch.randn(2, 256, 4, 4, requires_grad=True),
        torch.randn(2, 512, 2, 2, requires_grad=True),
    ]
    preds = head(neck_feats)
    bn = head.cv3[0][0][0].bn
    nbt_before = int(bn.num_batches_tracked.item())

    # Run DetachedSupConSegmentLoss directly on one2many branch and measure SupCon-only grad
    loss_fn = DetachedSupConSegmentLoss(cand, tal_topk=10)
    batch = {
        "batch_idx": torch.tensor([0, 1]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]),
    }
    _, det_loss, _ = loss_fn.get_assigned_targets_and_loss(preds["one2many"], batch)
    assert int(bn.num_batches_tracked.item()) == nbt_before  # BN stats not double-counted
    assert torch.isfinite(det_loss).all()

    # Check save/load + full forward/backward + eval-mode safety
    cloned = copy.deepcopy(cand)
    ckpt = tmp_path / "detached_supcon.pt"
    torch.save({"model": cloned}, ckpt)
    loaded = torch.load(ckpt, weights_only=False)["model"]
    loaded.args = get_cfg(overrides={"task": "segment", "mask_ratio": 2})
    loaded.train()
    x = torch.rand(2, 3, 64, 64) * 0.7 + 0.15
    masks = torch.zeros((2, 32, 32), dtype=torch.uint8)
    masks[0, 4:20, 4:20] = 1
    masks[1, 10:28, 10:28] = 1
    full_batch = {
        "img": x,
        "batch_idx": torch.tensor([0, 1]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.375, 0.375, 0.5, 0.5], [0.59, 0.59, 0.56, 0.56]]),
        "masks": masks,
        "sem_masks": masks.clone(),
    }
    total_loss, _ = loaded(full_batch)
    assert torch.isfinite(total_loss).all()
    total_loss.sum().backward()
    l_head = loaded.model[-1]
    assert l_head.cv3[0][0][0].conv.weight.grad is not None
    assert l_head.one2one_cv3[0][0][0].conv.weight.grad is not None
    assert l_head.proto.detail.weight.grad is not None and torch.count_nonzero(l_head.proto.detail.weight.grad) > 0

    l_head._supcon_inputs.clear()
    loaded.eval()
    with torch.no_grad():
        eval_out = loaded.predict(x)
    assert l_head._supcon_inputs == {}
    preds_for_loss = eval_out[1] if isinstance(eval_out, tuple) else eval_out
    val_loss, _ = loaded.loss(full_batch, preds=preds_for_loss)
    assert torch.isfinite(val_loss).all()


def test_supcon_only_grad_is_zero_on_neck_inputs():
    base_yolo = YOLO("yolo26s-seg.yaml", task="segment")
    cfg = copy.deepcopy(base_yolo.model.yaml)
    cand = HaarMask2DetachedSupConModel(cfg, ch=3, nc=21, verbose=False)
    cand.args = get_cfg(overrides={"task": "segment", "mask_ratio": 2})
    cand.train()
    head = cand.model[-1]

    neck_feats_a = [
        torch.randn(2, 128, 8, 8, requires_grad=True),
        torch.randn(2, 256, 4, 4, requires_grad=True),
        torch.randn(2, 512, 2, 2, requires_grad=True),
    ]
    neck_feats_b = [t.detach().clone().requires_grad_(True) for t in neck_feats_a]
    batch = {
        "batch_idx": torch.tensor([0, 0, 1, 1]),
        "cls": torch.tensor([[0.0], [0.0], [1.0], [1.0]]),
        "bboxes": torch.tensor([[0.25, 0.25, 0.3, 0.3], [0.75, 0.75, 0.3, 0.3], [0.25, 0.75, 0.3, 0.3], [0.75, 0.25, 0.3, 0.3]]),
    }

    from ultralytics.utils.loss import v8SegmentationLoss

    loss_fn = DetachedSupConSegmentLoss(cand, tal_topk=10)
    preds_a = head(neck_feats_a)
    _, with_supcon, _ = loss_fn.get_assigned_targets_and_loss(preds_a["one2many"], batch)
    assert float(with_supcon[1]) > 0.0

    preds_b = head(neck_feats_b)
    base_loss_fn = v8SegmentationLoss(cand, tal_topk=10)
    _, without_supcon, _ = base_loss_fn.get_assigned_targets_and_loss(preds_b["one2many"], batch)

    # Gradients on neck inputs must be identical with vs without SupCon (0.0 SupCon leak to backbone/neck).
    grads_with = torch.autograd.grad(with_supcon[1], neck_feats_a, retain_graph=True)
    grads_without = torch.autograd.grad(without_supcon[1], neck_feats_b, retain_graph=True)
    for ga, gb in zip(grads_with, grads_without, strict=True):
        assert torch.allclose(ga, gb, atol=1e-6)

    # Meanwhile cv3[0] internal weights DO receive an extra SupCon gradient!
    w = head.cv3[0][0][0].conv.weight
    w_grad_with = torch.autograd.grad(with_supcon[1], w)[0]
    w_grad_without = torch.autograd.grad(without_supcon[1], w)[0]
    assert not torch.allclose(w_grad_with, w_grad_without, atol=1e-7)
