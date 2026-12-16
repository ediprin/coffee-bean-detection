import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from coffee_detector.auliya_mask2 import HaarMask2Model
from coffee_detector.auliya_supcon import HaarMask2SupConModel, positive_supcon_loss


def test_positive_supcon_loss_clusters_and_handles_edge_cases():
    torch.manual_seed(0)
    # 4 anchors across 2 images: class 0 at anchors 0,1 and class 1 at anchors 2,3
    fg = torch.tensor([[True, True, False], [True, True, False]])
    gt_idx = torch.tensor([[0, 0, 0], [0, 0, 0]])
    batch = {
        "batch_idx": torch.tensor([0, 1]),
        "cls": torch.tensor([[0.0], [1.0]]),
    }

    clustered = torch.zeros((2, 8, 3))
    clustered[0, 0, 0] = 5.0
    clustered[0, 0, 1] = 5.0
    clustered[1, 1, 0] = 5.0
    clustered[1, 1, 1] = 5.0

    mixed = torch.zeros((2, 8, 3))
    mixed[0, 0, 0] = 5.0
    mixed[0, 1, 1] = 5.0
    mixed[1, 0, 0] = 5.0
    mixed[1, 1, 1] = 5.0

    loss_clustered = positive_supcon_loss(clustered, fg, gt_idx, batch)
    loss_mixed = positive_supcon_loss(mixed, fg, gt_idx, batch)
    assert torch.isfinite(loss_clustered) and torch.isfinite(loss_mixed)
    assert loss_clustered < loss_mixed

    # Single positive anchor -> safe zero loss without NaN
    fg_one = torch.tensor([[True, False, False], [False, False, False]])
    emb_req = clustered.clone().requires_grad_(True)
    loss_one = positive_supcon_loss(emb_req, fg_one, gt_idx, batch)
    assert float(loss_one) == 0.0
    loss_one.backward()
    assert torch.isfinite(emb_req.grad).all()


def test_haar_mask2_supcon_preserves_state_dict_and_backprops(tmp_path):
    base_yolo = YOLO("yolo26s-seg.yaml", task="segment")
    cfg = copy.deepcopy(base_yolo.model.yaml)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        ref = HaarMask2Model(cfg, ch=3, nc=21, verbose=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        cand = HaarMask2SupConModel(cfg, ch=3, nc=21, verbose=False)

    ref_sd = ref.state_dict()
    cand_sd = cand.state_dict()
    assert cand_sd.keys() == ref_sd.keys()
    assert all(torch.equal(cand_sd[k], v) for k, v in ref_sd.items())

    # Verify deepcopy (used by ModelEMA) and save/load roundtrip
    cloned = copy.deepcopy(cand)
    ckpt_path = tmp_path / "supcon.pt"
    torch.save({"model": cloned}, ckpt_path)
    loaded = torch.load(ckpt_path, weights_only=False)["model"]

    loaded.args = get_cfg(overrides={"task": "segment", "mask_ratio": 2})
    loaded.train()
    x = torch.rand(2, 3, 64, 64) * 0.7 + 0.15
    masks = torch.zeros((2, 32, 32), dtype=torch.uint8)
    masks[0, 4:20, 4:20] = 1
    masks[1, 10:28, 10:28] = 1
    batch = {
        "img": x,
        "batch_idx": torch.tensor([0, 1]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.375, 0.375, 0.5, 0.5], [0.59, 0.59, 0.56, 0.56]]),
        "masks": masks,
        "sem_masks": masks.clone(),
    }
    loss, _ = loaded(batch)
    assert torch.isfinite(loss).all()
    loss.sum().backward()

    head = loaded.model[-1]
    assert head.cv3[0][-1].weight.grad is not None and torch.isfinite(head.cv3[0][-1].weight.grad).all()
    assert head.one2one_cv3[0][-1].weight.grad is not None and torch.isfinite(head.one2one_cv3[0][-1].weight.grad).all()
    assert head.proto.detail.weight.grad is not None and torch.count_nonzero(head.proto.detail.weight.grad) > 0

    # Eval mode must not populate _supcon_cache and validation loss must stay finite
    head._supcon_cache.clear()
    loaded.eval()
    with torch.no_grad():
        eval_out = loaded.predict(x)
    assert head._supcon_cache == {}
    preds_for_loss = eval_out[1] if isinstance(eval_out, tuple) else eval_out
    val_loss, _ = loaded.loss(batch, preds=preds_for_loss)
    assert torch.isfinite(val_loss).all()
