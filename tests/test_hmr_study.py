import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hmr_matrix import ARMS
from hmr_score import fuse, scores
from hmr_train import GEOMETRY, Views, loss_for

from coffee_detector.auliya_roi_classifier import ClassBalancedFocalLoss


def example():
    return {
        "gt": np.arange(21),
        "conf": np.full(21, 0.9),
        "cls": np.arange(21),
        "box": np.eye(21),
        "mask": np.eye(21),
        "s1": 0.9 * np.eye(21),
    }


def test_fp_fn_and_wrong_label():
    r = example()
    summary, cm, _, _ = scores([r])
    assert summary["macro_f1"] == 1 and summary["correct"] == 18
    r["cls"][0] = 1
    r["conf"][2] = 0.1
    r["box"][3, 3] = 0.1
    summary, cm, _, _ = scores([r])
    assert (summary["correct"], summary["found"], summary["unmatched"]) == (15, 16, 1)
    assert cm[0, 1] == cm[21, 3] == cm[3, 21] == cm[2, 21] == 1
    assert scores([r], True)["agn_mask"] > summary["mask18"]


def test_fuse_does_not_change_boxes_or_reject_low_conf_candidates():
    r = example()
    r["conf"][-1] = 0.04
    r["s1"] = r["s1"][:-1]
    result = next(fuse([r], [np.roll(np.eye(21), 1, axis=1)[:-1]], 0.55))
    assert tuple(result["cls"][[0, -1]]) == (1, 20)
    assert r["cls"][0] == 0 and result["mask"] is r["mask"]
    with pytest.raises(ValueError):
        next(fuse([r], [np.eye(21)], 0.55))


@pytest.mark.parametrize("arm", list(GEOMETRY))
def test_views(arm):
    sample = (
        np.full((224, 224, 3), 100, dtype=np.uint8),
        np.ones(4),
        np.ones(4) * 2,
        3,
        None,
    )
    for train in [True, False]:
        x, g, y = Views([sample], arm, train)[0]
        assert torch.isfinite(x).all()
        assert tuple(x.shape) == (
            (2, 3, 224, 224) if train and arm == "R5" else (3, 224, 224)
        )
        assert g[0] == {"none": 0, "relative": 1, "shape": 2}[GEOMETRY[arm]] and y == 3
    assert ARMS["large"][0] == "l"


def test_consistency_backprop():
    class Tiny(torch.nn.Module):
        def forward(self, x, g):
            return torch.cat([x.mean((2, 3)), g], dim=1)

    x = torch.randn(3, 2, 3, 8, 8, requires_grad=True)
    loss = loss_for(
        Tiny(), ClassBalancedFocalLoss(), x, torch.zeros(3, 4), torch.arange(3)
    )
    loss.backward()
    assert torch.isfinite(loss) and x.grad.abs().sum() > 0


def test_perturbed():
    from hmr_train import perturbed_view

    poly = np.array([[20, 20], [73, 20], [73, 66], [20, 66]], np.float32)
    im, g = perturbed_view(
        np.full((88, 90, 3), 177, np.uint8), (20, 20, 73, 66), poly, 2601
    )
    assert im.shape == (224, 224, 3) and np.isfinite(g).all() and im[112, 112, 0] == 177
