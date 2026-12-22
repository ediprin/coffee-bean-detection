import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hmr_bc_eval import fixed_predictions
from hmr_bc_similarity import compare, features
from hmr_bc_stats import metric, paired
from hmr_bc_train import DiagnosticCNN, represent
from hmr_score import fuse


def test_fixed_does_not_promote():
    src = {
        "conf": np.array([0.2, 0.5, 0.04]),
        "cls": np.array([0, 1, 2]),
        "s1": np.array([[0.2, 0.1, 0.01], [0.3, 0.5, 0.01]]),
    }
    two = list(fuse([src], [np.array([[0.0, 1, 0], [1.0, 0, 0]])], 0.55))
    fixed = fixed_predictions([src], two)[0]
    assert fixed["cls"].tolist() == [1, 0, 2]
    assert np.array_equal(fixed["conf"], src["conf"])
    assert two[0]["conf"][0] > 0.25 > fixed["conf"][0]
    assert src["cls"].tolist() == [0, 1, 2]


def test_geometry_uses_source_only():
    geo = {"relative": np.array([[1.0, 1.0], [3.0, 5.0]], np.float32)}
    _, stats = represent(geo, "relative")
    g, _ = represent(
        {"relative": np.array([[4.0, 3.0]], np.float32)}, "relative", stats
    )
    assert torch.allclose(g, torch.tensor([[2.0, 0.0]]))
    assert torch.count_nonzero(represent(geo, "none")[0]) == 0


def test_pair_order(tmp_path):
    a = np.ones((2, 3, 18), dtype=int)
    assert np.allclose(metric(a), 1.0)
    np.savez(tmp_path / "top1.npz", images=["x", "y"], stats=a)
    for j in range(3):
        np.savez(tmp_path / f"fixed_s{j}.npz", images=["x", "y"], stats=a)
    rows = []
    paired(tmp_path, [("fixed", "top1")], rows, reps=25)
    assert np.max(np.abs(np.array(rows)[:, 3:].astype(float))) == 0.0
    np.savez(tmp_path / "fixed_s1.npz", images=["y", "x"], stats=a)
    with pytest.raises(ValueError):
        paired(tmp_path, [("fixed", "top1")], [], reps=25)


def test_texture_shift():
    x = np.random.default_rng(1).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    y = np.roll(x, (4, 2), axis=(0, 1))
    score, mae, dx, dy, _ = compare(x, y, features(x)[1], features(y)[1])
    assert score > 0.99 and mae < 1 and (dx, dy) == (2, 4)


def test_cnn_output():
    model = DiagnosticCNN()
    y = model(torch.rand(4, 3, 96, 96), torch.ones(4, 4))
    assert y.shape == (4, 21)
    y.mean().backward()
    assert torch.isfinite(model.net[0].weight.grad).all()
