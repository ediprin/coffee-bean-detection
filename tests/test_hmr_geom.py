"""Contracts for the geometry intervention, paired classifier training and rank audit."""

import numpy as np
import pandas as pd
import pytest
import torch
from hmr_geom_binary import apply, decide, unit
from hmr_geom_match import match_size
from hmr_geom_model import (
    Readout,
    aspect_only,
    change_scale,
    intervene,
    train_head,
    transform,
    weights_digest,
)
from hmr_geom_normal import one_score
from hmr_geom_rank import selected, truth_ranks
from hmr_geom_replay import verify
from hmr_geom_summary import weighted_f1

from coffee_detector.auliya_roi_classifier import (
    ROIFineGrainedClassifier,
    compute_geom_features,
)


def geometry(w, h):
    return torch.tensor(compute_geom_features((0, 0, w, h), 4000, 3000))


def test_scale_agrees_with_real_boxes_and_roundtrip():
    g = torch.stack([geometry(300, 450), geometry(120, 90)])
    alt = change_scale(g, torch.tensor([1.5, 2 / 3]))
    torch.testing.assert_close(
        alt, torch.stack([geometry(450, 675), geometry(80, 60)]), atol=1e-6, rtol=1e-6
    )
    torch.testing.assert_close(change_scale(alt, torch.tensor([2 / 3, 1.5])), g)
    torch.testing.assert_close(g[:, 3], alt[:, 3])
    for k in [0.0, -1.0, np.nan, torch.ones(4)]:
        with pytest.raises(ValueError):
            change_scale(g, k)


def test_aspect_removes_size_and_keeps_elongation():
    x = torch.stack([geometry(300, 450), geometry(120, 180), geometry(70, 70)])
    y = aspect_only(x, x)
    torch.testing.assert_close(y[0], y[1])
    torch.testing.assert_close(y[:, 3], x[:, 3])
    assert (y[0] != y[2]).any()
    torch.testing.assert_close(transform("CONST", x, x), torch.zeros_like(x))
    torch.testing.assert_close(transform("JITTER", x, x), x)
    assert (
        transform("PERM", x, x, torch.Generator().manual_seed(76))
        .sort(0)
        .values.equal(x.sort(0).values)
    )


def test_readout_matches_checkpoint_layers():
    net = ROIFineGrainedClassifier(pretrained=False).eval()
    new = Readout().eval()
    new.load_state_dict(
        {k: v for k, v in net.state_dict().items() if not k.startswith("backbone.")}
    )
    x = torch.randn(4, 768)
    g = torch.randn(4, 4)
    with torch.no_grad():
        expected = net.head(torch.cat([x, net.geom_mlp(g)], 1))
        torch.testing.assert_close(new(x, g), expected)
        torch.testing.assert_close(
            torch.from_numpy(dict(intervene(new, x, g, g, 95))["BASE"]),
            expected.softmax(1),
        )


def test_paired_refit_has_equal_initialization_and_dropout():
    torch.set_num_threads(1)
    y = torch.arange(21).repeat(2)
    x = torch.randn(len(y), 768)
    g = torch.stack([geometry(40 + j, 60) for j in range(len(y))])
    names = [str(k) for k in range(21)]
    base, old = train_head(x, g, y, names, 0, "REL", epochs=2)
    other, rows = train_head(x, g, y, names, 0, "JITTER", epochs=2)
    replica, again = train_head(x, g, y, names, 0, "REL", epochs=2)
    for key in ["init", "order", "dropout_rng"]:
        assert [r[key] for r in rows] == [r[key] for r in old]
    assert old == again and weights_digest(replica) == weights_digest(base)
    assert weights_digest(base) != weights_digest(other)


def test_match_caliper_one_to_one_without_peeking_at_correctness():
    df = pd.DataFrame(
        {
            "variation": ["V1", "V1", "V2", "V2", "V2", "V1"],
            "class_id": [2, 2, 2, 2, 3, 20],
            "longside640": [40, 41, 40, 42, 41, 41],
            "outcome": [0, 1, 0, 1, 0, 0],
        }
    )
    m = match_size(df, 1.1)
    assert m.tolist() == [[0, 2], [1, 3]]
    df["outcome"] = 1 - df.outcome
    assert match_size(df, 1.1).tolist() == m.tolist()
    assert len(match_size(df, 1.0)) == 1
    with pytest.raises(ValueError):
        match_size(df, 0.9)


def test_paired_f1_gives_macro_over_class_then_seed():
    stats = np.ones((3, 3, 18), int)
    stats[:, 0, :9] = 0
    a = weighted_f1([stats] * 3, np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]))
    np.testing.assert_array_equal(a, [0.5, 0.5])


def test_rank_handles_no_prediction_and_proposal_offsets():
    a = {
        "gt": np.array([0, 1]),
        "conf": np.array([0.001, 0.25, 0.05]),
        "box": np.array([[1.0, 0.5, 0.01], [0.01, 0.1, 1.0]]),
    }
    b = {"gt": np.array([1]), "conf": np.array([0.8]), "box": np.array([[1.0]])}
    assert selected([a, b]).tolist() == [0, -1, 2]
    scores = np.zeros((2, 21))
    scores[0, 20] = 0.5
    scores[0, 4] = 0.2
    scores[1, 0] = 0.9
    pred, rank = truth_ranks(scores, np.array([4, 0]))
    assert pred.tolist() == [20, 0] and rank.tolist() == [2, 1]


def test_normal_ranking_can_be_high_despite_low_top1():
    p = np.zeros((4, 21))
    p[:, 1] = 0.7
    p[:, 10] = [0.11, 0.25, 0.04, 0.01]
    z = one_score(np.array([10, 10, 0, 1]), p, -1)
    assert z["auc"] == 1.0 and z["normal_pred_normal"] == 0
    with pytest.raises(ValueError):
        one_score(np.array([10, 10, 0, 1]), p, 10)


def test_secondary_binary_gate_uses_all_proposals_and_no_gt():
    probs = np.eye(21)[[1, 10, 16]]
    probs[1, 7] = 0.7
    y = decide(probs, np.array([0.5, 0.49, 0.25]))
    assert y.tolist() == [10, 7, 16] and probs[1, 10] == 1
    a = {"conf": np.array([0.9, 0.001, 0.05, 0.33]), "cls": np.array([0, 3, 0, 8])}
    pred = apply([a], y)[0]
    assert pred["cls"].tolist() == [10, 3, 7, 16]
    assert pred["conf"] is a["conf"] and a["cls"].tolist() == [0, 3, 0, 8]
    with pytest.raises(ValueError):
        unit(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        decide(probs, np.array([0.2]))


def test_replay_rejects_difference(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    np.savez(a / "x.npz", a=np.array([2, 1]))
    with pytest.raises(ValueError):
        verify(a, b)
    np.savez(b / "x.npz", a=np.array([2, 1]))
    verify(a, b)
    np.savez(b / "x.npz", a=np.array([2, 2]))
    with pytest.raises(AssertionError):
        verify(a, b)
