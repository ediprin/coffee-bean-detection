"""Protect paired comparisons, image ordering and label-only controls."""

import numpy as np
import pytest
from hmr_cross_eval import native, read_probs, tag
from hmr_cross_group_eval import ROI_V2_SHAS, decisions, given_original_scores, read_roi
from hmr_cross_pairs import pairs
from hmr_cross_replay import compare
from hmr_cross_small_eval import top_labels
from hmr_integrate_roi import model_hash
from hmr_score import fuse


def test_top_label_missing_counts_and_boundary():
    scores = (
        np.eye(21)[[2, 1, 3, 4, 1]] * np.array([0.25, 0.07, 0.24, 0.42, 0.73])[:, None]
    )
    assert top_labels(scores, np.array([0, 1, 1, 1, 2])).tolist() == [21, 2, 21, 21, 1]
    with pytest.raises(ValueError):
        top_labels(scores, np.array([2, 2]))


def test_linfusion_changes_class_and_can_add_candidate():
    old = {
        "key": "i",
        "gt": np.array([3, 2]),
        "cls": np.array([0, 1]),
        "conf": np.array([0.6, 0.15]),
        "s1": np.eye(21)[[0, 1]] * np.array([[0.6], [0.15]]),
        "box": np.array([[1.0, 0.0], [0.0, 1.0]]),
        "mask": np.eye(2),
    }
    new = list(fuse([old], [np.eye(21)[[3, 2]]], 0.55))
    fixed = given_original_scores([old], new)
    assert decisions([old]).tolist() == [0, 21]
    assert decisions(fixed).tolist() == [3, 21]
    assert decisions(new).tolist() == [3, 2]
    for k in ["box", "mask", "conf"]:
        assert old[k] is fixed[0][k]
    assert old["cls"].tolist() == [0, 1]


def test_agnostic_match_only_one_truth_gets_a_prediction():
    row = {
        "gt": np.array([1, 1]),
        "cls": np.array([1]),
        "conf": np.array([0.75]),
        "box": np.array([[0.8], [0.7]]),
    }
    assert decisions([row]).tolist() == [1, 21]


def test_group_a_roi_disallows_shuffled_images_and_seed(tmp_path):
    rows = [{"key": "a", "s1": np.empty((0, 21))}, {"key": "b", "s1": np.ones((1, 21))}]

    def save(keys, seed=0):
        np.savez(
            tmp_path / "roi0.npz",
            checkpoint=ROI_V2_SHAS[seed],
            keys=keys,
            lengths=np.array([0, 1]),
            probs=np.eye(21)[[3]],
            crop_sha256="digest",
        )

    save(["a", "b"])
    assert read_roi(tmp_path, rows, 0)[0].shape == (1, 21)
    save(["b", "a"])
    with pytest.raises(AssertionError):
        read_roi(tmp_path, rows, 0)
    save(["a", "b"], seed=1)
    with pytest.raises(ValueError):
        read_roi(tmp_path, rows, 0)


def test_fold_a_checks_proposal_per_image(tmp_path):
    rows = [
        {"key": "a", "conf": np.array([0.04, 0.05])},
        {"key": "b", "conf": np.array([0.1])},
    ]
    for length in [[1, 1], [2, 0]]:
        np.savez(
            tmp_path / "rgb_orig_s0.npz",
            keys=["a", "b"],
            lengths=length,
            checkpoint=model_hash(0),
            probs=np.eye(21)[[0, 1]],
            crop_sha256="digest",
        )
        if length == [1, 1]:
            assert read_probs(tmp_path, "rgb", "orig", 0, rows)[1].tolist() == length
        else:
            with pytest.raises(AssertionError):
                read_probs(tmp_path, "rgb", "orig", 0, rows)


def test_pairs_are_directional_and_have_no_duplicate_comparisons():
    p = list(pairs(True))
    assert len(p) == len(set(p))
    for k in ["haar", "rgb", "mask2", "haar_mask2"]:
        assert ("ROI_on_native", tag(k), native(k)) in p
    assert ("MASK2_on_Haar", tag("haar_mask2"), tag("haar")) in p
    assert ("Haar_on_MASK2", tag("haar_mask2"), tag("mask2")) in p


def test_replay_detects_a_missing_file_or_matrix_change(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    np.savez(a / "cm.npz", test=[1, 0])
    with pytest.raises(ValueError):
        compare(a, b)
    np.savez(b / "cm.npz", test=[1, 0])
    compare(a, b)
    np.savez(b / "cm.npz", test=[0, 1])
    with pytest.raises(AssertionError):
        compare(a, b)


def test_consensus_distinguishes_always_wrong_from_same_label():
    from hmr_cross_errors import consensus

    y = np.array([0, 1, 2, 3])
    native = np.array([0, 0, 2, 3])
    new = np.array([[1, 1, 2, 3], [2, 1, 2, 3], [3, 1, 2, 21]])
    out = consensus(y, native, new)
    assert out["all_damaged"] == 1 and out["all_rescued"] == 1
    assert out["predictions_agree"] == 2 and out["all_correct"] == 2
    assert out["never_correct"] == 1
    with pytest.raises(ValueError):
        consensus(y, native, new[:2])
