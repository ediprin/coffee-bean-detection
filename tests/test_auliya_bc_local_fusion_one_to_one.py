import importlib
from pathlib import Path

import numpy as np


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_local_fusion_one_to_one')


def test_wrong_class_cannot_take_true_class_credit(monkeypatch):
    m = module(monkeypatch)
    iou = np.asarray([[.99, .72]], dtype=np.float32)
    matches, owners = m.verified_matches(iou, np.asarray([4, 6]), np.asarray([6]))[0]
    assert matches == {0: 1}
    assert owners == {1: 0}


def test_same_class_neighbor_can_claim_only_eligible_candidate(monkeypatch):
    m = module(monkeypatch)
    iou = np.asarray([[.59], [.81]], dtype=np.float32)
    matches, owners = m.verified_matches(iou, np.asarray([6]), np.asarray([6, 6]))[0]
    assert matches == {1: 0}
    assert m.mask_failure(iou[0] >= .5, matches.get(0), owners, 0) == 'candidate_prefers_other_same_class_gt'


def test_no_reoffer_after_duplicate_target_resolution(monkeypatch):
    m = module(monkeypatch)
    iou = np.asarray([[.85, .89], [.83, .86]], dtype=np.float32)
    matches, owners = m.verified_matches(iou, np.asarray([6, 6]), np.asarray([6, 6]))[0]
    assert owners == {0: 0, 1: 0}
    assert len(matches) == 1 and 1 not in matches
