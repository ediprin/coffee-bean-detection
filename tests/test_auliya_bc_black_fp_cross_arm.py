import importlib
from pathlib import Path

import numpy as np


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_black_fp_cross_arm')


def test_geometry_matching_is_class_blind_and_preserves_same_anchor_on_tie(monkeypatch):
    m = load(monkeypatch)
    ref = np.asarray([0, 0, 10, 10], dtype=np.float32)
    boxes = np.asarray([[0, 0, 10, 10], [0, 0, 10, 10], [4, 4, 14, 14]], dtype=np.float32)
    assert m.aligned_anchors(boxes, ref, 1) == ((1, 1.), (1, 1.))
    same, geo = m.aligned_anchors(boxes, ref, 2)
    assert same[0] == 2 and same[1] < .5
    assert geo == (0, 1.)


def test_score_drop_is_not_a_true_class_switch_or_a_native_tp(monkeypatch):
    m = load(monkeypatch)
    b = dict(raw_top1=5, black=.6)
    assert m.outcomes(b, dict(raw_top1=5, black=.2)) == 'still_black_score_down'
    assert m.outcomes(b, dict(raw_top1=6, black=.2)) == 'black_broken_top1'
    assert m.outcomes(b, dict(raw_top1=7, black=.2)) == 'other_class_top1'
    s = np.zeros((2, 21), dtype=float)
    s[0, [5, 6]] = [.1, .4]
    got = m.snapshot(0, .94, np.zeros((2, 4)), s, np.asarray([1]), np.asarray([6]), np.asarray([.5]), 0)
    assert got['raw_top1'] == 6 and not got['broken_emitted'] and not got['credited_broken_tp_here']
