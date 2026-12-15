import importlib
from pathlib import Path

import numpy as np


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_local_fusion_score_overlap')


def test_score_ranking_uses_half_credit_for_ties(monkeypatch):
    m = module(monkeypatch)
    assert m.score_summary(np.asarray([.2, .4]), np.asarray([.1, .2, .5])) == 3.5 / 6
    assert m.score_summary(np.asarray([]), np.asarray([.1])) is None


def test_fp_reasons_separate_weak_masks_duplicates_and_class_overlap(monkeypatch):
    m = module(monkeypatch)
    y = np.asarray([5, 4, 6])
    iou = np.asarray([.45, .8, .78])
    assert m.fp_type(5, y, iou, np.asarray([.6, .1, .1])) == ('same_class_mask_duplicate_or_conflict', None)
    assert m.fp_type(5, y, np.asarray([.6, .8, .78]), iou) == ('same_class_box_weak_mask', None)
    assert m.fp_type(5, y, iou, iou) == ('other_class_box_overlap', 'ambiguous')
    assert m.fp_type(5, y, np.asarray([.3, .6, .3]), iou) == ('other_class_box_overlap', '4')
    assert m.fp_type(5, y, np.asarray([.3, .3, .3]), iou) == ('no_box_overlap_at_50', None)


def test_diagnostic_cut_counts_existing_tp_without_rematching(monkeypatch):
    m = module(monkeypatch)
    rows = [
        dict(score=.06, tp_mask50=True, fp_type=None, other_source=None),
        dict(score=.25, tp_mask50=False, fp_type='other_class_box_overlap', other_source='4'),
        dict(score=.049, tp_mask50=False, fp_type='no_box_overlap_at_50', other_source=None),
    ]
    report = m.describe(rows, n_gt=3)
    assert report['cuts']['0.05']['tp'] == 1
    assert report['cuts']['0.05']['fp'] == 1
    assert report['cuts']['0.05']['recall'] == 1 / 3
    assert report['cuts']['0.25']['tp'] == 0
    assert report['cuts']['0.25']['fp'] == 1
