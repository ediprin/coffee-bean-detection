import importlib
from pathlib import Path

import numpy as np


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_haar_remaining_fp')


def test_native_mask_duplicate_tracks_one_to_one_gt_claim(monkeypatch):
    m = _module(monkeypatch)
    boxes = np.array([[0, 0, 10, 10]] * 3)
    scores = np.array([.7, .4, .8])
    classes = np.array([0, 0, 2])
    targets = np.array([0])
    miou = np.array([[.9, .8, .95]])
    assigned = m.assigned_predictions(miou, targets, classes)
    assert assigned == {0: 0}
    row = m.describe_fp(1, boxes, scores, classes, targets, np.ones_like(miou), miou, assigned, np.ones(3))
    assert row['cause'] == 'duplicate'
    assert row['duplicate_winner_score'] == .7


def test_lower_exact_score_does_not_hide_higher_near_or_far_correct_score(monkeypatch):
    m = _module(monkeypatch)
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 9.2, 10], [0, 0, 7, 10]])
    scores = np.array([.7, .4, .8, .9])
    classes = np.array([0, 2, 2, 2])
    targets = np.array([2])
    biou = np.array([[1., 1., .92, .7]])
    row = m.describe_fp(0, boxes, scores, classes, targets, biou, biou, {0: 1}, biou[0])
    assert row['cause'] == 'wrong_class'
    assert row['correct_exact'] == {'relation': 'lower', 'best_score': .4}
    assert row['correct_near'] == {'relation': 'higher', 'best_score': .8}
    assert row['correct_any_on_gt'] == {'relation': 'higher', 'best_score': .9}


def test_distinguishes_bad_mask_from_bad_box(monkeypatch):
    m = _module(monkeypatch)
    box = np.array([[0, 0, 10, 10]])
    scores, cls, tgt = np.array([.7]), np.array([0]), np.array([0])
    for overlap, cause in ((.6, 'valid_box_mask_below_iou'), (.4, 'box_miss_or_background')):
        row = m.describe_fp(0, box, scores, cls, tgt, np.array([[overlap]]), np.array([[.2]]), {}, np.ones(1))
        assert row['cause'] == cause


def test_wrong_class_score_accounting_excludes_ambiguous_objects(monkeypatch):
    m = _module(monkeypatch)
    row = {'cause': 'wrong_class', 'source_class': 2, 'source_mask_iou': .5,
           'correct_exact': {'relation': 'not_emitted'}, 'correct_near': {'relation': 'tie'},
           'correct_any_on_gt': {'relation': 'higher'}}
    result = m.overview({'x': [{**row, 'association_ambiguous': True}, {**row, 'association_ambiguous': False}]},
                        ['target', 'other', 'rival'])
    assert result['causes'] == {'wrong_class': 2}
    assert result['wrong_class_by_gt']['rival']['clear_gt'] == 1
    assert result['wrong_class_clear_score_relations']['correct_exact']['not_emitted'] == 1
    assert result['wrong_class_clear_score_relations']['correct_near']['tie'] == 1


def test_margins_use_max_exact_box_score_and_do_not_impute_absent_rival(monkeypatch):
    m = _module(monkeypatch)
    boxes = np.array([[0, 0, 100, 100]] * 3 + [[0, 0, 100, 99]])
    scores = np.array([.75, .25, .50, .99])
    classes = np.array([0, 2, 2, 1])
    assert m.exact_rival_margins(0, boxes, scores, classes) == {
        'bertutul': {'score': .50, 'margin': .25}, 'berlubang_satu': {'score': None, 'margin': None}}


def test_margin_concordance_reports_ties_overlap_and_same_subset_control(monkeypatch):
    m = _module(monkeypatch)
    tp = [{'score': .75, 'margin': .25}, {'score': .99, 'margin': None}, {'score': .5, 'margin': .5}]
    fp = [{'score': .625, 'margin': .25}, {'score': .625, 'margin': .75}]
    report = m.margin_comparison(tp, fp, lambda r: r['margin'])
    assert report['tp']['n'] == 2 and report['tp']['missing'] == 1
    assert report['observed_ranges_overlap'] is True
    assert report['all_observed_tp_above_all_fp'] is False
    assert report['concordance_tp_higher'] == .375
    assert report['same_subset_target_score_concordance'] == .5
