import importlib
from pathlib import Path

import numpy as np
import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_black_broken_same_box')


def test_uses_the_fp_anchor_not_a_higher_scoring_neighbor(monkeypatch):
    m = module(monkeypatch)
    scores = np.zeros((3, 21))
    scores[0, [5, 6]] = [.38, .12]
    scores[1, 6] = .91
    scores[2, 6] = .8
    boxes = np.asarray([[0, 0, 10, 10], [0, 0, 10, 10], [1, 1, 11, 11]])
    got = m.anchor_scores(2, boxes, scores, np.asarray([1, 2, 0, 0]), np.asarray([6, 6, 5, 6]),
                          np.asarray([0, 1, 2, 3]))
    assert got['black_broken_score'] == .12
    assert got['broken_minus_black'] == pytest.approx(-.26)
    assert got['rival_rows_same_anchor'] == [3]
    assert got['rival_rows_exact_box'] == [0, 3]


def test_same_anchor_rival_can_win_while_black_is_a_secondary_prediction(monkeypatch):
    m = module(monkeypatch)
    scores = np.zeros((1, 21))
    scores[0, [5, 6, 7]] = [.51, .76, .81]
    got = m.anchor_scores(2, np.zeros((1, 4)), scores, np.zeros(3, int), np.asarray([7, 6, 5]), np.arange(3))
    assert got['relation'] == 'black_broken_higher'
    assert got['black_rank'] == 3 and got['black_broken_rank'] == 2
    assert got['top_class'] == 7
