import importlib
from pathlib import Path

import numpy as np


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_fracture_unmarked_transfer')


def test_tied_maxima_share_credit_at_native_pixel_radius(monkeypatch):
    m = module(monkeypatch)
    row = dict(blind_id='E01', group='B', cls=6, family='F001')
    # Height is 50, width is 200; the 20-pixel tolerance reaches the
    # first point (15 pixels vertically) but not the second (40 horizontally).
    points = np.asarray([[.5, .8], [.7, .5]])
    signals = {k: np.asarray([1., 1.]) for k in m.METHODS}
    got = m.score_record(row, (50, 200), points, signals, dict(state='yes', xy=[.5, .5]))
    assert got['reachable']
    assert got['uniform_hit'] == .5
    assert got['metrics']['haar']['hit'] == .5


def test_unreachable_positive_stays_in_localization_denominator(monkeypatch):
    m = module(monkeypatch)
    row = dict(blind_id='E02', group='C', cls=11, family='F002')
    signals = {k: np.empty(0) for k in m.METHODS}
    got = m.score_record(row, (100, 100), np.empty((0, 2)), signals, dict(state='yes', xy=[.5, .5]))
    got['variation'] = 'V5'
    summary = m.summary([got])['pooled']
    assert summary['states'] == {'yes': 1}
    assert summary['positive_with_reachable_target'] == 0
    assert summary['metrics']['joint']['peak_hit'] == 0.
    assert summary['metrics']['joint']['same_stratum_concordance'] is None
