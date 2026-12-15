import importlib
from pathlib import Path

import numpy as np


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_fracture_depth_match')


def test_border_depth_and_overlapping_windows_count_each_pixel_once(monkeypatch):
    m = load(monkeypatch)
    mask = np.ones((5, 5), dtype=bool)
    assert m.mask_depth(mask)[0, 0] == 1
    assert m.mask_depth(mask)[2, 2] == 3
    windows = [{'window': [-2, 0, 3, 3]}, {'window': [1, 1, 4, 4]}]
    pixels = m.unique_support(windows, [0, 1], mask)
    assert len(pixels) == len(set(pixels)) == 14


def test_depth_matching_eliminates_signal_created_only_by_depth_mix(monkeypatch):
    m = load(monkeypatch)
    depth = np.r_[np.ones(40), np.full(160, 4), np.ones(160), np.full(40, 4)]
    haar = depth.astype(float)
    ab = np.zeros((400, 2))
    args = (np.arange(200), np.arange(200, 400), depth, haar, ab, 'F001:rim')
    got = m.matched_comparison(*args)
    assert got == m.matched_comparison(*args)
    assert got['unique_pixels']['matched_per_line'] == 80
    assert got['metrics']['haar_detail']['raw_delta'] == 3.
    assert got['metrics']['haar_detail']['matched_delta'] == 0.
    assert [(r['depth_pixels'], r['matched']) for r in got['bins']] == [(1, 40), (4, 40)]
