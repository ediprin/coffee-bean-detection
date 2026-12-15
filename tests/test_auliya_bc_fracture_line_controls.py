import importlib
from pathlib import Path


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_fracture_line_controls')


def test_trace_centers_follow_native_pixel_arc_length(monkeypatch):
    m = module(monkeypatch)
    windows = m.trace_windows([[0, 0], [1, 0], [1, 1]], (100, 200))
    assert windows[:3] == [(10, -20, 50, 20), (70, -20, 110, 20), (130, -20, 170, 20)]
    assert windows[3:] == [(180, -10, 220, 30), (180, 50, 220, 90)]


def test_same_pixels_cannot_support_competing_traces(monkeypatch):
    m = module(monkeypatch)
    values = dict(haar_detail=4., lab_chroma_spread=3., eligible_fraction=.5)
    fracture = [dict(window=(i, 0, i + 6, 6), metrics=values) for i in range(5)]
    far = [dict(window=(i, 10, i + 6, 16), metrics=values) for i in range(5)]
    assert m.compare(fracture, fracture)['status'] == 'overlapping_neighborhoods'
    assert m.compare(fracture, far[:2])['status'] == 'insufficient_inside_mask'
    assert m.compare(fracture, [])['status'] == 'control_not_marked'
    assert m.compare(fracture, far)['metrics']['haar_detail']['delta'] == 0
