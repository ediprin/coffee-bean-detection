import importlib.util
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location(
    'rgb_mask_probe', Path(__file__).resolve().parents[1] / 'tools/auliya_rgb_mask_probe_cell.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_box_matching_is_one_to_one_and_accepts_no_predictions():
    truth = np.array([[0, 0, 5, 5], [10, 10, 15, 15]], dtype=float)
    assert probe.match_boxes(truth, np.empty((0, 4))) == {}
    assert probe.match_boxes(truth, truth[[0, 0, 1]]) == {0: (0, 1.), 1: (2, 1.)}


def test_letterbox_mask_color_is_finite_and_exposure_relative_is_stable():
    image = np.full((80, 40, 3), 180, dtype='uint8')
    image[20:60, 10:30] = (94, 87, 77)
    tile, [pts], (x0, y0, x1, y1) = probe.make_sample(image, [np.array([[.25, .25], [.75, .75]])])
    assert (x0, y0, x1, y1) == (160, 0, 480, 640)
    assert pts.tolist() == [[240, 160], [400, 480]]
    sub = tile[151:489, 231:409]
    mask = np.zeros(sub.shape[:2], dtype=bool)
    mask[9:-9, 9:-9] = True
    a = probe.describe(sub, mask, np.zeros_like(mask), 'clean')
    b = probe.describe(sub, mask, np.zeros_like(mask), 'exposure_065')
    assert np.isfinite(a[1]).all() and np.max(np.abs(a[1]-b[1])) < .08
    assert np.max(np.abs(a[0]-b[0])) > 2


def test_paired_audit_reports_missing_masks_as_errors_on_full_denominator(monkeypatch):
    monkeypatch.setattr(probe, 'RIVALS', (6,))
    rows = []
    for c in (6, 7):
        for i in range(4):
            v = np.ones(2) * c
            rows.append({'class_id': c, 'descriptors': {(k, s, f):
                        np.full(2, np.nan) if c==7 and i==0 and k!='gt' else v.copy()
                        for k in probe.KINDS for s in probe.LIGHTS for f in probe.FEATURES}})
    _, out, usable = probe.evaluate(rows, list(map(str, range(21))), range(len(rows)))
    assert usable.sum() == 7
    assert out['gt_paired']['relative']['clean'] == out['pred_paired']['relative']['clean'] == 1.
    assert out['pred_all_missing_incorrect']['relative']['clean'] == .875
