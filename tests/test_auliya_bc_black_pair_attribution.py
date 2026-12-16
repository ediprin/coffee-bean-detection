import importlib
from pathlib import Path

import numpy as np
import pytest


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_black_pair_attribution')


@pytest.mark.parametrize('treatment,effect', [
    ((.4, .3, .1), 'tp_scores'),
    ((.2, .15, .1), 'rival_fp_scores'),
])
def test_attribution_identifies_which_streams_scores_change(monkeypatch, treatment, effect):
    m = load(monkeypatch)
    b = tuple(np.array([v]) for v in (.2, .3, .1))
    a = tuple(np.array([v]) for v in treatment)
    def native(x):
        return m.ap_stream(x[0], np.concatenate(x[1:]), 1)
    out = m.attribute([b] * 10, [a] * 10, [native(b)] * 10, [native(a)] * 10, 1)
    assert out['ap_delta_pp'] > 0
    assert out['components_pp'][effect] == pytest.approx(out['ap_delta_pp'])
    assert all(v == pytest.approx(0) for k, v in out['components_pp'].items() if k != effect)


def test_rival_source_requires_other_class_overlap_not_a_duplicate(monkeypatch):
    m = load(monkeypatch)
    r = importlib.import_module('auliya_bc_black_pair_source_replay')
    s = dict(target_cls=[5, 6], pred_cls=[5, 5], tp_mask=[[0] * 10, [0] * 10])
    box = np.asarray([[.59, .1], [.83, .83]])
    mask = np.asarray([[.55, .1], [.83, .83]])
    assert r.source_rows(s, box, mask) == [1]
