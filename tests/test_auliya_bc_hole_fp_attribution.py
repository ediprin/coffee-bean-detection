import importlib
from pathlib import Path

import numpy as np


def _analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_hole_fp_audit')


def _counterfactual(m, old, new, support=3):
    a = m.ap_stream(*old, support)
    b = m.ap_stream(*new, support)
    return m.hybrid([old]*10, [new]*10, support, [a]*10, [b]*10)


def test_attribution_isolates_true_positive_score_ordering(monkeypatch):
    m = _analysis(monkeypatch)
    fp = np.array([.9,.5,.4])
    result = _counterfactual(m, (np.array([.7,.6]),fp), (np.array([.96,.95]),fp))
    assert result['delta_ap_pp']>0
    parts = result['four_parts_pp']
    np.testing.assert_allclose([parts['tp_count'],parts['fp_count'],parts['fp_scores']],0,atol=1e-10)
    np.testing.assert_allclose(parts['tp_scores'], result['delta_ap_pp'])


def test_attribution_isolates_false_positive_count(monkeypatch):
    m = _analysis(monkeypatch)
    tp = np.array([.7,.6])
    result = _counterfactual(m, (tp,np.repeat(.9,4)), (tp,np.repeat(.9,2)))
    assert result['delta_ap_pp']>0
    parts = result['four_parts_pp']
    np.testing.assert_allclose([parts['tp_count'],parts['tp_scores'],parts['fp_scores']],0,atol=1e-10)
    np.testing.assert_allclose(parts['fp_count'], result['delta_ap_pp'])


def test_attribution_flags_missing_score_distribution(monkeypatch):
    m = _analysis(monkeypatch)
    fp = np.array([.93,.39])
    result = _counterfactual(m, (np.empty(0),fp), (np.array([.72,.66]),fp))
    assert result['empty_distribution_fallbacks']>0
    np.testing.assert_allclose(sum(result['four_parts_pp'].values()),result['delta_ap_pp'])
