import importlib
from pathlib import Path

import numpy as np
import pytest


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_haar_hole_visual')


def test_inverts_rectangular_canvas_with_separate_width_and_height_scales(monkeypatch):
    m = _module(monkeypatch)
    assert np.array_equal(m.original_box(np.array([12,29,32,49]),((.5,.25),(7,9))),[20,40,100,80])
    frame = np.arange(60).reshape(4,5,3)
    assert np.array_equal(m.crop(frame,np.array([-1.5,.25,2.1,3.])),frame[:3,:3])


def test_panel_ids_stable_when_input_order_changes(monkeypatch):
    m = _module(monkeypatch)
    cohort = [{'image':'c1','index':1}, {'image':'c1','index':2}, {'image':'c2','index':1}]
    assert m.panel_key(cohort)==m.panel_key(cohort[::-1])
    assert [r['id'] for r in m.panel_key(cohort)]==['V01','V02','V03']


def test_review_checks_identity_and_ranks_fp_without_changing_any_cutoff(monkeypatch):
    m = _module(monkeypatch)
    cases = []
    for name,n in [('bertutul',14),('berlubang_satu',7),('berlubang_lebih_dari_satu',17)]:
        for i in range(n):
            cases.append({'id':str(len(cases)), 'source':name,
                          'rival_margins':{'bertutul':{'margin':i/20},'berlubang_satu':{'margin':i/20}}})
    key = dict(protocol='auliya-bc-haar-blind-visual-key-v1',scope='C only',test_images_accessed=False,
               training_executed=False,rows=cases)
    reviews = [dict(id=r['id'],appearance='ambiguous',motif='example',notes='Visible cues are unclear.') for r in cases]
    result = m.review(key,reviews[::-1])
    assert result['group_counts']['bertutul']=={'ambiguous':14}
    assert [r['id'] for r in result['top_three_by_true_rival_margin']['bertutul']]==['13','12','11']
    with pytest.raises(RuntimeError,match='Missing or repeated'):
        m.review(key,[*reviews[:-1],reviews[0]])
