import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize(
    'score,iou,stage1,pairs,emitted,labels,same,expected',
    [
        ([.4, .7], [.8, .1], [0, 1], [0, 1], [True, True], [6, 6], [True, False],
         'emitted_same_box'),
        ([.4, .7], [.8, .6], [0, 1], [1], [True], [6], [False],
         'emitted_other_box'),
        ([.0005, .7], [.8, .1], [0, 1], [1], [True], [6], [False],
         'below_native_floor'),
        ([.02, .7], [.8, .1], [1], [1], [True], [6], [False],
         'filtered_anchor_topk'),
        ([.02, .7], [.8, .1], [0, 1], [0, 1], [True, True], [7, 6], [True, False],
         'filtered_class_topk'),
    ],
)
def test_separates_spatial_candidate_and_topk_dispositions(
        monkeypatch, score, iou, stage1, pairs, emitted, labels, same, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    m = importlib.import_module('auliya_bc_local_fusion_pretopk')
    args = [np.asarray(v) for v in (score, iou, stage1, pairs, emitted, labels)]
    assert m.classify(*args, 6, np.asarray(same)) == expected
