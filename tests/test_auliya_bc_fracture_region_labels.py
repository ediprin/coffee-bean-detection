import importlib
from pathlib import Path

import numpy as np
import pytest


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    return importlib.import_module('auliya_bc_fracture_region_labels')


def test_face_annotations_must_be_nonempty_normalized_polygons(monkeypatch):
    m=_module(monkeypatch)
    p=m.validate_mark(dict(kind='exposed_face',xy=[[.25,.25],[.75,.25],[.5,.75]],note='Exposed face.'))
    mask=m.region_mask(p,(100,80))
    assert mask[40,40] and not mask[0,0]
    with pytest.raises(RuntimeError,match='Wrong geometry'):
        m.validate_mark(dict(kind='not_visible',xy=[[.3,.5]],note='No break.'))


def test_single_hot_pixel_outside_face_is_not_credited_by_face_coverage(monkeypatch):
    m=_module(monkeypatch)
    mask=np.zeros((12,12),bool)
    mask[3:7,3:7]=True
    metrics=m.window_metrics({'X':dict(window=[4,2,10,6],metrics={'haar_detail':.9}),
                              'Y':dict(window=[3,3,7,7],metrics={'haar_detail':.4})},mask,'haar_detail')
    assert metrics['peak_center_in_face']==0.
    assert metrics['mean_fraction_face_covered']==9/16


def test_extension_excludes_pilot_families_and_registered_aliases(monkeypatch):
    m = _module(monkeypatch)
    rows = [
        dict(family=f'F{i:02d}', object_id=f'obj-{i}', blind_id=f'P{i:02d}')
        for i in range(22)
    ]
    pilot = {'rows': [{'family': 'F00'}, {'family': 'F01'}]}
    matched = {'rows': [{'consolidated_families': ['F00', 'F02']}]}
    chosen = m.expanded_rows({'rows': rows}, pilot, matched)
    assert {r['family'] for r in chosen} == {f'F{i:02d}' for i in range(3, 22)}
    assert [r['blind_id'] for r in chosen] == [f'U{i:02d}' for i in range(1, 20)]
    assert all(r['old_id'] == r['family'].replace('F', 'P', 1) for r in chosen)
