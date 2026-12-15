import importlib
from pathlib import Path

import numpy as np


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    return importlib.import_module('auliya_bc_fracture_native_patches')


def test_equal_size_native_windows_never_change_size_at_border(monkeypatch):
    m=_module(monkeypatch)
    a,b=m.cell_window('A1',(100,200)),m.cell_window('F5',(100,200))
    assert a[2]-a[0]==b[2]-b[0]==40
    assert a[3]-a[1]==b[3]-b[1]==40
    assert not m.positive_overlap(a,b)


def test_exterior_discontinuity_does_not_inflate_inside_mask_detail(monkeypatch):
    m=_module(monkeypatch)
    rgb=np.full((100,100,3),255,np.uint8)
    rgb[10:90,10:90]=70
    mask=np.zeros((100,100),np.uint8)
    mask[10:90,10:90]=1
    planes=m.feature_planes(rgb,mask)
    p=m.patch_values((10,20,30,40),planes)
    assert p is not None and 0<p['eligible_fraction']<1.
    assert p['haar_detail']<1e-7 and p['lab_chroma_spread']<1e-7


def test_multiple_controls_are_aggregated_into_one_family_vote(monkeypatch):
    m=_module(monkeypatch)
    def pair(d):
        return dict(status='paired',deltas={k:d for k in m.FEATURES})
    rows=[dict(group='C',pairs=dict(intact_edge=pair(2),seam=pair(1),shadow=pair(-5))),
          dict(group='C',pairs=dict(intact_edge=pair(-1),seam={'status':'not_marked'},shadow={'status':'not_marked'}))]
    s=m.summary(rows)['C']
    assert s['controls']['seam']['metrics']['haar_detail']['wins']==1
    assert s['median_control_per_family']['haar_detail']==dict(families=2,wins=1,ties=0,losses=1)
