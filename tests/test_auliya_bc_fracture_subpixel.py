import importlib
from pathlib import Path

import numpy as np
import pytest


def _module(monkeypatch):
    pytest.importorskip('skimage.measure')
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    return importlib.import_module('auliya_bc_fracture_subpixel')


def test_true_logits_move_interior_zero_crossing_without_moving_box_edge(monkeypatch):
    m=_module(monkeypatch)
    field=np.full((5,7),-3.,np.float32)
    field[:,3:]=1.
    support=np.zeros_like(field,dtype=bool)
    support[1:4,1:6]=True
    midpoint,n1=m.level_contour(field,support,True)
    real,n2=m.level_contour(field,support,False)
    assert n1==n2==1
    assert midpoint[:,0].min()==3.0 and real[:,0].min()==3.25
    assert midpoint[:,0].max()==real[:,0].max()==6.0


def test_midpoint_and_logit_use_only_the_same_largest_grid_component(monkeypatch):
    m=_module(monkeypatch)
    field=np.full((9,9),-1.)
    field[6:8,6:8]=2
    field[2,2]=2
    support=np.ones_like(field,dtype=bool)
    for midpoint in (True,False):
        contour,n=m.level_contour(field,support,midpoint)
        assert n==2
        assert contour.min()>5
    assert m.level_contour(-np.ones_like(field),support,False) is None


def test_native_mapping_inverse_rectangular_letterbox(tmp_path,monkeypatch):
    m=_module(monkeypatch)
    gt=dict(ori_shape=(10,20),imgsz=(16,20),ratio_pad=((1.,1.),(0,3)))
    x=m.native_outline(np.array([[2.,1.],[3.,2.]]),(4,5),gt)
    assert np.array_equal(x,np.array([[8.,1.],[12.,5.]]))
