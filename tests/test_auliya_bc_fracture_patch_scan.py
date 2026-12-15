import importlib
from pathlib import Path

import numpy as np


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    return importlib.import_module('auliya_bc_fracture_patch_scan')


def test_scan_peak_does_not_change_when_evaluation_mark_changes(monkeypatch):
    m=_module(monkeypatch)
    draw={k:dict(window=w,metrics={c:x for c in m.FEATURES}) for k,w,x in (
        ('A1',(0,0,10,10),.1),('E1',(20,0,30,10),.9),('J1',(40,0,50,10),.3))}
    no=m.score_outcome(draw,None,{})
    a=m.score_outcome(draw,'A1',{})
    b=m.score_outcome(draw,'E1',{})
    assert all(k['features']['lab_chroma_spread']['peak_cells']==['E1'] for k in (no,a,b))
    assert a['features']['lab_chroma_spread']['peak_inside_marked_patch']==0
    assert b['features']['lab_chroma_spread']['peak_inside_marked_patch']==1
    assert b['features']['lab_chroma_spread']['marked_percentile']==(2.5/3)
    assert b['features']['lab_chroma_spread']['peak_nonoverlapping_marked_patch']==.3


def test_flat_texture_scans_are_not_counted_as_unique_localization(monkeypatch):
    m=_module(monkeypatch)
    rgb=np.full((100,100,3),70,np.uint8)
    mask=np.ones((100,100),np.uint8)
    draw=m.scan(rgb,mask)
    assert len(draw)>0
    a=m.score_outcome(draw,'E5',{})
    assert np.isclose(a['features']['lab_chroma_spread']['peak_inside_marked_patch'],a['uniform_hit'])
    assert m.pairwise([.5],[.5])==.5
