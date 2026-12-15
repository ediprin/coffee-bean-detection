import importlib
from pathlib import Path

import numpy as np


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    return importlib.import_module('auliya_bc_fracture_edge_probe')


def test_contour_points_treat_winding_consistently_and_haar_ignores_exterior(monkeypatch):
    m = _module(monkeypatch)
    poly = np.array([[24,24],[168,24],[168,168],[24,168]],dtype=float)
    bright = np.full((192,192,3),255,np.uint8)
    bright[24:169,24:169] = 70
    uniform = np.full_like(bright,70)
    for p in (poly,poly[::-1]):
        points,cues = m.score_edge(bright,p)
        points0,cues0 = m.score_edge(uniform,p)
        # Some corner-adjacent probes lack a complete interior footprint.
        assert .85*m.N<len(points)<=m.N
        assert np.array_equal(points,points0)
        assert np.max(cues['haar'])<1e-6
        assert np.max(cues['joint'])<1e-6
        assert np.allclose(cues['contour'],cues0['contour'])
        assert np.max(cues['contour'])>.4


def test_localization_gives_fractional_credit_for_ties(monkeypatch):
    m = _module(monkeypatch)
    row = {'broken':'yes','broken_zone':'TL'}
    points = np.array([[.1,.1],[.9,.1],[.9,.9]])
    v = m.per_view(row,points,{'haar':np.array([1.,1.,0.])})
    assert v['uniform_zone_hit']==1/3
    assert v['metrics']['haar']['hit']==.5 and v['metrics']['haar']['ties']==2


def test_family_averaging_prevents_views_counting_as_independent(monkeypatch):
    m = _module(monkeypatch)

    def view(f,state,idx,peak,hit):
        return dict(family=f,group='C',broken=state,id=idx,eligible_edge_points=6,uniform_zone_hit=.25,
                    metrics={k:{'peak':peak,'hit':hit} for k in m.METHODS})

    rows = [view('F1','yes','a',.9,1),view('F1','yes','b',.1,0),view('F2','yes','c',.6,0),
            view('F3','no','d',.55,None),view('F4','uncertain','e',1.,None)]
    s=m.summarize(m.grouped_views(rows))
    assert s['visible']==2 and s['not_visible']==1 and s['exclusions']=={'uncertain':1}
    assert s['metrics']['joint']['mean_peak_zone_hit']==.25
    assert s['metrics']['joint']['visible_vs_not_visible_concordance']==.5
