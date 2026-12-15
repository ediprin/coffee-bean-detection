import importlib
from pathlib import Path

import numpy as np


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'tools'))
    return importlib.import_module('auliya_bc_fracture_mask_transfer')


def test_native_binary_mask_removes_padding_without_thresholding_again(monkeypatch):
    m=_module(monkeypatch)
    mask=np.zeros((4,4),np.uint8)
    mask[1:3,1:3]=1
    actual=m.to_native_mask(mask,(8,8),(4,8),((1.,1.),(0,2)))
    expected=np.zeros((4,8),np.uint8)
    expected[:,2:6]=1
    assert np.array_equal(actual,expected)


def test_zone_coordinates_outside_original_crop_are_not_credited(monkeypatch):
    m=_module(monkeypatch)
    r=m.per_view({'broken':'yes','broken_zone':'TL'},np.array([[-.1,.1],[.1,.1]]),{'haar':np.array([1.,.2])})
    assert r['metrics']['haar']['top_zone']=='outside'
    assert r['metrics']['haar']['hit']==0 and r['uniform_zone_hit']==.5


def test_mask_coverage_requires_all_reviewed_views_for_each_family(monkeypatch):
    m=_module(monkeypatch)

    def row(f,idx,status):
        view=dict(family=f,group='B',id=idx,broken='yes',eligible_edge_points=10,uniform_zone_hit=.3,
                  metrics={k:{'peak':.5,'hit':1.} for k in m.METHODS})
        return dict(family=f,id=idx,status=status,supports={'oracle':view,'predicted':view})

    original=[dict(family=f,group='B',state='yes',eligible=True) for f in ('F1','F2')]
    s=m.compare([row('F1','1','usable'),row('F1','2','no_high_conf_box_match'),row('F2','3','usable')],original)
    assert s['B']['candidates']=={'yes':2} and s['B']['paired_states']=={'yes':1} and s['B']['missed_states']=={'yes':1}
    assert s['B']['paired']['predicted']['metrics']['contour']['mean_peak_zone_hit']==1


def test_three_supports_are_measured_and_grid_only_preserves_identical_binary_shape(monkeypatch):
    m=_module(monkeypatch)
    frame=np.full((128,128,3),80,np.uint8)
    mask=np.zeros((128,128),np.uint8)
    mask[20:108,20:108]=1
    truth=np.array([[20,20],[107,20],[107,107],[20,107]],dtype=float)
    row={'bounds':[20,20,108,108],'broken':'yes','broken_zone':'TL'}
    out,n=m.measure_supports(frame,row,truth,mask,mask.copy())
    assert n==1 and set(out)=={'oracle','grid_oracle','predicted'}
    assert out['grid_oracle']==out['predicted']


def test_grid_decomposition_uses_only_complete_families(monkeypatch):
    m=_module(monkeypatch)

    def row(family,state,peaks):
        r=dict(family=family,group='C',state=state,grid_shape=[160,160])
        r['grid_controlled_supports']={k:dict(family=family,group='C',broken=state,id=family,eligible_edge_points=100,
            uniform_zone_hit=.25,metrics={cue:dict(peak=v,hit=float(v>.4) if state=='yes' else None) for cue in m.METHODS})
            for k,v in zip(('oracle','grid_oracle','predicted'),peaks,strict=True)}
        return r

    s=m.compare_grid([row('F1','yes',(.6,.4,.5)),row('F2','no',(.3,.5,.6)),
                      dict(family='F3',group='C',grid_controlled_supports=None)])['C']
    assert s['families']==3 and s['complete']==2
    assert s['delta_pp']['grid_oracle_minus_oracle']['contour']['visible_vs_not_visible_concordance']==-100
    assert s['delta_pp']['predicted_minus_grid_oracle']['contour']['visible_vs_not_visible_concordance']==0
    assert s['right_angle_peaks']['predicted']['yes']['near_right_angle_peak']==1
