import sys
from pathlib import Path

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import auliya_rgb_color_rescue_audit as audit


def test_dedup_skips_high_and_queued_neighbors_and_backfills():
    high=np.array([[0,0,20,20]],float)
    low=np.array([[1,1,20,20],[40,40,60,60],[40,41,61,60],[90,90,100,100]],float)
    assert audit.dedup_queue(low,[0,1,2,3],high,budget=2)==[1,3]
    assert audit.dedup_queue(low,[],high)==[]


def test_append_preserves_baseline_and_accounts_for_all_three_fp_types():
    gt=np.array([[0,0,10,10],[20,20,30,30],[50,50,60,60]],float)
    cls=np.array([7,7,12]); high=gt[[0,2]]
    added=np.vstack([gt[[0,1,2]],np.array([[80,80,90,90]])])
    stats,recovered=audit.append_stats(gt,cls,high,np.array([7,7]),added)
    assert recovered==[1] and stats['baseline_tp']==stats['baseline_fp']==1
    assert stats['added_tp']==1 and stats['added_fp']==3
    assert all(stats[k]==1 for k in ('added_fp_duplicate_target','added_fp_other_class','added_fp_no_match'))
    empty,_=audit.append_stats(gt,cls,high,np.array([7,7]),np.zeros((0,4)))
    assert empty['added_tp']==empty['added_fp']==0


def test_query_group_is_not_used_as_colour_reference():
    y=np.repeat(audit.SELECTED,3); groups=np.arange(len(y))
    x=np.array([[float(i)] for i in y]); q=np.array([float(audit.FOCUS)])
    d=audit.class_distances(q,x,y,groups,set())
    assert min(d,key=d.get)==audit.FOCUS
    assert audit.class_distances(q,x,y,groups,{0}) is None
    assert audit.class_distances(np.array([np.nan]),x,y,groups,set()) is None


def test_capture_returns_nan_when_crop_has_no_valid_local_background():
    rgb=np.full((24,24,3),128,np.uint8)
    mask=np.ones((24,24),bool)
    raw,relative=audit.candidate_desc(rgb,mask,np.zeros_like(mask),np.array([0,0,24,24]),(0,0,24,24))
    assert np.isfinite(raw).all() and np.isnan(relative).all()
