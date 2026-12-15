import importlib
from pathlib import Path

import numpy as np


def _filter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_hole_rival_filter')


def test_rule_suppresses_only_target_and_only_when_configured_rival_wins(monkeypatch):
    m=_filter(monkeypatch)
    boxes=np.tile([1,2,10,11],(6,1))
    scores=np.array([.40,.71,.90,.70,.60,.70])
    cls=np.array([0,0,1,2,8,0])
    keep, removed=m.select(boxes,scores,cls)
    assert keep.tolist()==[False,True,True,True,True,True]
    assert removed=={0:3}  # the score tie at .70 is retained


def test_stronger_prediction_at_a_nearly_identical_box_is_not_enough(monkeypatch):
    m=_filter(monkeypatch)
    boxes=np.array([[0,0,15,15.],[0,0,15,15.001],[0,0,15,15.]])
    keep, removed=m.select(boxes,np.array([.2,.9,.95]),np.array([0,8,5]))
    assert keep.all() and not removed


def test_prefilter_cannot_exclude_a_scene_with_a_real_suppression(monkeypatch):
    m=_filter(monkeypatch)
    assert m.potential({'pred_cls':[0,8,1],'conf':[.15,.16,.75]})
    assert not m.potential({'pred_cls':[0,8,1],'conf':[.16,.16,.75]})
    assert not m.potential({'pred_cls':[0,1],'conf':[.15,.75]})


def test_single_rival_rules_overlap_but_combined_removes_each_candidate_once(monkeypatch):
    m=_filter(monkeypatch)
    boxes=np.array([[0,0,5,5]]*3+[[0,0,6,6]]*3)
    scores=np.array([.30,.90,.80,.40,.39,.50])
    classes=np.array([0,2,8,0,2,8])
    results={k:m.select(boxes,scores,classes,rivals)[1] for k,rivals in m.HAAR_RULES.items()}
    assert results=={'combined':{0:1,3:5},'bertutul_only':{0:1},'berkulit_tanduk_only':{0:2,3:5}}
    assert set(results['combined'])==set(results['bertutul_only']) | set(results['berkulit_tanduk_only'])


def test_removed_native_tp_is_counted_even_when_a_survivor_takes_its_match(monkeypatch):
    m=_filter(monkeypatch)

    def endpoint(tp,fp):
        counts={str(t):{'tp':tp,'fp':fp} for t in m.SCORES}
        return {0:{kind:{'at_iou_50':counts} for kind in ('box','mask')}}

    summary={'baseline':endpoint(2,4),'filtered':endpoint(2,3)}
    traces={'a':[{'score_target':.30,'was_mask_tp50':True,'was_box_tp50':True}]}
    assert m.removal_counts(summary,traces)['mask']['0.25']=={
        'removed_native':{'tp':1,'fp':0},'net_reduction_after_rematch':{'tp':0,'fp':1}}
