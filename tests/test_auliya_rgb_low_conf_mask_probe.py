import sys
from pathlib import Path

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import auliya_rgb_low_conf_mask_probe as audit


def test_queue_preserves_high_boxes_and_ignores_duplicate_class_scores():
    boxes = np.array([[0,0,10,10],[40,40,50,50],[40,40,50,50],[80,80,90,90]],float)
    assert audit.unique_low_boxes(boxes,np.array([.20,.10,.24,.0005]),boxes[:1]) == [2]


def test_queue_distinguishes_new_matches_from_duplicates_and_background():
    truth = np.array([[0,0,10,10],[20,20,30,30]],float)
    pred = np.array([[1,0,10,10],[20,20,30,30],[40,40,50,50]],float)
    base = {0:(0,1.)}
    matches, counts = audit.assess_queue(truth,pred,base,[0,1,2])
    assert matches == {1:(1,1.)}
    assert counts == {'added_candidates':3,'new_geometric_matches':1,'duplicate_or_competing':1,'no_gt_overlap_at_iou50':1}
    assert audit.assess_queue(truth,pred,base,[])[1]['added_candidates'] == 0
    assert audit.assess_queue(truth,pred,{0:(0,1.),1:(1,1.)},[0])[1]['duplicate_or_competing'] == 1


def test_mask_quality_requires_interior_and_local_background():
    gt = np.zeros((40,40),bool)
    gt[10:30,10:30] = True
    bounds = (0,0,40,40)
    box = np.array([10,10,30,30])
    empty = np.zeros_like(gt)
    assert audit.mask_info(gt,gt,empty,bounds,box,box) == (True,1.)
    assert audit.mask_info(empty,gt,empty,bounds,box,box) == (False,0.)
