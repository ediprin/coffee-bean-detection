import importlib
from pathlib import Path

import numpy as np
import torch


def _audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_hole_fp_sources')


def test_exact_box_selection_is_score_first_and_does_not_merge_near_boxes(monkeypatch):
    m=_audit(monkeypatch)
    boxes=np.array([[0,0,20,20],[0,0,20,20],[0,0,19.9,20],[0,0,20,20]])
    assert m.exact_box_keep(boxes,np.array([.2,.75,.25,.75])).tolist()==[1,2]


def test_ground_truth_source_and_alternatives_are_separate(monkeypatch):
    m=_audit(monkeypatch)
    pred={'cls':torch.tensor([0,5,1,2.]),'conf':torch.tensor([.3,.75,.42,.7]),
          'bboxes':torch.tensor([[0,0,20,20],[0,0,20,20],[40,40,60,60],[23,1,44,20.]])}
    gt={'cls':torch.tensor([5,2.]),'bboxes':torch.tensor([[0,0,20,20],[23,1,44,20.]])}
    clear, background=m.attribution_rows(pred,gt,np.array([False,True,False,True]))
    assert clear['source']==5 and clear['correct_same_box_higher'] and clear['correct_near_box_higher']
    assert background['source'] is None and not background['correct_near_box_higher']


def test_sparse_selection_preserves_canvas_and_remaps_targets(monkeypatch):
    m=_audit(monkeypatch)
    batch={'im_file':('a.jpg','b.jpg','c.jpg'),'batch_idx':torch.tensor([0.,0.,1.,2.]),
           'img':torch.zeros((3,3,16,24)),'masks':torch.zeros((3,4,6)),
           'cls':torch.tensor([[4],[5],[6],[7]]),'bboxes':torch.zeros((4,4))}
    out=m.select_batch(batch,[0,2])
    assert out['im_file']==['a.jpg','c.jpg'] and tuple(out['img'].shape)==(2,3,16,24)
    assert out['batch_idx'].tolist()==[0,0,1] and out['cls'].flatten().tolist()==[4,5,7]
