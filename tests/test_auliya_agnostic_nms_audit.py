import importlib.util
from pathlib import Path
import sys

import pandas as pd
import torch
from ultralytics.nn.modules.head import Detect


def load():
    repo_root = Path(__file__).resolve().parents[1]
    for folder in (repo_root / "src", repo_root / "tools"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    path = repo_root / "tools/auliya_agnostic_nms_audit.py"
    spec = importlib.util.spec_from_file_location("agnostic_nms_audit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_apply_class_agnostic_box_nms_suppresses_overlapping_rival_classes():
    m = load()
    pred = {
        "bboxes": torch.tensor(
            [
                [10.0, 10.0, 50.0, 50.0],
                [11.0, 11.0, 51.0, 51.0],
                [100.0, 100.0, 140.0, 140.0],
            ]
        ),
        "conf": torch.tensor([0.85, 0.42, 0.30]),
        "cls": torch.tensor([3.0, 4.0, 1.0]),
        "masks": torch.ones((3, 16, 16)),
    }
    filtered, sup_all, sup_025 = m.apply_class_agnostic_box_nms(pred, iou_threshold=0.70)
    assert sup_all == 1
    assert sup_025 == 1
    assert filtered["cls"].tolist() == [3.0, 1.0]
    assert torch.allclose(filtered["conf"], torch.tensor([0.85, 0.30]))
    assert filtered["masks"].shape[0] == 2


def test_apply_class_agnostic_box_nms_counts_low_conf_separately_and_handles_single():
    m = load()
    pred = {
        "bboxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [10.0, 10.0, 50.0, 50.0]]),
        "conf": torch.tensor([0.60, 0.12]),
        "cls": torch.tensor([5.0, 6.0]),
        "masks": torch.ones((2, 8, 8)),
    }
    filtered, sup_all, sup_025 = m.apply_class_agnostic_box_nms(pred, iou_threshold=0.50)
    assert sup_all == 1
    assert sup_025 == 0
    assert filtered["cls"].tolist() == [5.0]

    empty_pred = {
        "bboxes": torch.zeros((0, 4)),
        "conf": torch.zeros((0,)),
        "cls": torch.zeros((0,)),
        "masks": torch.zeros((0, 8, 8)),
    }
    kept, sup_e, sup_e025 = m.apply_class_agnostic_box_nms(empty_pred, iou_threshold=0.50)
    assert sup_e == 0 and sup_e025 == 0 and kept["bboxes"].shape[0] == 0


def test_detect_get_topk_index_agnostic_nms_emits_one_class_per_anchor():
    head = Detect(nc=4, ch=(8, 16, 32))
    scores = torch.tensor([[[0.90, 0.80, 0.05, 0.01], [0.10, 0.70, 0.02, 0.01]]])

    head.agnostic_nms = False
    _, _, idx_default = head.get_topk_index(scores, max_det=2)
    assert idx_default.reshape(-1).tolist() == [0, 0]

    head.agnostic_nms = True
    top_scores, top_labels, idx_agnostic = head.get_topk_index(scores, max_det=2)
    assert idx_agnostic.reshape(-1).tolist() == [0, 1]
    assert top_labels.reshape(-1).tolist() == [0, 1]
    assert torch.allclose(top_scores.reshape(-1), torch.tensor([0.90, 0.70]))


def test_summarize_transitions_counts_primary_and_local_rescue_damage():
    m = load()
    base = pd.DataFrame(
        [
            {"image": "a.jpg", "gt_index": 0, "class_id": 0, "primary18": True, "correct_class": False, "matched": True},
            {"image": "a.jpg", "gt_index": 1, "class_id": 3, "primary18": True, "correct_class": True, "matched": True},
            {"image": "b.jpg", "gt_index": 0, "class_id": 18, "primary18": False, "correct_class": False, "matched": True},
        ]
    )
    cand = pd.DataFrame(
        [
            {"image": "a.jpg", "gt_index": 0, "class_id": 0, "primary18": True, "correct_class": True, "matched": True},
            {"image": "a.jpg", "gt_index": 1, "class_id": 3, "primary18": True, "correct_class": False, "matched": True},
            {"image": "b.jpg", "gt_index": 0, "class_id": 18, "primary18": False, "correct_class": True, "matched": True},
        ]
    )
    t = m.summarize_transitions(base, cand)
    assert t["local_defect"] == {"both_correct": 0, "both_wrong": 0, "rescue": 1, "damage": 0}
    assert t["primary18"] == {"both_correct": 0, "both_wrong": 0, "rescue": 1, "damage": 1}
    assert t["all_376"] == {"both_correct": 0, "both_wrong": 0, "rescue": 2, "damage": 1}
