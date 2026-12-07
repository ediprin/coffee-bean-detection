from collections import Counter
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from ultralytics import YOLO

from coffee_detector.auliya_frequency_model import FrequencySegmentationModel
from coffee_detector.auliya_shape_coeff import ShapeCoeffModel


spec = importlib.util.spec_from_file_location(
    'flow_audit', Path(__file__).resolve().parents[1] / 'tools/auliya_shape_prediction_flow_cell.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize(('iou', 'prob', 'native', 'final', 'state', 'expected'), [
    (.40, .30, False, False, 'miss', 'no_raw_geometry'),
    (.70, .20, False, False, 'wrong', 'raw_geometry_but_target_score_below_threshold'),
    (.70, .30, False, False, 'wrong', 'raw_target_score_pass_but_native_topk_dropped'),
    (.70, .30, True, False, 'miss', 'native_target_dropped_by_final_filter'),
    (.70, .30, True, True, 'wrong', 'final_target_exists_but_one_to_one_not_correct'),
    (.70, .30, True, True, 'correct', 'final_correct'),
])
def test_candidate_failures_distinguish_score_topk_and_matching(iou, prob, native, final, state, expected):
    result = audit.candidate_states(torch.tensor([iou]), torch.tensor([[prob, .90]]), torch.tensor([0]),
                                    native, final, state, 0, ('target', 'rival'))
    assert result['first_failure'] == expected
    if iou >= .5:
        assert result['rank_at_best_iou'] == 2 and result['rival_at_best_iou'] == 'rival'


@pytest.mark.parametrize('arm', ['RGB', 'SHAPECOEF1'])
def test_native_validator_smoke_with_one_synthetic_validation_image(tmp_path, arm):
    image = tmp_path / 'val/images/synthetic.jpg'
    image.parent.mkdir(parents=True)
    assert cv2.imwrite(str(image), np.full((96, 128, 3), 127, dtype=np.uint8))
    labels = tmp_path / 'val/labels'
    labels.mkdir()
    (labels / 'synthetic.txt').write_text('7 .2 .2 .7 .2 .7 .7 .2 .7\n', encoding='utf-8')
    data = tmp_path / 'data.yaml'
    data.write_text('train: val/images\nval: val/images\nnames: [' + ', '.join(f'c{i}' for i in range(21)) + ']\n',
                    encoding='utf-8')
    y = YOLO('yolo26n-seg.yaml', task='segment')
    y.model = (FrequencySegmentationModel('yolo26n-seg.yaml', nc=21, arm='RGB', verbose=False) if arm == 'RGB'
               else ShapeCoeffModel('yolo26n-seg.yaml', nc=21, verbose=False))
    y.model.names = {i: f'c{i}' for i in range(21)}
    records, diag, seen = {}, Counter(), set()
    v = y.val(validator=audit.make_validator({image.resolve()}, records, diag, seen),
              data=str(data), split='val', imgsz=128, batch=1, device='cpu', project=str(tmp_path / 'outputs'),
              plots=False, conf=.001, verbose=False)
    assert v.names[7] == 'c7' and seen == {image.resolve()} and diag['targets'] == 1
    assert audit.summarize(records)['targets'] == 1
