import pytest
import ultralytics
from ultralytics import YOLO

from coffee_detector.auliya_mask2 import MASK2_ARM
from coffee_detector.auliya_rgb_mask2 import RGB_MASK2_ARM
from coffee_detector.experiments.run_auliya_official_frequency import SCHEDULE, ULTRALYTICS_VERSION, trainer_for
from coffee_detector.experiments.run_auliya_rgb_mask2 import (
    RgbMask2Trainer, SCHEDULE_RGB_MASK2, audit_models, factorial,
)


@pytest.mark.skipif(ultralytics.__version__!=ULTRALYTICS_VERSION,reason='Needs the official 8.4.210 runtime')
def test_rgb_mask2_static_audit_on_native_yolo26s():
    source=YOLO('yolo26s-seg.yaml',task='segment').model
    out=audit_models(source,[f'c{i}' for i in range(21)])
    assert out['decision']=='PASS' and out['added_parameters']==1152
    assert out['only_frontend_differs'] and not out['optimizer_step'] and not out['test_images_accessed']


def test_same_mask2_schedule_and_common_grid_validator():
    assert SCHEDULE_RGB_MASK2=={**SCHEDULE,'mask_ratio':2}
    for name in ('build_dataset','get_validator','final_eval'):
        other=getattr(trainer_for(MASK2_ARM),name)
        assert getattr(RgbMask2Trainer,name).__code__ is other.__code__


def test_factorial_effects_are_within_grid_and_preserve_sign():
    val={'RGB':{'mask_map':.30},'HAAR':{'mask_map':.32},RGB_MASK2_ARM:{'mask_map':.42},MASK2_ARM:{'mask_map':.45}}
    effects=factorial(val)
    assert effects['mask2_gain_in_rgb']['mask_map']==pytest.approx(12)
    assert effects['haar_gain_with_mask2']['mask_map']==pytest.approx(3)
    assert effects['interaction']['mask_map']==pytest.approx(1)
