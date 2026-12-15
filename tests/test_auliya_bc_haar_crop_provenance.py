import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest


def _module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    return importlib.import_module('auliya_bc_haar_crop_provenance')


def test_native_polygon_requires_matching_class_and_unique_box(monkeypatch):
    m = _module(monkeypatch)
    data = '0 .2 .2 .7 .2 .7 .7 .2 .7\n1 .8 .1 .9 .1 .9 .3 .8 .3\n'
    frame = np.zeros((100,200,3),np.uint8)
    row = {'original_shape':[100,200],'gt_box':[40,20,140,70],'gt_class':0}
    crop, mask, info = m.native_object(frame,data,row)
    assert crop.shape==(50,100,3)
    assert mask.all() and info['raw_polygon_index']==0 and info['polygon_box_iou']==1
    with pytest.raises(RuntimeError,match='uniquely recover'):
        m.native_object(frame,data,{**row,'gt_class':1})
    with pytest.raises(RuntimeError,match='uniquely recover'):
        m.native_object(frame,data+data.splitlines()[0]+'\n',row)


def test_detail_registration_is_high_for_an_actual_shifted_texture(monkeypatch):
    m = _module(monkeypatch)
    rng = np.random.default_rng(777)
    texture = cv2.GaussianBlur(rng.integers(0,255,(220,220),dtype=np.uint8),(5,5),1)
    shifted = cv2.warpAffine(texture,np.float32([[1,0,4],[0,1,7]]),(220,220))
    mask = np.full((220,220),255,np.uint8)
    features = [m.extract_features(cv2.cvtColor(img,cv2.COLOR_GRAY2BGR),mask) for img in (texture,shifted)]
    result = m.compare(*features)
    assert result['inliers']>25
    assert result['detail_corr']>.9
    assert result['common_interior']>.85


def test_c_manifest_excludes_a_b_and_legacy_split_name_does_not_define_group(monkeypatch):
    m = _module(monkeypatch)

    class Manifest:
        def read(self, name):
            assert name=='metadata/split_manifest_v4.csv'
            return ('split,file,var,kelompok\n'+''.join(f'test,seen_{i}.txt,V5,C\n' for i in range(420))+
                    'test,locked.txt,V1,A\ntrain,other.txt,V4,B\n').encode()

    rows, fields = m.c_inventory(Manifest())
    assert len(rows)==420 and 'test__seen_0.jpg' in rows
    assert 'test__locked.jpg' not in rows and 'train__other.jpg' not in rows
    assert fields==['split','file','var','kelompok']
