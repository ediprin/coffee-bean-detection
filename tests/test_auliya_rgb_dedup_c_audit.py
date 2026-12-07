import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from coffee_detector.auliya_frequency_model import FrequencySegmentationModel


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import auliya_rgb_dedup_c_audit as audit


def test_queue_preserves_high_and_appends_only_native_class_7():
    boxes=np.array([[0,0,20,20],[1,1,20,20],[40,40,60,60],[80,80,100,100],[120,120,130,130]],float)
    score=np.array([.71,.24,.23,.20,.19]); label=np.array([12,7,0,7,7]); mask=np.array([True,True,True,True,False])
    assert audit.operating_indices(boxes,score,label,mask)==([0],[3],[2,3])


def test_native_validation_capture_smoke(tmp_path):
    img=tmp_path/'val/images/one.jpg'
    img.parent.mkdir(parents=True)
    assert cv2.imwrite(str(img),np.full((128,128,3),128,np.uint8))
    labels=tmp_path/'val/labels'
    labels.mkdir(); (labels/'one.txt').write_text('7 .2 .2 .7 .2 .7 .7 .2 .7\n',encoding='utf-8')
    data=tmp_path/'data.yaml'
    data.write_text('train: val/images\nval: val/images\nnames: ['+', '.join(f'c{i}' for i in range(21))+']\n',encoding='utf-8')
    y=YOLO('yolo26n-seg.yaml',task='segment')
    y.model=FrequencySegmentationModel('yolo26n-seg.yaml',nc=21,arm='RGB',verbose=False)
    y.model.names={i:f'c{i}' for i in range(21)}
    state={}
    y.val(validator=audit.make_capture({img.resolve()},state),data=str(data),split='val',
          imgsz=128,batch=1,device='cpu',project=str(tmp_path/'runs'),conf=.001,plots=False,verbose=False)
    assert state['seen']=={img.resolve()}
    for mode in (audit.BASE,audit.ADD):
        assert state['counts'][mode]['targets']==1
        state['operating'][mode].process(plot=False)
