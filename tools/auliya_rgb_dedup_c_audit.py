"""Frozen validation-C screen: original operating stream versus native class-7 append."""

from collections import Counter
from contextlib import ExitStack
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from auliya_rgb_mask_probe_cell import BUNDLE_MANIFEST_SHA, FOCUS, RGB_SHA, inputs, require, sha, verified
from auliya_rgb_low_conf_mask_probe import FLOOR, OPERATING_CONF, unique_low_boxes
from auliya_rgb_color_rescue_audit import DEDUP_IOU, QUEUE_SIZE, dedup_queue


CHECKPOINT_OVERRIDE = None
DATA_OVERRIDE = None
BASE, ADD = 'RGB_OPERATING', 'RGB_DEDUP_OPERATING'


def operating_indices(boxes,confidence,labels,nonempty):
    import numpy as np

    # Match the train-B predictor convention: exclude rows without a mask in both operating arms.
    high=np.flatnonzero((confidence>=OPERATING_CONF)&nonempty)
    candidates=unique_low_boxes(boxes,np.where(nonempty,confidence,0),boxes[high])
    queue=dedup_queue(boxes,candidates,boxes[high],budget=QUEUE_SIZE,threshold=DEDUP_IOU)
    added=[i for i in queue if labels[i]==FOCUS]
    return high.tolist(),added,queue


def stage_validation(read, inventory, names, root):
    labels=sorted(k for k in inventory if k.startswith('val/labels/') and k.endswith('.txt'))
    require(len(labels)==420,'Inventaris validasi C berbeda')
    for key in labels:
        image='val/images/'+Path(key).with_suffix('.jpg').name
        for item in (key,image):
            dest=root/item
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(verified(read,item,inventory[item]))
    yaml=root/'data.yaml'
    # Ultralytics requires a train key for its data schema; it is not used by the validator.
    yaml.write_text('path: '+str(root)+'\ntrain: val/images\nval: val/images\nnames: '+json.dumps(names)+'\n',encoding='utf-8')
    return yaml


def make_capture(expected, state):
    import numpy as np
    from ultralytics.models.yolo.segment import SegmentationValidator
    from ultralytics.utils.metrics import SegmentMetrics

    class Capture(SegmentationValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            state['operating']={k:SegmentMetrics(self.names) for k in (BASE,ADD)}
            state['counts']={k:Counter() for k in (BASE,ADD)}
            state['seen']=set()
            state['scenes']=[]

        def update_metrics(self, preds, batch):
            for i,pred in enumerate(preds):
                sample=self._prepare_batch(i,batch)
                image=Path(sample['im_file']).resolve()
                require(image in expected and image not in state['seen'],f'Unexpected validation path: {image}')
                state['seen'].add(image)
                truth=sample['cls'].cpu().numpy()
                confidence=pred['conf'].cpu().numpy()
                labels=pred['cls'].cpu().numpy()
                nonempty=pred['masks'].flatten(1).any(1).cpu().numpy()
                high,added,queue=operating_indices(pred['bboxes'].cpu().numpy(),confidence,labels,nonempty)
                detail={'image':image.name,'native_queue_count':len(queue),'appended_count':len(added),'arms':{}}
                for tag,indices in ((BASE,high),(ADD,high+added)):
                    view={k:v[indices] for k,v in pred.items()}
                    native=self._prepare_pred(view)
                    stat=self._process_batch(native,sample)
                    labels_here=labels[indices]
                    state['operating'][tag].update_stats({**stat,'target_cls':truth,'target_img':np.unique(truth),
                        'conf':confidence[indices],'pred_cls':labels_here,'im_name':image.name})
                    focus=labels_here==FOCUS
                    box_tp=int(stat['tp'][focus,0].sum()); mask_tp=int(stat['tp_m'][focus,0].sum())
                    counts={'targets':int((truth==FOCUS).sum()),'predictions':int(focus.sum()),
                            'box_tp50':box_tp,'box_fp50':int(focus.sum())-box_tp,
                            'mask_tp50':mask_tp,'mask_fp50':int(focus.sum())-mask_tp}
                    state['counts'][tag].update(counts)
                    detail['arms'][tag]=counts
                state['scenes'].append(detail)
            return super().update_metrics(preds,batch)

    return Capture


def metrics_from(box,mask,names):
    from coffee_detector.experiments.run_auliya_shape_coeff import _summarize_masks

    return {'box':{k.replace('mask','box'):v for k,v in _summarize_masks(box,names).items()},
            'mask':_summarize_masks(mask,names)}


def run_validation(ckpt, read, inventory, names, root):
    import torch
    from ultralytics import YOLO
    from coffee_detector.experiments.run_auliya_shape_coeff import (
        BATCH,EPOCHS,IMAGE_SIZE,_load_stage,run_contract,
    )

    refpath=ckpt.parents[1]/'validation_result.json'
    require(refpath.is_file(),'Pasang Notebook Output lengkap: RGB/validation_result.json tidak ada')
    ref=json.loads(refpath.read_text(encoding='utf-8'))
    require(torch.cuda.is_available() and torch.cuda.get_device_name(0)=='Tesla T4','Gunakan Tesla T4 seperti endpoint RGB asli')
    os.environ['AULIYA_KAGGLE_BUNDLE_SHA256']=BUNDLE_MANIFEST_SHA
    require(ref['checkpoint_sha256']==sha(ckpt)==RGB_SHA and ref['run_contract']==run_contract('RGB','0')
            and ref['evaluation_split']=='val' and ref['test_images_accessed'] is False,
            'Run contract berbeda dari RGB asli')
    require(_load_stage(ckpt,'RGB')[0]==EPOCHS,'Checkpoint bukan epoch 50')
    data=stage_validation(read,inventory,names,root/'data')
    expected={p.resolve() for p in (data.parent/'val/images').glob('*.jpg')}
    state={}
    native=YOLO(str(ckpt),task='segment').val(validator=make_capture(expected,state),data=str(data),split='val',
        imgsz=IMAGE_SIZE,batch=BATCH,device='0',project=str(root/'runs'),conf=FLOOR,plots=False,verbose=False)
    require(state['seen']==expected and len(expected)==420,'Evaluasi tidak mencakup tepat 420 gambar C')
    native_values=metrics_from(native.box,native.seg,native.names)
    errors={}
    for k in ('box','mask'):
        key=f'{k}_ap_per_class'; a=native_values[k][key]; b=ref[k][key]
        require(a.keys()==b.keys() and len(a)==21,'Ontologi kelas perubahan')
        errors[k]=max(abs(a[c]-b[c]) for c in a)
    require(max(errors.values())<=1e-6,f'Endpoint native RGB beda: {errors}')
    controls={}
    focus=names[FOCUS]
    for k,m in state['operating'].items():
        m.process(plot=False)
        values=metrics_from(m.box,m.seg,native.names)
        cnt=dict(state['counts'][k])
        require(cnt['targets']==60,'Jumlah target Biji Hitam Sebagian berubah')
        for s in ('box','mask'):
            cnt[f'{s}_precision50']=cnt[f'{s}_tp50']/max(1,cnt['predictions'])
            cnt[f'{s}_recall50']=cnt[f'{s}_tp50']/cnt['targets']
        controls[k]={**values,'target_operating':cnt}
    delta, non_target_ap_diff={},{}
    for s in ('box','mask'):
        l,r=(controls[k][s] for k in (BASE,ADD)); key=f'{s}_ap_per_class'
        # Non-target detections are unchanged by construction. Ultralytics' global confidence
        # sort can break exact-score ties differently when the number of target rows changes.
        non_target_ap_diff[s]=max(abs(l[key][c]-r[key][c]) for c in l[key] if c!=focus)
        delta[s]={k:r[k]-l[k] for k in l if isinstance(l[k],(float,int))}
        delta[s]['target_ap50_95']=r[key][focus]-l[key][focus]
    lo,hi=(controls[k]['target_operating'] for k in (BASE,ADD))
    delta['target_operating']={k:hi[k]-lo[k] for k in lo}
    return {'protocol':'auliya-rgb-dedup-c-audit-v1','checkpoint_sha256':RGB_SHA,'train_B_accessed':False,
        'validation_C_accessed':True,'test_A_accessed':False,'training_executed':False,'images':len(expected),'target':focus,
        'frozen_rule':{'confidence_floor':FLOOR,'operating_confidence':OPERATING_CONF,'queue_size':QUEUE_SIZE,'dedup_box_iou':DEDUP_IOU},
        'native_full_conf001':native_values,'native_max_ap_calibration_error':errors,
        'operating_arms':controls,'dedup_minus_operating_baseline':delta,'scenes':state['scenes'],
        'non_target_predictions_unchanged':True,'max_non_target_ap_difference':non_target_ap_diff,
        'interpretation':'Both operating streams apply confidence 0.25 and nonempty mask filtering. Only the dedup stream appends up to five queued low-score candidates whose original class is 7. Their original scores are unchanged. AP of the two operating streams is paired but is not standard native AP at confidence 0.001.'}


def main():
    inp,work=Path('/kaggle/input'),Path('/kaggle/working')
    require(inp.is_dir() and work.is_dir(),'Jalankan notebook ini di Kaggle.')
    with ExitStack() as stack:
        ckpt,read,inventory,_,names,source=inputs(stack,inp,work,CHECKPOINT_OVERRIDE,DATA_OVERRIDE)
        try: version=importlib.metadata.version('ultralytics')
        except importlib.metadata.PackageNotFoundError: version=None
        if version!='8.4.96':
            p=subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.96'],capture_output=True,text=True)
            require(p.returncode==0,f'Install Ultralytics gagal, cek Internet Kaggle: {p.stderr[-2000:]}')
        sys.path.insert(0,str(source))
        import ultralytics,coffee_detector
        require(ultralytics.__version__=='8.4.96','Restart session: versi Ultralytics lama sudah terimpor')
        module=Path(coffee_detector.__file__).resolve().parent
        for f in ('auliya_frequency_model.py','experiments/run_auliya_shape_coeff.py'):
            require(sha(module/f)==sha(source/'coffee_detector'/f),'Restart session: kode paket berbeda')
        root=Path(stack.enter_context(TemporaryDirectory(prefix='auliya-rgb-dedup-c-')))
        report=run_validation(ckpt,read,inventory,names,root)
    out=work/'shape_val_c_rgb_dedup_audit.json'
    with TemporaryDirectory(dir=work) as t:
        p=Path(t)/out.name
        p.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8'); os.replace(p,out)
    print('CALIBRATION:',report['native_max_ap_calibration_error'])
    print('TARGET:',json.dumps({k:v['target_operating'] for k,v in report['operating_arms'].items()},indent=2))
    print('DELTA:',json.dumps(report['dedup_minus_operating_baseline'],indent=2))
    print('SUMMARY:',out,'| TRAINING: False | TEST A: False')


if __name__=='__main__':
    main()
