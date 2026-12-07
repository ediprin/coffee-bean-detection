"""Kaggle train-B inference audit: bounded queue below the operating confidence."""

from collections import Counter
from contextlib import ExitStack
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from auliya_rgb_mask_probe_cell import FOCUS, RGB_SHA, RIVALS, inputs, make_sample, match_boxes, require, sha, verified


FLOOR, OPERATING_CONF = .001, .25
BUDGETS = (5, 10, 20)
RELIABLE_MASK_IOU = .75  # descriptive quality cutoff, not a decision threshold for YOLO
EXPECTED_BASE = {0:16, 6:52, 7:22, 11:44, 12:54, 13:51, 14:42}
CHECKPOINT_OVERRIDE = None
DATA_OVERRIDE = None


def unique_low_boxes(boxes, confidences, anchor_boxes):
    """Keep the highest-score low-confidence row per identical box, excluding existing outputs."""
    import numpy as np

    seen = {tuple(b) for b in anchor_boxes}
    out = []
    for i in np.argsort(-confidences, kind='stable'):
        if not FLOOR < confidences[i] < OPERATING_CONF:
            continue
        key = tuple(boxes[i])
        if key in seen:
            continue
        seen.add(key)
        out.append(int(i))
    return out


def assess_queue(truth, low, baseline, source_ids):
    import numpy as np

    missing = [i for i in range(len(truth)) if i not in baseline]
    local = match_boxes(truth[missing],low[source_ids])
    assignment = {missing[j]:(source_ids[i],v) for j,(i,v) in local.items()}
    inter = np.maximum(0,np.minimum(truth[:,None,2:],low[None,source_ids,2:]) -
                         np.maximum(truth[:,None,:2],low[None,source_ids,:2])).prod(2)
    ar = lambda b: np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
    eligible = (inter/np.maximum(ar(truth)[:,None]+ar(low[source_ids])[None,:]-inter,1e-9)>=.5).any(0)
    matched = len(assignment)
    return assignment, {'added_candidates':len(source_ids), 'new_geometric_matches':matched,
                        'duplicate_or_competing':int(eligible.sum())-matched,
                        'no_gt_overlap_at_iou50':int((~eligible).sum())}


def mask_info(mask, truth, neighbors, valid, box0, box1):
    import numpy as np
    from scipy.ndimage import binary_dilation as dilate, binary_erosion as erode

    x,y = np.maximum(valid[:2],np.floor(np.minimum(box0[:2],box1[:2])-6)).astype(int)
    x1,y1 = np.minimum(valid[2:],np.ceil(np.maximum(box0[2:],box1[2:])+7)).astype(int)
    sl = np.s_[y:y1,x:x1]
    inside = erode(mask[sl]); ring = dilate(mask[sl],iterations=4)&~dilate((mask|neighbors)[sl])
    usable = inside.sum()>=8 and ring.sum()>=8
    iou = float((mask&truth).sum()/max(1,(mask|truth).sum()))
    return bool(usable),iou


def run(read, inventory, labels, names, predict):
    import cv2
    import numpy as np

    selected = tuple(EXPECTED_BASE)
    total = Counter()
    base_matched,base_usable = Counter(),Counter()
    volume = {k:Counter() for k in BUDGETS}
    class_added = {k:{c:Counter() for c in selected} for k in BUDGETS}
    details = []
    img_count = 0
    for key in labels:
        lines = [r.split() for r in verified(read,key,inventory[key]).decode().splitlines() if r.strip()]
        classes = [int(r[0]) for r in lines]
        if not any(c in selected for c in classes): continue
        imgkey = 'train/images/'+Path(key).with_suffix('.jpg').name
        bgr = cv2.imdecode(np.frombuffer(verified(read,imgkey,inventory[imgkey]),'uint8'),cv2.IMREAD_COLOR)
        require(bgr is not None,f'JPEG gagal dibaca: {imgkey}')
        tile,pts,valid = make_sample(bgr,[np.array(r[1:],'float32').reshape(-1,2) for r in lines])
        gt_boxes = np.array([[*p.min(0),*p.max(0)] for p in pts],dtype='float32')
        gt = np.zeros((len(pts),640,640),'uint8')
        for i,p in enumerate(pts): cv2.fillPoly(gt[i],[np.rint(p).astype('int32')],1)
        gt = gt.astype(bool)
        high = predict(tile,OPERATING_CONF)
        hb = high.boxes.xyxy.cpu().numpy()
        baseline = match_boxes(gt_boxes,hb)
        high_masks = high.masks.data.cpu().numpy()>0 if high.masks is not None else np.zeros((0,640,640),bool)
        require(high_masks.shape==(len(hb),640,640),'High mask/box shape changed')
        hi_mask = {}
        for i,c in enumerate(classes):
            if c not in selected: continue
            total[c] += 1
            if i in baseline:
                a,_ = baseline[i]; base_matched[c] += 1
                others = np.delete(high_masks,a,axis=0).any(0)
                usable,mi = mask_info(high_masks[a],gt[i],others,valid,gt_boxes[i],hb[a])
                base_usable[c] += int(usable)
                hi_mask[i] = {'usable':usable,'mask_iou':mi}
        low_result = predict(tile,FLOOR)
        lb = low_result.boxes.xyxy.cpu().numpy()
        conf = low_result.boxes.conf.cpu().numpy()
        pred_cls = low_result.boxes.cls.cpu().numpy().astype(int)
        queue = unique_low_boxes(lb,conf,hb)[:max(BUDGETS)]
        low_masks = low_result.masks.data[queue].cpu().numpy()>0 if queue else np.zeros((0,640,640),bool)
        require(low_masks.shape==(len(queue),640,640),'Low mask/box shape changed')
        pos = {a:j for j,a in enumerate(queue)}
        neighbors_high = high_masks.any(0)
        img_row = {'image':Path(imgkey).name,'budgets':{},'target_total':classes.count(FOCUS),
                   'target_baseline':{str(i):v for i,v in hi_mask.items() if classes[i]==FOCUS}}
        for k in BUDGETS:
            recovered,cnt = assess_queue(gt_boxes,lb,baseline,queue[:k]); volume[k].update(cnt)
            per_case = []
            for i,(a,box_iou) in recovered.items():
                c = classes[i]
                if c not in selected: continue
                j=pos[a]
                others = neighbors_high | np.delete(low_masks[:k],j,axis=0).any(0)
                fit,mi = mask_info(low_masks[j],gt[i],others,valid,gt_boxes[i],lb[a])
                class_added[k][c].update({'box_matched':1,'usable_mask':int(fit),
                    'usable_iou75':int(fit and mi>=RELIABLE_MASK_IOU),'native_class_correct':int(pred_cls[a]==c)})
                per_case.append({'gt_index':i,'class':names[c],'native_class':names[pred_cls[a]],'confidence':float(conf[a]),
                                 'box_iou':box_iou,'mask_iou':mi,'usable':fit})
            img_row['budgets'][str(k)] = {**cnt,'recovered_selected':per_case}
        details.append(img_row)
        img_count+=1
        if img_count%25==0: print(f'AUDIT: {img_count}/125 gambar train B',flush=True)
    require(img_count==125 and sum(total.values())==415,'Inventaris train B berbeda')
    require(dict(base_usable)==EXPECTED_BASE and dict(base_matched)==EXPECTED_BASE,
            f'Baseline .25 tidak cocok dengan audit awal: matched={dict(base_matched)}, usable={dict(base_usable)}')
    cover = {names[c]:{'objects':total[c],'baseline_matched':base_matched[c],'baseline_usable':base_usable[c]} for c in selected}
    budgets = {str(k):{'geometry_on_all_gt':dict(volume[k]),'added_by_class':{names[c]:{
        j:class_added[k][c][j] for j in ('box_matched','usable_mask','usable_iou75','native_class_correct')}
        for c in selected}} for k in BUDGETS}
    return {'protocol':'auliya-rgb-low-confidence-mask-audit-v1','checkpoint_sha256':RGB_SHA,'split':'train_B',
            'images':img_count,'selected_objects':sum(total.values()),'confidence_floor':FLOOR,'baseline_confidence':OPERATING_CONF,
            'ioU_box_match':.5,'ioU_mask_quality_cutoff':RELIABLE_MASK_IOU,'baseline_reproduced_exactly':True,
            'coverage':cover,'budgets':budgets,'scenes':details,
            'interpretation':'Native YOLO top-k still applies. The experiment measures a bounded queue before the 0.25 operating filter, not all raw anchors. Labels do not enter candidate ranking; ground truth is used afterward for measurement, including shared diagnostic crops. Extra candidates are not final false positives, and class scores are not changed.',
            'training_executed':False,'validation_C_accessed':False,'test_A_accessed':False}


def main():
    inp,work = Path('/kaggle/input'),Path('/kaggle/working')
    require(inp.is_dir() and work.is_dir(),'Jalankan notebook ini di Kaggle.')
    with ExitStack() as stack:
        ckpt,read,inventory,labels,names,source = inputs(stack,inp,work,CHECKPOINT_OVERRIDE,DATA_OVERRIDE)
        try: version = importlib.metadata.version('ultralytics')
        except importlib.metadata.PackageNotFoundError: version = None
        if version!='8.4.96':
            p = subprocess.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.96'],capture_output=True,text=True)
            require(p.returncode==0,f'Install Ultralytics gagal, cek Internet Kaggle: {p.stderr[-2000:]}')
        sys.path.insert(0,str(source))
        import torch,ultralytics,coffee_detector
        require(torch.cuda.is_available() and ultralytics.__version__=='8.4.96','Pilih GPU Kaggle dan Ultralytics 8.4.96')
        module_root = Path(coffee_detector.__file__).resolve().parent
        require(sha(module_root/'auliya_frequency_model.py')==sha(source/'coffee_detector/auliya_frequency_model.py'),
                'Restart session: kode paket yang terimpor berbeda')
        yolo = ultralytics.YOLO(str(ckpt),task='segment')
        require(getattr(yolo.model,'frequency_arm',None)=='RGB' and yolo.ckpt.get('epoch')==49,'Bukan RGB epoch 50')
        def predict(img,conf):
            return yolo.predict(img,imgsz=640,rect=False,device='0',conf=conf,max_det=300,retina_masks=True,verbose=False)[0]
        result = run(read,inventory,labels,names,predict)
    path = work/'shape_train_b_rgb_low_conf_mask_audit.json'
    with TemporaryDirectory(dir=work) as d:
        staged = Path(d)/path.name
        staged.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8'); os.replace(staged,path)
    print('BASELINE:',result['coverage'][names[FOCUS]])
    for k,row in result['budgets'].items():
        print('BUDGET:',k,'| TARGET:',row['added_by_class'][names[FOCUS]],'| ALL GT:',row['geometry_on_all_gt'])
    print('SUMMARY:',path,'| TRAINING: False | C: False | A: False')


if __name__=='__main__':
    main()
