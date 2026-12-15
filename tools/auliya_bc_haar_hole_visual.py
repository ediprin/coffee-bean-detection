"""Create and tabulate label-blind source/Haar crops for the frozen C cohort."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import box_iou, mask_iou

from auliya_bc_hole_fp_audit import _sha256, _write_json, require


def original_box(box, ratio_pad):
    (ratio_h, ratio_w), (pad_x, pad_y) = ratio_pad
    return (box-np.tile([pad_x,pad_y],2))/np.tile([ratio_w,ratio_h],2)


def crop(frame, box):
    h,w = frame.shape[:2]
    xyxy = np.r_[np.floor(box[:2]),np.ceil(box[2:])].astype(int)
    l,t,r,b = np.clip(xyxy,0,[w,h,w,h])
    require(r>l and b>t,'Empty visual crop')
    return frame[t:b,l:r].copy()


def collector(cohort, enhancer):
    from auliya_bc_haar_remaining_fp import assigned_predictions

    wanted = {}
    for r in cohort:
        wanted.setdefault(r['image'],set()).add(r['index'])
    crops = {}

    @torch.inference_mode()
    def capture(name, tensor, gt, boxes, high, filtered, mask_tp):
        indices = wanted.get(name,())
        if not indices:
            return
        require(all(high[j] for j in indices),f'Visual cohort detection changed: {name}')
        frame = cv2.imread(str(gt['im_file']),cv2.IMREAD_COLOR)
        require(frame is not None and frame.shape[:2]==tuple(gt['ori_shape']),f'Bad C source image: {name}')
        haar = enhancer(tensor[None])[0].mul(255).round().clamp(0,255).to(torch.uint8)
        haar = haar.permute(1,2,0).cpu().numpy()[:,:,::-1]
        biou = box_iou(gt['bboxes'],filtered['bboxes']).numpy()
        miou = mask_iou(gt['masks'].flatten(1),filtered['masks'].flatten(1).float()).numpy()
        labels = gt['cls'].numpy().astype(int)
        assignments = {p:g for g,p in assigned_predictions(miou,labels,filtered['cls'].numpy().astype(int)).items()}
        require(set(assignments)==set(np.flatnonzero(mask_tp)),f'Visual crop assignment changed: {name}')
        for j in indices:
            key = (name,j)
            require(key not in crops,f'Repeated visual detection: {name} {j}')
            matched = assignments[j] if mask_tp[j] else int(np.argmax(biou[:,j]))
            require(biou[matched,j]>=.50 and miou[matched,j]>=.50,f'Expected matched C object: {name} {j}')
            truth_box = original_box(gt['bboxes'][matched].numpy(),gt['ratio_pad'])
            crops[key] = (crop(frame,original_box(boxes[j],gt['ratio_pad'])),crop(haar,boxes[j]),
                          dict(original_shape=list(frame.shape[:2]),gt_box=truth_box.tolist(),gt_class=int(labels[matched]),
                               mask_tp=bool(mask_tp[j]),gt_box_iou=float(biou[matched,j]),gt_mask_iou=float(miou[matched,j])))
    return capture,crops


def panel_key(cohort):
    def order(r):
        return hashlib.sha256(f"haar-c-blind-v1:{r['image']}:{r['index']}".encode()).digest()

    return [dict(r,id=f'V{i:02d}') for i,r in enumerate(sorted(cohort,key=order),1)]


def write_panels(cohort, crops, output, frozen_margin_sha256):
    rows = panel_key(cohort)
    require(set(crops)=={(r['image'],r['index']) for r in rows},'Visual contacts differ from the margin cohort')
    output.mkdir(parents=True,exist_ok=False)
    for page, start in enumerate(range(0,len(rows),6),1):
        group = rows[start:start+6]
        sheet = np.full((272*((len(group)+1)//2),1024,3),247,np.uint8)
        for i,r in enumerate(group):
            x0,y0 = 512*(i%2),272*(i//2)
            images = crops[r['image'],r['index']][:2]
            for j,(name,img) in enumerate(zip(('source','Haar input'),images,strict=True)):
                tag = f"{r['id']} {name}"
                x,y = x0+j*250+8,y0+32
                h,w = img.shape[:2]
                scale = 230/max(h,w)
                enlarged = cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_NEAREST)
                dh,dw = enlarged.shape[:2]
                cv2.putText(sheet,tag,(x,y-9),cv2.FONT_HERSHEY_SIMPLEX,.62,(25,25,25),1,cv2.LINE_AA)
                sheet[y:y+dh,x:x+dw] = enlarged
            cv2.rectangle(sheet,(x0,y0),(x0+511,y0+271),(206,206,206),1)
        require(cv2.imwrite(str(output/f'blind_{page:02d}.png'),sheet),'Panel write failed')
    _write_json(output/'unblind_key.json',dict(protocol='auliya-bc-haar-blind-visual-key-v1', scope='C only',
                margin_report_sha256=frozen_margin_sha256, training_executed=False,test_images_accessed=False, rows=rows))
    geometry = {r['id']:crops[r['image'],r['index']][2] for r in rows}
    _write_json(output/'source_geometry.json',dict(protocol='auliya-bc-haar-c-source-geometry-v1',scope='C only',
                margin_report_sha256=frozen_margin_sha256,training_executed=False,test_images_accessed=False,rows=geometry))
    print(f'Wrote {len(rows)} blinded paired contacts from C: {output}',flush=True)


FEATURES = {'surface_marks','single_pit_like','multiple_pit_like','single_pit_and_marks','ambiguous'}


def review(key, reviews):
    require(key['protocol']=='auliya-bc-haar-blind-visual-key-v1' and key['scope']=='C only' and
            key['test_images_accessed'] is False and key['training_executed'] is False,'Wrong visual review key')
    marks = {r['id']:r for r in reviews}
    cases = key['rows']
    require(len(marks)==len(reviews)==len(cases)==38 and set(marks)=={r['id'] for r in cases},'Missing or repeated visual rating')
    require(all(r['appearance'] in FEATURES and r['notes'].strip() and r['motif'].strip() for r in reviews),'Invalid visual rating')
    groups = {k:[dict(r,**{n:marks[r['id']][n] for n in ('appearance','motif','notes')})
                 for r in cases if r['source']==k] for k in ('bertutul','berlubang_satu','berlubang_lebih_dari_satu')}
    require([len(rows) for rows in groups.values()]==[14,7,17],'Wrong C review group sizes')
    hi = {k: sorted(groups[k],key=lambda r:(-r['rival_margins'][k]['margin'],r['id']))[:3]
          for k in ('bertutul','berlubang_satu')}
    hi_joint = sorted([r for k in hi for r in groups[k]],
                      key=lambda r:(-min(v['margin'] for v in r['rival_margins'].values()),r['id']))[:5]
    return {'group_counts':{k:dict(Counter(r['appearance'] for r in rows)) for k,rows in groups.items()},
            'visual_motif_counts':{k:dict(Counter(r['motif'] for r in rows)) for k,rows in groups.items()},
            'top_three_by_true_rival_margin':hi, 'top_five_by_strongest_rival_margin':hi_joint, 'groups':groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('key','ratings','output'):
        parser.add_argument('--'+flag,type=Path,required=True)
    a = parser.parse_args()
    key = json.loads(a.key.read_text(encoding='utf-8'))
    with a.ratings.open(encoding='utf-8',newline='') as f:
        observed = list(csv.DictReader(f))
    out = review(key,observed)
    out.update(protocol='auliya-bc-haar-blind-visual-review-v1',scope='C only',training_executed=False,
               test_images_accessed=False,thresholds_changed=False,key_sha256=_sha256(a.key),ratings_sha256=_sha256(a.ratings))
    _write_json(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))


if __name__=='__main__':
    main()
