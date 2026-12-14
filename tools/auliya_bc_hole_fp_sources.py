"""Trace high-scoring hole false positives to their annotated object in C."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import box_iou

from auliya_bc_hole_fp_audit import (ARM_HASHES, HISTORICAL, HOLES, METADATA_SHA256,
                                     PILOT_SHA256, _sha256, _write_json, require, stage_c)


CONF = .25
BOX_IOU = .50
NEAR_SAME_BOX = .90
GT_AMBIGUITY = .05
EXPECTED = {'RGB': {0:(13,36),1:(5,15)}, 'AF2': {0:(0,66),1:(2,6)}, 'HAAR': {0:(17,44),1:(5,11)}}


def select_batch(batch, positions):
    """Keep rectangular canvas and remap objects when selecting a few scenes."""
    length=len(batch['im_file'])
    selected=torch.as_tensor(positions,dtype=torch.long)
    lookup=torch.full((length,),-1,dtype=torch.long)
    lookup[selected]=torch.arange(len(positions))
    target=lookup[batch['batch_idx'].long()]
    keep=target>=0
    new={}
    for k,v in batch.items():
        if k=='batch_idx': new[k]=target[keep].to(v.dtype)
        elif k in {'bboxes','cls','segments','keypoints','obb'}: new[k]=v[keep]
        elif k in {'img','masks','sem_masks','semantic_mask'}:
            require(len(v)==length, f'Expected per-image {k}; overlap_mask must be enabled')
            new[k]=v[selected]
        elif isinstance(v,(tuple,list)) and len(v)==length: new[k]=[v[i] for i in positions]
        else: raise ValueError(f'Unrecognised batch field {k}')
    return new


class SparseLoader:
    def __init__(self, base, selected, full_batches):
        self.base=base
        self.dataset=base.dataset
        self.selected=selected
        self.full_batches=full_batches

    def __len__(self):
        return len(self.base)  # upper bound for the progress bar

    def __iter__(self):
        for batch in self.base:
            pos=[i for i,p in enumerate(batch['im_file']) if Path(p).name in self.selected]
            if pos:
                yield batch if self.full_batches else select_batch(batch,pos)


def exact_box_keep(boxes, scores):
    """Retain the highest-scored class at each bitwise identical decoded box."""
    rank=np.argsort(-scores,kind='stable')
    _, first=np.unique(boxes[rank],axis=0,return_index=True)
    return np.sort(rank[first])


def attribution_rows(pred, gt, tp):
    classes=pred['cls'].numpy().astype(int)
    scores=pred['conf'].numpy()
    boxes=pred['bboxes']
    labels=gt['cls'].numpy().astype(int)
    info=[]
    need=np.flatnonzero(np.isin(classes,HOLES)&(scores>=CONF)&~tp)
    overlap=box_iou(gt['bboxes'],boxes).numpy()
    pair_overlap=box_iou(boxes[need],boxes).numpy()
    for i,j in enumerate(need):
        order=np.argsort(-overlap[:,j],kind='stable')
        best=int(order[0]) if len(order) else None
        top=float(overlap[best,j]) if best is not None else 0.
        exact=(boxes==boxes[j]).all(dim=1).numpy()
        source=int(labels[best]) if best is not None and top>=BOX_IOU else None
        gap=top-float(overlap[order[1],j]) if len(order)>1 else 1.
        near=(classes==source)&(pair_overlap[i]>=NEAR_SAME_BOX)
        if source is not None: near &= overlap[best]>=BOX_IOU
        different_near=near&(classes!=classes[j])
        info.append(dict(predicted=int(classes[j]),source=source,score=float(scores[j]),
                         gt_box_iou=top, gt_iou_ambiguous=bool(top>=BOX_IOU and gap<GT_AMBIGUITY),
                         correct_same_box_higher=bool((different_near&exact&(scores>scores[j])).any()),
                         correct_near_box_higher=bool((different_near&(scores>scores[j])).any()),
                         correct_near_box_best_score=float(scores[different_near].max(initial=0.))))
    return info


def summarize_count(pred, correct):
    classes=pred['cls'].numpy().astype(int); scores=pred['conf'].numpy()
    return {c:(int(((classes==c)&(scores>=CONF)&correct).sum()),
               int(((classes==c)&(scores>=CONF)&~correct).sum())) for c in HOLES}


def validator_for(ref, selected, result, full_batches):
    class Capture(SegmentationValidator):
        def get_dataloader(self, dataset_path, batch_size):
            require(self.args.overlap_mask,'The historical overlap-mask policy changed')
            return SparseLoader(super().get_dataloader(dataset_path,batch_size),selected,full_batches)

        def update_metrics(self, preds, batch):
            super().update_metrics(preds,batch)
            for i,pred in enumerate(preds):
                name=Path(batch['im_file'][i]).name
                if name not in selected: continue
                require(name not in result,'Duplicate C scene')
                gt=self._prepare_batch(i,batch)
                idx=i-len(preds)
                tp=self.metrics.stats['tp_m'][idx][:,0]
                old=ref[name]; old_conf=np.asarray(old['conf']); old_cls=np.asarray(old['pred_cls'])
                old_mask=np.asarray(old['tp_mask'],dtype=bool).reshape(-1,10)
                old_keep=np.isin(old_cls,HOLES)&(old_conf>=CONF)
                cf=pred['conf'].numpy(); cl=pred['cls'].numpy().astype(int)
                keep=np.isin(cl,HOLES)&(cf>=CONF)
                require(np.array_equal(cl[keep],old_cls[old_keep]) and np.array_equal(tp[keep],old_mask[old_keep,0]) and
                        np.allclose(cf[keep],old_conf[old_keep],rtol=0,atol=1e-5) and
                        np.array_equal(gt['cls'].numpy(),old['target_cls']),f'High-score historical replay drift: {name}')
                trace=attribution_rows(pred,gt,tp)
                distinct=exact_box_keep(pred['bboxes'].numpy(),cf)
                squeezed={k:v[distinct] for k,v in pred.items()}
                rematched=self._process_batch(squeezed,gt)['tp_m'][:,0]
                result[name]={'base':summarize_count(pred,tp),'exact_box_top1':summarize_count(squeezed,rematched),'trace':trace}
    return Capture


def totals(records, mode, c):
    return {k:sum(r[mode][c][i] for r in records.values()) for i,k in enumerate(('tp','fp'))}


def overview(records, names, arm):
    out={}
    for c in HOLES:
        b=totals(records,'base',c)
        require((b['tp'],b['fp'])==EXPECTED[arm][c],'Historical high-score counts did not replay')
        z=totals(records,'exact_box_top1',c)
        traces=[v for r in records.values() for v in r['trace'] if v['predicted']==c]
        require(len(traces)==b['fp'],'FP trace count drift')
        count=Counter(names[v['source']] if v['source'] is not None else 'no_box_overlap_at_50' for v in traces)
        certain=Counter(names[v['source']] if v['source'] is not None else 'no_box_overlap_at_50' for v in traces if not v['gt_iou_ambiguous'])
        out[names[c]]=dict(base=b,exact_box_top1=z,source_counts=dict(count.most_common()),source_counts_clear=dict(certain.most_common()),
                           unique_gt_scenes_with_fp=sum(any(v['predicted']==c for v in r['trace']) for r in records.values()),
                           ambiguous_matches=sum(v['gt_iou_ambiguous'] for v in traces),
                           correct_same_box_higher=sum(v['correct_same_box_higher'] for v in traces),
                           correct_near_box_higher=sum(v['correct_near_box_higher'] for v in traces),
                           correct_near_box_at_25=sum(v['correct_near_box_best_score']>=CONF for v in traces))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('metadata','bundle','weights','cache-dir','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--full-batches',action='store_true',help='Force original batch lengths while only keeping relevant scenes')
    a=p.parse_args()
    require(ultralytics.__version__=='8.4.96','Require pinned Ultralytics 8.4.96')
    for path,sha in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256)):
        require(_sha256(path)==sha,f'Bad hash: {path.name}')
    torch.set_num_threads(4); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    details={}; per_arm={}; replay_images={}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='auliya-bc-fp-source-') as temp:
        root=Path(temp); data,names,expected=stage_c(a.metadata,a.bundle,root/'c_only')
        for arm,digest in ARM_HASHES.items():
            pt=a.weights/f'auliya_bc_{arm}_last.pt'; require(_sha256(pt)==digest,f'Bad {arm} checkpoint hash')
            cache=json.loads((a.cache_dir/f'c_predictions_{arm}.json').read_text(encoding='utf-8'))
            ref=cache['records']
            require(set(ref)==expected and cache['arm']==arm and cache['checkpoint_sha256']==digest and
                    all(abs(np.mean(cache['native_ap']['mask'][str(c)])-HISTORICAL[arm][c])<=.0025 for c in HOLES),
                    'Wrong C reference')
            selected={p for p,r in ref.items() if any(s>=CONF and c in HOLES for s,c in zip(r['conf'],r['pred_cls'],strict=True))}
            record={}
            model=YOLO(str(pt),task='segment')
            require(model.model.frequency_arm==arm and model.model.model[-1].end2end,'Wrong checkpoint or output mode')
            print(f'{arm}: replaying {len(selected)} C images with a high-score hole prediction',flush=True)
            model.val(validator=validator_for(ref,selected,record,a.full_batches),data=str(data),split='val',imgsz=640,
                      batch=8,device='cpu',workers=0,plots=False,save_json=False,save_txt=False,verbose=False,
                      project=str(root/'runs'),name=arm)
            require(set(record)==selected,'A selected C scene was not analyzed')
            per_arm[arm]=overview(record,names,arm); replay_images[arm]=len(record);details[arm]=record
            print(f'{arm}: reproduced all high-score hole TP/FP counts',flush=True)
    report=dict(protocol='auliya-bc-hole-fp-source-v1', training_executed=False,test_images_accessed=False,
                scope='Full C cache (420 images), exact high-confidence counts; replayed positive-output subset in original canvas geometry.',
                score_threshold=CONF,bbox_iou=BOX_IOU,mask_iou=.50,near_duplicate_iou=NEAR_SAME_BOX,
                association_ambiguity_margin=GT_AMBIGUITY, checkpoint_sha256=ARM_HASHES,
                descriptions={'source':'Annotated GT with the highest box IoU ≥.50; descriptive, not a new label.',
                              'exact_box_top1':'Keep only the highest-scoring output at identical decoded coordinates, then re-match. Not an AP rerun.'},
                replay_images=replay_images,per_arm=per_arm,rows=details)
    _write_json(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))


if __name__=='__main__':
    main()
