"""Frozen all-C AP replay of one exact-box multiple-hole rival filter."""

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
from ultralytics.utils.metrics import ap_per_class

from auliya_bc_hole_fp_audit import (ARM_HASHES, HISTORICAL, HOLES, METADATA_SHA256,
                                     PILOT_SHA256, _sha256, _write_json, flatten, require, stage_c)
from auliya_bc_hole_fp_sources import EXPECTED, SparseLoader


TARGET = 0
RIVALS = (2,8)  # Spotted and Parchment-covered bean
SCORES = (.001,.25)


def potential(record):
    y=np.asarray(record['pred_cls']); s=np.asarray(record['conf'])
    target=s[y==TARGET]; rival=s[np.isin(y,RIVALS)]
    return bool(len(target) and len(rival) and rival.max()>target.min())


def select(boxes, scores, classes):
    """Suppress only stricter lower-scored target outputs at identical coordinates."""
    leaders={}
    for i in np.flatnonzero(np.isin(classes,RIVALS)):
        key=tuple(boxes[i]); prev=leaders.get(key)
        if prev is None or scores[i]>scores[prev]: leaders[key]=i
    keep=np.ones(len(scores),dtype=bool); removed={}
    for i in np.flatnonzero(classes==TARGET):
        j=leaders.get(tuple(boxes[i]))
        if j is not None and scores[j]>scores[i]:
            keep[i]=False; removed[int(i)]=int(j)
    return keep,removed


def validator_for(ref, selected, updates, traces, seen):
    class Capture(SegmentationValidator):
        def get_dataloader(self,path,batch):
            # Preserve every image and the batch size whenever we run a batch.
            return SparseLoader(super().get_dataloader(path,batch),selected,full_batches=True)

        def update_metrics(self,preds,batch):
            for i,pred in enumerate(preds):
                name=Path(batch['im_file'][i]).name
                if name not in selected: continue
                require(name not in seen,'Repeated selected C image'); seen.add(name)
                old=ref[name]
                gt=self._prepare_batch(i,batch)
                scores=pred['conf'].numpy(); classes=pred['cls'].numpy().astype(int)
                require(np.array_equal(classes,old['pred_cls']) and np.array_equal(gt['cls'].numpy(),old['target_cls']) and
                        np.allclose(scores,old['conf'],rtol=0,atol=1.e-6),f'Original detection stream drift: {name}')
                # The rule uses the archived score order after validating native replay.
                keep, removed=select(pred['bboxes'].numpy(),np.asarray(old['conf']),classes)
                if not removed: continue
                tp_b=np.asarray(old['tp_box'],dtype=bool); tp_m=np.asarray(old['tp_mask'],dtype=bool)
                proof=self._process_batch(pred,gt)
                require(np.array_equal(tp_b,proof['tp']) and np.array_equal(tp_m,proof['tp_m']), f'Native TP flags drift: {name}')
                filtered={k:v[keep] for k,v in pred.items()}
                after=self._process_batch(filtered,gt)
                stable=classes[keep]!=TARGET
                # Other classes are not part of the intervention. Keep their
                # original flags even if a sort tie among them is reordered.
                for k,v in [('tp',tp_b),('tp_m',tp_m)]: after[k][stable]=v[keep][stable]
                updates[name]={**old,'conf':np.asarray(old['conf'])[keep].tolist(),
                               'pred_cls':classes[keep].tolist(),'tp_box':after['tp'].astype(int).tolist(),
                               'tp_mask':after['tp_m'].astype(int).tolist(),
                               'mask_fp50_type':np.asarray(old['mask_fp50_type'])[keep].tolist()}
                traces[name]=[{'rival':int(classes[j]),'score_target':float(old['conf'][k]),'score_rival':float(old['conf'][j]),
                               'was_mask_tp50':bool(tp_m[k,0]),'was_box_tp50':bool(tp_b[k,0])} for k,j in removed.items()]

        def get_stats(self): return {}
        def print_results(self): pass
    return Capture


def score(records):
    flat=flatten(records)
    out={c:{} for c in HOLES}
    for key in ('mask','box'):
        ap=ap_per_class(flat[f'tp_{key}'],flat['conf'],flat['pred_cls'],flat['target_cls'])
        for c in HOLES:
            rank=list(ap[6]).index(c)
            x=flat['pred_cls']==c
            s=flat['conf'][x]; tp=flat[f'tp_{key}'][x,0]
            out[c][key]={'ap50_95':float(ap[5][rank].mean()),'ap50':float(ap[5][rank,0]),
                         'at_iou_50':{str(t):{'tp':int(((s>=t)&tp).sum()),'fp':int(((s>=t)&~tp).sum())} for t in SCORES}}
    return out


def summarize(ref, updates, traces, arm):
    base=score(ref); edited=score({**ref,**updates})
    for c in HOLES:
        h=base[c]['mask']
        require(abs(h['ap50_95']-HISTORICAL[arm][c])<=.0025,'Historical AP did not replay')
        a=h['at_iou_50']['0.25']
        require((a['tp'],a['fp'])==EXPECTED[arm][c],'Historical high-score counts differ')
    require(base[1]['mask']['at_iou_50']==edited[1]['mask']['at_iou_50'], 'Single-hole TP/FP changed')
    drops=[v for seq in traces.values() for v in seq]; high=[r for r in drops if r['score_target']>=.25]
    return {'baseline':base,'filtered':edited,'suppressed_count':len(drops),'affected_images':len(updates),
            'suppressed_by_rival':dict(Counter(r['rival'] for r in drops)),
            'suppressed_at_25':{'tp':sum(r['was_mask_tp50'] for r in high),'fp':sum(not r['was_mask_tp50'] for r in high)},
            'mask_ap_delta_pp':{c:100*(edited[c]['mask']['ap50_95']-base[c]['mask']['ap50_95']) for c in HOLES},
            'box_ap_delta_pp':{c:100*(edited[c]['box']['ap50_95']-base[c]['box']['ap50_95']) for c in HOLES}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('metadata','bundle','weights','cache-dir','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    require(ultralytics.__version__=='8.4.96','Require pinned Ultralytics 8.4.96')
    for path,sha in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256)):
        require(_sha256(path)==sha,f'Bad hash: {path.name}')
    torch.set_num_threads(4); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    reports={}; evidence={}
    with TemporaryDirectory(prefix='auliya-bc-rival-filter-') as temp:
        root=Path(temp); data,names,expected=stage_c(a.metadata,a.bundle,root/'c_only')
        require((names[TARGET], *(names[k] for k in RIVALS))==('biji_berlubang_lebih_satu','biji_bertutul_tutul','biji_kulit_tanduk'), 'Wrong class mapping')
        for arm,digest in ARM_HASHES.items():
            pt=a.weights/f'auliya_bc_{arm}_last.pt'; require(_sha256(pt)==digest,f'Bad {arm} checkpoint hash')
            cache=json.loads((a.cache_dir/f'c_predictions_{arm}.json').read_text(encoding='utf-8'))
            ref=cache['records']
            require(set(ref)==expected and cache['arm']==arm and cache['checkpoint_sha256']==digest,'Wrong C reference')
            selected={k for k,r in ref.items() if potential(r)}
            updates={}; traces={}; seen=set()
            model=YOLO(str(pt),task='segment')
            require(model.model.frequency_arm==arm and model.model.model[-1].end2end, 'Wrong checkpoint output mode')
            print(f'{arm}: replaying {len(selected)} potential C scenes; others retained from cache',flush=True)
            model.val(validator=validator_for(ref,selected,updates,traces,seen),data=str(data),split='val',imgsz=640,
                      batch=8,device='cpu',workers=0,plots=False,save_json=False,save_txt=False,verbose=False,
                      project=str(root/'runs'),name=arm)
            require(seen==selected,'Selected C inventory not processed')
            reports[arm]=summarize(ref,updates,traces,arm)
            reports[arm]['potential_images']=len(selected)
            evidence[arm]=traces
            print(f"{arm}: AP delta {reports[arm]['mask_ap_delta_pp'][TARGET]:+.3f} pp",flush=True)
    report=dict(protocol='auliya-bc-hole-rival-filter-v1', scope='Full validation C (420 images), fixed post-hoc rule, not locked test.',
                training_executed=False,test_images_accessed=False,checkpoint_sha256=ARM_HASHES,
                class_names={c:names[c] for c in (0,1,2,8)}, target_class=TARGET, rival_classes=RIVALS,
                rules='Numerically identical box coordinates; strict higher rival confidence; no replacement label or threshold search.',
                per_arm=reports, removals=evidence)
    _write_json(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!='removals'},indent=2))


if __name__=='__main__':
    main()
