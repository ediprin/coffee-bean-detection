"""Replay all C validation detections and attribute hole mask AP to TP/FP streams."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import ap_per_class, box_iou, compute_ap

from auliya_bc_paired_holes import ARM_HASHES, HOLES, METADATA_SHA256, PILOT_SHA256, _archive_paths, _sha256, _write_json, require


HISTORICAL = {'RGB': (.11684534001304119, .16371968382054970),
              'AF2': (.07590096521027906, .16923946297273457),
              'HAAR': (.15032605905315616, .17155504447362108)}
FACTORS = ('tp_count', 'tp_scores', 'fp_count', 'fp_scores')
IOU_LEVELS = tuple(round(.50 + .05*i,2) for i in range(10))
CONF_LEVELS = (.001, .05, .25)


def stage_c(metadata, bundle, root):
    """Only extract group C JPEGs and labels. The validator cannot reach A or B."""
    with ZipFile(metadata) as meta, ZipFile(bundle) as src:
        reader = csv.DictReader(meta.read('metadata/split_manifest_v4.csv').decode('utf-8-sig').splitlines())
        keys = sorted(f"{r['split']}/images/{Path(r['file']).with_suffix('.jpg').name}"
                      for r in reader if r['kelompok']=='C' and r['var']=='V5')
        contract = json.loads(src.read('development/development_contract.json'))
        require(len(keys)==len(set(keys))==420 and contract['groups']=={'train':'B','val':'C','held_out':'A'}, 'Wrong C inventory')
        names = contract['names']
        expected=set()
        for key in keys:
            for entry in _archive_paths(key,'C'):
                dest=root/Path(entry).relative_to('development')
                dest.parent.mkdir(parents=True,exist_ok=True)
                with src.open(entry) as f, dest.open('xb') as g:
                    shutil.copyfileobj(f,g)
                if dest.suffix=='.jpg': expected.add(dest.name)
    # 'train' is required by the YAML schema, but can only resolve to C.
    yaml=root/'data.yaml'
    yaml.write_text(f'path: {json.dumps(root.as_posix())}\ntrain: val/images\nval: val/images\nnames: {json.dumps(names)}\n', encoding='utf-8')
    require(len(expected)==420 and not (root/'test').exists(),'C staging failed')
    return yaml,names,expected


def capture_validator(records, expected):
    class Capture(SegmentationValidator):
        def update_metrics(self, preds, batch):
            super().update_metrics(preds,batch)
            stats=self.metrics.stats
            for i,pred in enumerate(preds):
                name=Path(batch['im_file'][i]).name
                require(name in expected and name not in records, 'Unexpected C image')
                k=i-len(preds)
                bp=DetectionValidator._prepare_batch(self,i,batch)
                classes=stats['pred_cls'][k].astype(int)
                targets=stats['target_cls'][k].astype(int)
                cause=['not_a_hole_fp']*len(classes)
                need=np.flatnonzero(np.isin(classes,HOLES) & ~stats['tp_m'][k][:,0])
                if len(need):
                    overlap=box_iou(bp['bboxes'],pred['bboxes'][need]).numpy()
                    for col,j in enumerate(need):
                        same=targets==classes[j]
                        if (overlap[same,col]>=.50).any():
                            cause[j]='same_class_box_overlap'
                        elif (overlap[~same,col]>=.50).any():
                            cause[j]='other_class_box_overlap'
                        else:
                            cause[j]='no_box_overlap_at_50'
                records[name]={'conf':stats['conf'][k].tolist(),'pred_cls':classes.tolist(),'target_cls':targets.tolist(),
                               'tp_box':stats['tp'][k].astype(int).tolist(),'tp_mask':stats['tp_m'][k].astype(int).tolist(),
                               'mask_fp50_type':cause}
    return Capture


def replay(data, names, expected, checkpoint, arm, project):
    model=YOLO(str(checkpoint),task='segment')
    require(model.model.frequency_arm==arm,'Wrong checkpoint arm')
    records={}
    result=model.val(validator=capture_validator(records,expected),data=str(data),split='val',imgsz=640,
                     batch=8,device='cpu',workers=0,plots=False,save_json=False,save_txt=False,
                     project=str(project),name=arm,verbose=False)
    require(set(records)==expected and list(result.names.values())==names,'C validation inventory or classes changed')
    native={t:{int(c):scores.tolist() for c,scores in zip(m.ap_class_index,m.all_ap,strict=True)}
            for t,m in [('box',result.box),('mask',result.seg)]}
    return {'arm':arm,'checkpoint_sha256':ARM_HASHES[arm],'native_ap':native,'records':records}


def flatten(records):
    seq=list(records.values())
    matrices={k:np.concatenate([np.asarray(r[k],dtype=bool).reshape(-1,10) for r in seq]) for k in ('tp_mask','tp_box')}
    return {**matrices, **{k:np.concatenate([np.asarray(r[k]) for r in seq]) for k in
                           ('conf','pred_cls','target_cls','mask_fp50_type')}}


def ap_stream(tp_scores, fp_scores, support):
    scores=np.concatenate((tp_scores,fp_scores))
    if not len(scores): return 0.
    labels=np.arange(len(scores))<len(tp_scores)
    n=np.cumsum(labels[np.argsort(-scores)])
    return float(compute_ap(n/support, n/np.arange(1,len(n)+1))[0])


def resample_scores(scores, n):
    """Replace count while keeping an empirical score distribution fixed."""
    if n==0: return np.empty(0)
    require(len(scores)>0,'Cannot resample an empty score distribution')
    s=np.sort(scores)
    return s[np.floor((np.arange(n)+.5)*len(s)/n).astype(int)]


def hybrid(base, alt, support, original, replacement):
    """Shapley accounting over TP count/score and FP count/score, per mask IoU."""
    values={}; endpoint_drift=[]; empty_fallback=[]
    for bits in product((0,1),repeat=4):
        aps=[]
        for k,(streams_b,streams_a) in enumerate(zip(base,alt,strict=True)):
            arms=(streams_b,streams_a)
            streams=[]
            for group,(pick_n,pick_s) in enumerate(((bits[0],bits[1]),(bits[2],bits[3]))):
                n=len(arms[pick_n][group]); s=arms[pick_s][group]
                if n and not len(s):
                    # There is no empirical distribution in an empty arm.
                    # Use the count donor and surface where score attribution is not identified.
                    empty_fallback.append((bits,k,group)); s=arms[pick_n][group]
                streams.append(resample_scores(s,n))
            aps.append(ap_stream(*streams,support))
        if not any(bits) or all(bits):
            exact=np.asarray(replacement if all(bits) else original)
            endpoint_drift.append(float(np.max(np.abs(np.asarray(aps)-exact))))
            aps=exact.tolist()
        values[bits]=float(np.mean(aps))
    effects={}
    for i,f in enumerate(FACTORS):
        result=0.
        for bits,v in values.items():
            if bits[i]: continue
            winning=tuple(1 if j==i else b for j,b in enumerate(bits))
            n=sum(bits)
            result+=math.factorial(n)*math.factorial(3-n)/math.factorial(4)*(values[winning]-v)
        effects[f]=100*result
    gain=100*(values[(1,1,1,1)]-values[(0,0,0,0)])
    require(abs(sum(effects.values())-gain)<1e-8,'Shapley sum drift')
    # Both orders of swapping entire streams; avoids quantile resampling and
    # offers a sensitivity check on the four-factor within-stream accounting.
    grouped_tp=50*((values[(1,1,0,0)]-values[(0,0,0,0)])+(values[(1,1,1,1)]-values[(0,0,1,1)]))
    return dict(delta_ap_pp=gain, four_parts_pp=effects,
                grouped_two_stream_parts_pp={'tp':grouped_tp,'fp':gain-grouped_tp},
                true_positive_part_pp=effects['tp_count']+effects['tp_scores'],
                false_positive_part_pp=effects['fp_count']+effects['fp_scores'],
                max_hybrid_endpoint_reorder_drift_pp=100*max(endpoint_drift),
                empty_distribution_fallbacks=len(empty_fallback),
                hybrid_ap={'rgb_tp_rgb_fp':100*values[(0,0,0,0)],'alternate_tp_rgb_fp':100*values[(1,1,0,0)],
                           'rgb_tp_alternate_fp':100*values[(0,0,1,1)],'alternate_tp_alternate_fp':100*values[(1,1,1,1)]})


def analyze(arms,names):
    out={names[c]:{'arms':{},'attribution_vs_rgb':{}} for c in HOLES}; streams={}
    for arm,data in arms.items():
        flat=flatten(data['records']); streams[arm]={}
        chk=ap_per_class(flat['tp_mask'],flat['conf'],flat['pred_cls'],flat['target_cls'])
        for c in HOLES:
            n=int(np.sum(flat['target_cls']==c)); require(n=={0:61,1:68}[c],'Wrong validation class count')
            p=flat['pred_cls']==c
            conf=flat['conf'][p]; t=flat['tp_mask'][p]
            tp_matrix=np.asarray(data['native_ap']['mask'][str(c)])
            require(np.allclose(tp_matrix,chk[5][list(chk[6]).index(c)],atol=1e-8,rtol=0),'Rebuilt AP differs from native replay')
            delta=100*(float(tp_matrix.mean())-HISTORICAL[arm][c])
            require(abs(delta)<=.25,f'Historical endpoint drift > 0.25 pp for {arm} class {c}: {delta:.3f} pp')
            streams[arm][c]=[(conf[t[:,j]], conf[~t[:,j]]) for j in range(10)]
            lev={}
            for iou in (.50,.75,.95):
                i=IOU_LEVELS.index(iou); lev[str(iou)]={}
                for s in CONF_LEVELS:
                    tp=(conf>=s)&t[:,i]; fp=(conf>=s)&~t[:,i]
                    lev[str(iou)][str(s)]={'tp':int(tp.sum()),'fp':int(fp.sum())}
                    if iou==.50:
                        lev[str(iou)][str(s)]['fp_type']=dict(Counter(flat['mask_fp50_type'][p][fp].tolist()))
            out[names[c]]['arms'][arm]={'gt':n,'mask_ap50_95':float(tp_matrix.mean()),'mask_ap50':float(tp_matrix[0]),
                    'box_ap50_95':float(np.mean(data['native_ap']['box'][str(c)])), 'historical_drift_pp':delta,
                    'n_predictions':len(conf),'threshold_counts':lev,
                    'median_tp50_score':float(np.median(conf[t[:,0]])) if t[:,0].any() else None,
                    'median_fp50_score':float(np.median(conf[~t[:,0]])) if (~t[:,0]).any() else None}
    for c in HOLES:
        for arm in ('AF2','HAAR'):
            out[names[c]]['attribution_vs_rgb'][arm]=hybrid(streams['RGB'][c],streams[arm][c],
                out[names[c]]['arms']['RGB']['gt'],arms['RGB']['native_ap']['mask'][str(c)],arms[arm]['native_ap']['mask'][str(c)])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('metadata','bundle','weights','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--from-cache', action='store_true', help='Recompute analysis using the three verified C replay files beside output')
    a=p.parse_args()
    require(ultralytics.__version__=='8.4.96','Require pinned Ultralytics 8.4.96')
    for path,sha in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256)):
        require(_sha256(path)==sha,f'Bad hash: {path.name}')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='auliya-bc-holes-') as work:
        work=Path(work); root=work/'c_only'; data,names,expected=stage_c(a.metadata,a.bundle,root)
        arms={}
        for arm,sha in ARM_HASHES.items():
            ckpt=a.weights/f'auliya_bc_{arm}_last.pt'; require(_sha256(ckpt)==sha,f'Bad {arm} hash')
            cache=a.output.parent/f'c_predictions_{arm}.json'
            if a.from_cache:
                arm_data=json.loads(cache.read_text(encoding='utf-8'))
                require(arm_data['arm']==arm and arm_data['checkpoint_sha256']==sha and
                        set(arm_data['records'])==expected,'Cached C predictions or checkpoint changed')
                print(f'REUSE {arm}: verified checkpoint and C inventory',flush=True)
            else:
                print(f'REPLAY {arm}: 420 C images, inference only',flush=True)
                arm_data=replay(data,names,expected,ckpt,arm,work/'runs')
                _write_json(cache,arm_data)
            arms[arm]=arm_data
        # Normalise JSON object keys for consistent analysis of new or saved streams.
        arms={arm:json.loads(json.dumps(value)) for arm,value in arms.items()}
        out=dict(protocol='auliya-bc-hole-fp-audit-v1',evaluation_split='C validation, all 420 images',
                 test_images_accessed=False,training_executed=False,checkpoint_sha256=ARM_HASHES,
                 note='Shapley score-stream attribution is descriptive; TP count includes localization/class/IoU, not causal model transplantation.',
                 by_class=analyze(arms,names))
        _write_json(a.output,out)
        print(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
