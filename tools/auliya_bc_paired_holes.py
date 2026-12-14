"""Frozen B→C hole attribution: common GTs, and identical raw anchors / GT crops."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import ultralytics
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import process_mask

from coffee_detector.analysis.auliya_robusta_preflight import METADATA_SHA256, _sha256
from coffee_detector.experiments.prepare_auliya_official_fold import PILOT_SHA256, _archive_paths
from coffee_detector.experiments.run_auliya_robusta_frequency import _write_json


ARM_HASHES = {
    'RGB': '85b9b459fcd5079de3c27f8b897a4bd0c7160efa96bea25957c5eadd4d617ed3',
    'AF2': 'c8b526f3516709592beeeeda3215d1248611d6a9e300e41f38cd12cb2866027e',
    'HAAR': '61da128c6f90ee345f1cebf67b255ac7714711d6fb355e650922694120d465ad',
}
HOLES = (0, 1)  # multiple, single
BOX_IOU = .50
NATIVE_CUTS = {'native_001': .001, 'native_25': .25}
MODES = ['shared_anchor', *NATIVE_CUTS]


def require(value, why):
    if not value:
        raise RuntimeError(why)


def match(ious, floor=BOX_IOU):
    if not ious.size:
        return {}
    valid = ious >= floor
    r, c = linear_sum_assignment(np.where(valid, min(ious.shape)+1+ious, 0), maximize=True)
    return {int(i): int(j) for i, j in zip(r, c, strict=True) if valid[i, j]}


def views(metadata, bundle):
    with ZipFile(metadata) as meta, ZipFile(bundle) as z:
        rows = csv.DictReader(meta.read('metadata/split_manifest_v4.csv').decode('utf-8-sig').splitlines())
        entries = sorted(f"{r['split']}/images/{Path(r['file']).with_suffix('.jpg').name}" for r in rows
                         if r['kelompok']=='C' and r['var']=='V5')
        contract = json.loads(z.read('development/development_contract.json'))
        require(len(entries)==len(set(entries))==420 and contract['groups']=={'train':'B','val':'C','held_out':'A'},
                'Expected the frozen development C inventory')
        yield contract['names']
        for key in entries:
            ip, lp = _archive_paths(key, 'C')
            yx = [line.split() for line in z.read(lp).decode().splitlines() if line.strip()]
            y = np.asarray([int(r[0]) for r in yx])
            if not np.isin(y, HOLES).any():
                continue  # No image pixels read for non-target scenes.
            im = cv2.imdecode(np.frombuffer(z.read(ip), np.uint8), cv2.IMREAD_COLOR)
            require(im is not None, 'Could not decode group C image')
            h, w = im.shape[:2]
            new_w, new_h = round(w*640/max(w,h)), round(h*640/max(w,h))
            px, py = (640-new_w)//2, (640-new_h)//2
            frame = np.full((640,640,3), 114, dtype=np.uint8)
            frame[py:py+new_h, px:px+new_w] = cv2.resize(im, (new_w,new_h), interpolation=cv2.INTER_LINEAR)
            polys = [np.asarray(r[1:],dtype=np.float32).reshape(-1,2)*[new_w,new_h]+[px,py] for r in yx]
            boxes = torch.tensor(np.asarray([[*p.min(0),*p.max(0)] for p in polys]), dtype=torch.float32)
            gt_masks = np.zeros((len(y),160,160),dtype=np.uint8)
            for j,poly in enumerate(polys):
                cv2.fillPoly(gt_masks[j],[np.rint(poly/4).astype(np.int32)],1)
            yield key, frame, y, boxes, gt_masks.astype(bool)


def build_stream(model, frames):
    with torch.inference_mode():
        (native, protos), raw = model(frames)
        branch = raw['one2one']
        head = model.model[-1]
        dense = head._inference(branch).transpose(1,2).float()
        # Confirm chosen dense path reconstructs full native box/class/coefficient output.
        require(torch.equal(head.postprocess(dense), native), 'Audit raw path differs from checkpoint output')
        require(protos.shape[-2:]==(160,160) and dense.shape[1]==8400, 'Unexpected prototypes or anchors')
    return native, protos, dense


def masks_iou(proto, coeff, crop_boxes, gt_masks):
    if not len(coeff):
        return np.empty(0)
    with torch.inference_mode():
        support = process_mask(proto, coeff, crop_boxes, (640,640)).numpy().astype(bool)
    return (support & gt_masks).sum((1,2)) / np.maximum((support | gt_masks).sum((1,2)),1)


def native_case(det, proto, gt, masks, cutoff):
    det = det[det[:,4]>=cutoff]
    # YOLO top-k may emit several classes for a single exact box; retain
    # its highest scoring entry, before geometry-only object assignment.
    _, first = np.unique(det[:,:4].numpy(),axis=0,return_index=True)
    det = det[np.sort(first)]
    overlap = box_iou(gt,det[:,:4]).numpy()
    matches = match(overlap)
    if not matches:
        return {}
    i, j = list(matches.keys()), list(matches.values())
    crops = masks_iou(proto,det[j,6:],gt[i],masks[i])
    own = masks_iou(proto,det[j,6:],det[j,:4],masks[i])
    return {k:{'top1':int(det[p,5]),'confidence':float(det[p,4]),
               'box_iou':float(overlap[k,p]),'same_roi_mask_iou':float(mi),'own_roi_mask_iou':float(oi)}
            for k,p,mi,oi in zip(i,j,crops,own,strict=True)}


def candidate_support(native, gt, labels):
    """Candidate availability, not AP or one-to-one matching."""
    spatial = box_iou(gt,native[:,:4]).numpy() >= BOX_IOU
    conf = native[:,4].numpy()
    y = native[:,5].long().numpy()
    outcome = {}
    for i in np.flatnonzero(np.isin(labels,HOLES)):
        correct = spatial[i] & (y==labels[i]); wrong = spatial[i] & (y!=labels[i])
        outcome[int(i)] = {'correct_max':float(conf[correct].max(initial=0.)),
                           'wrong_max':float(conf[wrong].max(initial=0.))}
    return outcome


def scene_rows(streams, sid, key, labels, gt, masks):
    # Choose identical anchors for the three arms by maximizing worst-arm box
    # overlap only. One-to-one competition includes the other GTs in the image.
    overlap = {a:box_iou(gt,s[2][sid,:,:4]).numpy() for a,s in streams.items()}
    common = match(np.minimum.reduce(list(overlap.values())))
    out = {j:dict(image=key,instance=j,label=int(c),shared_anchor={},native_001={},native_25={},candidate_support={})
           for j,c in enumerate(labels) if c in HOLES}
    ii = [i for i in common if i in out]; anchors = [common[i] for i in ii]
    for arm,(natives,protos,denses) in streams.items():
        d, proto = denses[sid],protos[sid]
        if ii:
            scores=d[anchors,4:25]
            quality=masks_iou(proto,d[anchors,25:],gt[ii],masks[ii])
            for i, an, score, mi in zip(ii,anchors,scores,quality,strict=True):
                out[i]['shared_anchor'][arm]={'anchor':an, 'top1':int(score.argmax()),
                    'pair_top1':int(score[:2].argmax()), 'pair_score':score[:2].tolist(),
                    'confidence':float(score.max()),'box_iou':float(overlap[arm][i,an]),
                    'same_roi_mask_iou':float(mi)}
        for setting, cutoff in NATIVE_CUTS.items():
            hits=native_case(natives[sid],proto,gt,masks,cutoff)
            for i in out.keys() & hits.keys():
                out[i][setting][arm]=hits[i]
        for i,value in candidate_support(natives[sid],gt,labels).items():
            out[i]['candidate_support'][arm]=value
    return list(out.values())


def summarize(rows, mode):
    common = [r for r in rows if set(r[mode])==set(ARM_HASHES)]
    joint_correct = [r for r in common if all(r[mode][arm]['top1']==r['label'] for arm in ARM_HASHES)]
    coverage = {a:sum(a in r[mode] for r in rows) for a in ARM_HASHES}
    if not common:
        return dict(n=len(rows),common=0,coverage=coverage)
    by_arm = {}
    def avg(rs,a,k): return float(np.mean([r[mode][a][k] for r in rs])) if rs else None
    for a in ARM_HASHES:
        values=[r[mode][a] for r in common]
        by_arm[a]=dict(correct=sum(v['top1']==r['label'] for v,r in zip(values,common,strict=True)),
                       confused_single_vs_multi=sum(v['top1'] in HOLES and v['top1']!=r['label'] for v,r in zip(values,common,strict=True)),
                       other_class=sum(v['top1'] not in HOLES for v in values),
                       same_roi_mask_iou=avg(common,a,'same_roi_mask_iou'),
                       same_roi_mask_iou_both_or_all_correct=avg(joint_correct,a,'same_roi_mask_iou'),
                       box_iou=avg(common,a,'box_iou'))
        if mode=='shared_anchor':
            by_arm[a]['forced_two_way_correct']=sum(v['pair_top1']==r['label'] for v,r in zip(values,common,strict=True))
        else:
            by_arm[a]['own_roi_mask_iou']=avg(common,a,'own_roi_mask_iou')
        delta = np.asarray([(r[mode][a]['top1']==r['label'])-(r[mode]['RGB']['top1']==r['label']) for r in common], dtype=int)
        by_arm[a]['vs_rgb']={'rescues':int((delta>0).sum()),'regressions':int((delta<0).sum())}
        if a != 'RGB':
            _, idx=np.unique([r['image'] for r in common],return_inverse=True)
            n=np.bincount(idx); g=np.bincount(idx,weights=delta)
            draws=np.random.default_rng(20261215).integers(0,len(n),(3000,len(n)))
            by_arm[a]['vs_rgb']['paired_descriptive_ci95_pp']=(100*np.quantile(g[draws].sum(1)/n[draws].sum(1),(.025,.975))).tolist()
    return dict(n=len(rows),common=len(common),coverage=coverage,all_arms_correct=len(joint_correct),arms=by_arm)


def support_summary(rows):
    out={}
    for a in ARM_HASHES:
        scores=[r['candidate_support'][a] for r in rows]
        out[a]={'n':len(scores), 'median_correct_max':float(np.median([v['correct_max'] for v in scores])),
                'correct_at_conf':{str(t):sum(v['correct_max']>=t for v in scores) for t in (.001,.05,.25)},
                'correct_candidate_outranks_wrong':sum(v['correct_max']>v['wrong_max'] for v in scores)}
    return out


def run(a):
    for path,expected in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256)):
        require(_sha256(path)==expected,f'Bad hash: {path.name}')
    require(ultralytics.__version__=='8.4.96','Require pinned Ultralytics 8.4.96')
    torch.set_num_threads(4); torch.set_num_interop_threads(1); cv2.setNumThreads(1)
    models = {}
    reader = views(a.metadata,a.bundle); names=next(reader)
    for arm,digest in ARM_HASHES.items():
        path=a.weights/f'auliya_bc_{arm}_last.pt'
        require(_sha256(path)==digest,f'Bad checkpoint hash for {arm}')
        y=YOLO(str(path),task='segment').model.eval()
        require(y.frequency_arm==arm and y.model[-1].end2end and list(y.names.values())==names,'Unexpected checkpoint endpoint')
        models[arm]=y
    buffer=[]; records=[]; seen=0
    def flush():
        if not buffer: return
        frames=torch.from_numpy(np.ascontiguousarray(np.stack([z[1] for z in buffer])[...,::-1].transpose(0,3,1,2))).float().div_(255)
        streams={a:build_stream(m,frames) for a,m in models.items()}
        for j,(key,_,labels,gt,mask) in enumerate(buffer): records.extend(scene_rows(streams,j,key,labels,gt,mask))
        buffer.clear()
    for value in reader:
        buffer.append(value); seen+=1
        if len(buffer)==a.batch: flush()
        if seen%10==0: print(f'C target scenes {seen}; collected {len(records)} objects',flush=True)
    flush()
    require(Counter(r['label'] for r in records)=={0:61,1:68},'Target cohort changed')
    cohorts={'both':records,**{names[c]:[r for r in records if r['label']==c] for c in HOLES}}
    out=dict(protocol='auliya-bc-paired-holes-v1',groups={'historical_train':'B','diagnostic':'C','held_out':'A'},
             training_executed=False,test_images_accessed=False,checkpoint_sha256=ARM_HASHES,target_scenes=seen,
             purpose='Frozen matched-object diagnostic, not a decomposition of AP/false positives; square 640 view, mask raster 160.',
             settings={'box_iou':BOX_IOU,'confidence':NATIVE_CUTS,'same_roi':'annotated box, cast identically into 160 grid'},
             outcomes={m:{k:summarize(rs,m) for k,rs in cohorts.items()} for m in MODES},
             candidate_support={k:support_summary(rs) for k,rs in cohorts.items()},rows=records)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    _write_json(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('metadata','bundle','weights','output'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--batch', type=int, default=2)
    run(p.parse_args())
