"""Test whether the fixed fracture cues transfer from oracle to frozen Haar masks."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import box_iou

from auliya_bc_defect_visibility import EXPECTED_COUNTS, inventory
from auliya_bc_fracture_edge_probe import METHODS, crop_for, grouped_views, per_view, score_edge, summarize
from auliya_bc_haar_hole_visual import original_box
from auliya_bc_hole_fp_audit import ARM_HASHES, METADATA_SHA256, PILOT_SHA256, _archive_paths, _sha256, _write_json, require
from auliya_bc_hole_fp_sources import BOX_IOU, CONF, SparseLoader
from auliya_bc_paired_holes import match


def stage_bc(metadata, bundle, root):
    indexes={'B':{},'C':{}}
    with ZipFile(metadata) as meta, ZipFile(bundle) as archive:
        contract=json.loads(archive.read('development/development_contract.json'))
        require(contract['groups']=={'train':'B','val':'C','held_out':'A'}, 'Wrong source split')
        for source,group in inventory(meta):
            image,label=_archive_paths(source,group)
            for member,kind in ((image,'images'),(label,'labels')):
                name=Path(member).name
                dest=root/group/kind/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(member) as f,dest.open('xb') as g:
                    shutil.copyfileobj(f,g)
            indexes[group][source]=Path(image).name
    require(all(len(indexes[g])==n for g,n in EXPECTED_COUNTS.items()) and not (root/'A').exists(), 'Wrong staged scope')
    for group in indexes:
        yaml=root/f'{group}.yaml'
        yaml.write_text(f'path: {json.dumps(root.as_posix())}\ntrain: B/images\nval: {group}/images\nnames: '
                        f'{json.dumps(contract["names"])}\n',encoding='utf-8')
    return indexes


def to_native_mask(mask, imgsz, original_shape, ratio_pad):
    ih,iw = imgsz
    h,w = original_shape
    (ry,rx),(px,py) = ratio_pad
    nh,nw = round(h*ry),round(w*rx)
    px,py = int(px),int(py)
    require(px>=0 and py>=0 and nh+py<=ih and nw+px<=iw,'Invalid mask inverse letterbox')
    # SegmentationValidator normally produces prototype-grid masks. Use nearest
    # neighbors for their binary support instead of interpolating a new cutoff.
    binary=(np.asarray(mask)>0).astype(np.uint8)
    model=cv2.resize(binary,(iw,ih),interpolation=cv2.INTER_NEAREST)
    src=model[py:py+nh,px:px+nw]
    return cv2.resize(src,(w,h),interpolation=cv2.INTER_NEAREST)


def matched_annotation(raw_poly, gt):
    raw_box=np.r_[raw_poly.min(0),raw_poly.max(0)]
    native = original_box(gt['bboxes'].numpy(),gt['ratio_pad'])
    iou = box_iou(torch.tensor(raw_box[None],dtype=torch.float32),torch.tensor(native,dtype=torch.float32))[0].numpy()
    order=np.argsort(-iou)
    require(len(order)>0 and iou[order[0]]>.97 and (len(order)==1 or iou[order[1]]<.94),
            'Native polygon is not associated uniquely with a validator annotation')
    return int(order[0])


def largest_contour(binary):
    contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contours=[p[:,0,:] for p in contours if len(p)>=3 and cv2.contourArea(p)>0]
    return (max(contours,key=cv2.contourArea),len(contours)) if contours else (None,0)


def measure_supports(frame, row, truth_poly, predicted, grid_oracle=None):
    poly,n_contours=largest_contour(predicted)
    if poly is None:
        return None
    shapes={'oracle':truth_poly,'predicted':poly}
    if grid_oracle is not None:
        grid_poly,_=largest_contour(grid_oracle)
        if grid_poly is None:
            return None
        shapes['grid_oracle']=grid_poly
    x,y,x2,y2 = row['bounds']
    w0,h0=x2-x,y2-y
    h,w=frame.shape[:2]
    # A shared native canvas contains both polygons. Avoid clipping predicted
    # edges at the oracle crop border, which would create artificial corners.
    x0,y0,x1,y1=np.r_[np.minimum([x,y],poly.min(0)),np.maximum([x2,y2],poly.max(0)+1)].clip(0,[w,h,w,h])
    if grid_oracle is not None:
        x0,y0,x1,y1=np.r_[np.minimum([x0,y0],grid_poly.min(0)),np.maximum([x1,y1],grid_poly.max(0)+1)].clip(0,[w,h,w,h])
    canvas=frame[y0:y1,x0:x1].copy()
    evaluated={}
    for kind,shape in shapes.items():
        pts,val=score_edge(canvas,shape-[x0,y0])
        # Project both peaks back onto the original rubric's zone grid.
        rubric=(pts*[x1-x0,y1-y0]+[x0-x,y0-y])/[w0,h0]
        evaluated[kind]=per_view(row,rubric,val)
    if not all(r['eligible_edge_points'] for r in evaluated.values()):
        return None
    return evaluated,n_contours


def validator_for(selected, cache, rows_out, grid_reference=None, mask_probe=None):
    class Capture(SegmentationValidator):
        def get_dataloader(self,path,batch):
            return SparseLoader(super().get_dataloader(path,batch),set(selected),full_batches=True)

        def update_metrics(self,preds,batch):
            for i,pred in enumerate(preds):
                path=Path(batch['im_file'][i])
                name=path.name
                if name not in selected:
                    continue
                require(name not in rows_out,f'Duplicate selected photo: {name}')
                gt=self._prepare_batch(i,batch)
                cf=pred['conf'].numpy()
                if cache is not None:
                    old=cache[name]
                    require(np.array_equal(pred['cls'].numpy(),old['pred_cls']) and
                            np.array_equal(gt['cls'].numpy(),old['target_cls']) and
                            np.allclose(cf,old['conf'],atol=1e-6,rtol=0),f'Frozen C output drift: {name}')
                    cf=np.asarray(old['conf'])
                high=np.flatnonzero(cf>=CONF)
                ious=box_iou(gt['bboxes'],pred['bboxes'][high]).numpy()
                assigned=match(ious,BOX_IOU)
                frame=cv2.imread(str(path),cv2.IMREAD_COLOR)
                require(frame is not None and frame.shape[:2]==tuple(gt['ori_shape']),f'Bad native frame: {name}')
                labels=[x.split() for x in (path.parent.parent/'labels'/f'{path.stem}.txt').read_text().splitlines() if x.strip()]
                result=[]
                for r in selected[name]:
                    _,crop_poly=crop_for(frame,labels,r)
                    raw_poly=crop_poly+np.asarray(r['bounds'][:2])
                    g=matched_annotation(raw_poly,gt)
                    require(int(gt['cls'][g].item())==r['cls'],f'Annotation class drift: {name}')
                    row=dict(id=r['id'],family=r['family'],group=r['group'],cls=r['cls'],state=r['broken'])
                    if g not in assigned:
                        result.append(dict(row,status='no_high_conf_box_match'))
                        continue
                    q=int(high[assigned[g]])
                    mask=to_native_mask(pred['masks'][q].numpy(),gt['imgsz'],gt['ori_shape'],gt['ratio_pad'])
                    measure=measure_supports(frame,r,raw_poly,mask)
                    status='usable' if measure is not None else 'empty_or_unsupported_mask'
                    entry=dict(row,status=status,predicted_score=float(cf[q]),predicted_class=int(pred['cls'][q].item()),
                               matched_box_iou=float(ious[g,assigned[g]]),**(
                                   dict(supports=measure[0],mask_components=measure[1]) if measure is not None else {}))
                    if grid_reference is not None:
                        require(entry==grid_reference[r['id']] and status=='usable',f'Prior mask transfer changed: {name}')
                        oracle_low=gt['masks'][g].numpy()
                        require(oracle_low.shape==tuple(pred['masks'][q].shape),f'Oracle and prediction grids differ: {name}')
                        gt_grid=to_native_mask(oracle_low,gt['imgsz'],gt['ori_shape'],gt['ratio_pad'])
                        control=measure_supports(frame,r,raw_poly,mask,gt_grid)
                        entry.update(grid_shape=list(oracle_low.shape),
                                     grid_controlled_supports=control[0] if control is not None else None)
                    if mask_probe is not None:
                        entry['subpixel']=mask_probe(entry,frame,r,mask,pred['probe_fields'][q],gt)
                    result.append(entry)
                rows_out[name]=result

        def get_stats(self):
            return {}

        def print_results(self):
            pass
    return Capture


def compare(rows, original):
    by_family = {}
    for r in rows:
        by_family.setdefault(r['family'],[]).append(r)
    eligible = {r['family'] for r in original if r['eligible']}
    paired = {k for k,g in by_family.items() if k in eligible and all(r['status']=='usable' for r in g)}
    cohorts={k:grouped_views([r['supports'][k] for r in rows if r['family'] in paired]) for k in ('oracle','predicted')}
    tables={}
    for group in ('B','C','pooled'):
        chosen = [r for r in original if group=='pooled' or r['group']==group]
        base = {r['family']:r for r in chosen}
        included={k for k in paired if k in base}
        cuts = {k:[r for r in v if r['family'] in included] for k,v in cohorts.items()}
        summaries={k:summarize(v) for k,v in cuts.items()}
        hits={k:{r['family']:r['metrics'] for r in v if r['state']=='yes'} for k,v in cuts.items()}
        transitions={}
        for cue in METHODS:
            delta=np.asarray([hits['predicted'][f][cue]['hit']-hits['oracle'][f][cue]['hit'] for f in hits['oracle']])
            transitions[cue]=dict(predicted_better=int((delta>1e-9).sum()),same=int((np.abs(delta)<=1e-9).sum()),
                                  predicted_worse=int((delta<-1e-9).sum()))
        tables[group]=dict(candidates=dict(Counter(r['state'] for r in chosen if r['eligible'])),
                           paired_states=dict(Counter(base[k]['state'] for k in included)),
                           missed_states=dict(Counter(base[k]['state'] for k in base if base[k]['eligible'] and k not in included)),
                           view_status=dict(Counter(r['status'] for r in rows if r['family'] in base)),
                           paired=summaries,positive_family_transitions=transitions)
    return tables


def compare_grid(rows):
    by_family={}
    for r in rows:
        by_family.setdefault(r['family'],[]).append(r)
    kinds=('oracle','grid_oracle','predicted')
    output={}
    for g in ('B','C','pooled'):
        target=[members for members in by_family.values() if g=='pooled' or members[0]['group']==g]
        eligible=[members for members in target if all(v['grid_controlled_supports'] is not None for v in members)]
        views=[v for members in eligible for v in members]
        support={k:[v['grid_controlled_supports'][k] for v in views] for k in kinds}
        scores={k:summarize(grouped_views(support[k])) for k in kinds}
        deltas={}
        for left,right in (('oracle','grid_oracle'),('grid_oracle','predicted')):
            deltas[f'{right}_minus_{left}']={}
            for cue in METHODS:
                one=scores[left]['metrics'][cue]
                two=scores[right]['metrics'][cue]
                deltas[f'{right}_minus_{left}'][cue]={k:100*(two[k]-one[k]) if one[k] is not None and two[k] is not None else None
                    for k in ('mean_peak_zone_hit','visible_vs_not_visible_concordance')}
        right_angle={k:{state:dict(views=sum(v['broken']==state for v in vs),
                                  near_right_angle_peak=sum(abs(v['metrics']['contour']['peak']-.5)<1e-6
                                                          for v in vs if v['broken']==state))
                        for state in ('yes','no')} for k,vs in support.items()}
        output[g]=dict(families=len(target),complete=len(eligible),views=len(views),
                       grid_shape_counts=dict(Counter('x'.join(map(str,v['grid_shape'])) for v in views)),
                       endpoint=scores,delta_pp=deltas,right_angle_peaks=right_angle)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('metadata','bundle','checkpoint','c-cache','oracle-reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--grid-control-reference',type=Path,help='Reproduce prior matched mask audit and add stride-grid oracle')
    a=parser.parse_args()
    require(ultralytics.__version__=='8.4.96','Wrong Ultralytics version')
    for p,expected in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256),(a.checkpoint,ARM_HASHES['HAAR'])):
        require(_sha256(p)==expected,f'Mismatched input: {p.name}')
    ref=json.loads(a.oracle_reference.read_text(encoding='utf-8'))
    cache=json.loads(a.c_cache.read_text(encoding='utf-8'))
    require(ref['protocol']=='auliya-bc-fracture-edge-cue-v1' and ref['scope']=='B/C only' and
            ref['training_executed'] is False and ref['test_images_accessed'] is False and
            cache['arm']=='HAAR' and cache['checkpoint_sha256']==ARM_HASHES['HAAR'],'Wrong oracle reference or Haar cache')
    eligible={f['family'] for f in ref['families'] if f['eligible']}
    chosen=[r for r in ref['views'] if r['family'] in eligible]
    require(len(eligible)==39 and chosen and a.output.resolve()!=a.oracle_reference.resolve(),'Wrong comparison cohort or output path')
    grid_reference=None
    if a.grid_control_reference is not None:
        baseline=json.loads(a.grid_control_reference.read_text(encoding='utf-8'))
        require(baseline['protocol']=='auliya-bc-haar-fracture-mask-transfer-v1' and baseline['scope']=='B/C only' and
                baseline['checkpoint_sha256']==ARM_HASHES['HAAR'] and baseline['oracle_reference_sha256']==_sha256(a.oracle_reference) and
                baseline['training_executed'] is False and baseline['test_images_accessed'] is False and
                baseline['confidence']==CONF and baseline['box_iou']==BOX_IOU and a.output.resolve()!=a.grid_control_reference.resolve(),
                'Wrong transfer reference or output path')
        blocked={r['family'] for r in baseline['rows'] if r['status']!='usable'}
        grid_reference={r['id']:r for r in baseline['rows'] if r['family'] not in blocked}
        chosen=[r for r in chosen if r['id'] in grid_reference]
        require(len({r['family'] for r in chosen})==19 and len(chosen)==len(grid_reference),'Wrong prior complete pairs')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    results=[]
    with TemporaryDirectory(prefix='auliya-fracture-bc-mask-') as temp:
        root=Path(temp)
        indexes=stage_bc(a.metadata,a.bundle,root)
        require(set(cache['records'])==set(indexes['C'].values()),'Wrong frozen C inventory')
        for group in ('B','C'):
            photos={}
            for r in chosen:
                if r['group']==group:
                    photos.setdefault(indexes[group][r['source']],[]).append(r)
            out={}
            model=YOLO(str(a.checkpoint),task='segment')
            require(model.model.frequency_arm=='HAAR' and model.model.model[-1].end2end,'Wrong model')
            print(f'{group}: replaying batches for {len(photos)} authorized reviewed photos',flush=True)
            model.val(validator=validator_for(photos,cache['records'] if group=='C' else None,out,grid_reference),
                      data=str(root/f'{group}.yaml'),split='val',imgsz=640,batch=8,device='cpu',workers=0,plots=False,
                      save_json=False,save_txt=False,verbose=False,project=str(root/'runs'),name=group)
            require(set(out)==set(photos),'Not all reviewed images were processed')
            results.extend(r for v in out.values() for r in v)
    require(len(results)==len(chosen) and {r['id'] for r in results}=={r['id'] for r in chosen},'Incomplete object cohort')
    out=dict(scope='B/C only',training_executed=False,test_images_accessed=False,thresholds_changed=False,
             checkpoint_sha256=ARM_HASHES['HAAR'],oracle_reference_sha256=_sha256(a.oracle_reference),
             confidence=CONF,box_iou=BOX_IOU,rows=results)
    if grid_reference is None:
        out.update(protocol='auliya-bc-haar-fracture-mask-transfer-v1',by_group=compare(results,ref['families']))
    else:
        out.update(protocol='auliya-bc-haar-fracture-mask-grid-control-v1',by_group=compare_grid(results),
                   prior_transfer_sha256=_sha256(a.grid_control_reference),matched_reference_exact=True)
    _write_json(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))


if __name__=='__main__':
    main()
