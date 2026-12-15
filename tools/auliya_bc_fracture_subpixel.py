"""Compare binary, midpoint and true-logit contours without changing the mask cutoff."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics
from skimage.measure import find_contours
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops

from auliya_bc_fracture_edge_probe import METHODS, grouped_views, per_view, score_edge, summarize
from auliya_bc_fracture_mask_transfer import largest_contour, stage_bc, validator_for
from auliya_bc_hole_fp_audit import ARM_HASHES, METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require
from auliya_bc_hole_fp_sources import BOX_IOU, CONF


REPRESENTATIONS=('binary','midpoint','logit')


def signed_crop(logits, support, midpoint):
    yy,xx=np.where(support)
    if not len(xx):
        return None
    x1,x2,y1,y2=xx.min(),xx.max()+1,yy.min(),yy.max()+1
    require(support[y1:y2,x1:x2].all(),'Expected rectangular native box support')
    raw=logits[y1:y2,x1:x2].copy()
    positive=(raw>0).astype(np.uint8)
    n,labels,stats,_=cv2.connectedComponentsWithStats(positive,connectivity=8)
    if n<2:
        return None
    component=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    if midpoint:
        field=np.where(labels==component,1.,-1.)
    else:
        field=raw
        other=(positive>0)&(labels!=component)
        field[other]*=-1
    padded=np.pad(field,1,mode='edge')
    # Mirror the magnitude with a negative sign just outside the box. This
    # fixes outer-box crossings at the common half-cell edge for both fields.
    for edge in (padded[0],padded[-1],padded[:,0],padded[:,-1]):
        edge[:]=-np.maximum(np.abs(edge),1e-10)
    return padded,np.array([x1,y1],dtype=float),n-1


def level_contour(logits, support, midpoint):
    signed=signed_crop(logits,support,midpoint)
    if signed is None:
        return None
    values,offset,components=signed
    found=find_contours(values,0.,fully_connected='high')
    if not found:
        return None
    xy=[p[:,::-1]+offset-.5 for p in found if len(p)>=4]
    if not xy:
        return None
    def area(p):
        return .5*abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))
    poly=max(xy,key=area)
    return poly,components


def native_outline(poly, shape, gt):
    h,w=gt['ori_shape']
    ih,iw=gt['imgsz']
    gh,gw=shape
    (ry,rx),(px,py)=gt['ratio_pad']
    return ((poly*[iw/gw,ih/gh]-[px,py])/[rx,ry]).clip(0,[w,h])


def readout(frame,row,native_binary,fields,gt):
    logits,support=fields
    binary,n_binary=largest_contour(native_binary)
    midpoint=level_contour(logits,support,True)
    logit=level_contour(logits,support,False)
    if binary is None or midpoint is None or logit is None:
        return None
    shapes=dict(binary=binary,midpoint=native_outline(midpoint[0],logits.shape,gt),logit=native_outline(logit[0],logits.shape,gt))
    x,y,right,bottom=row['bounds']
    w0,h0=right-x,bottom-y
    h,w=frame.shape[:2]
    vertices=np.concatenate(list(shapes.values()))
    lower=np.floor(np.minimum([x,y],vertices.min(0))).astype(int).clip(0,[w,h])
    upper=np.ceil(np.maximum([right,bottom],vertices.max(0)+1)).astype(int).clip(0,[w,h])
    x1,y1=lower
    x2,y2=upper
    canvas=frame[y1:y2,x1:x2].copy()
    evaluated={}
    for k,poly in shapes.items():
        p,score=score_edge(canvas,poly-lower)
        rubric=(p*(upper-lower)+lower-[x,y])/[w0,h0]
        evaluated[k]=per_view(row,rubric,score)
    if not all(r['eligible_edge_points'] for r in evaluated.values()):
        return None
    require(midpoint[1]==logit[1],'Contour modes changed signed-grid components')
    return dict(supports=evaluated,native_binary_components=n_binary,grid_components=logit[1],grid_shape=list(logits.shape))


def capture_for(selected, cache, rows, reference):
    def probe(entry,frame,row,native,fields,gt):
        require(entry==reference[row['id']],'Previous predicted endpoint did not reproduce exactly')
        return readout(frame,row,native,fields,gt)

    base=validator_for(selected,cache,rows,mask_probe=probe)

    class Capture(base):
        def postprocess(self,preds):
            proto=preds[0][1] if isinstance(preds[0],tuple) else preds[1]
            processed=DetectionValidator.postprocess(self,preds[0])
            shape=[4*x for x in proto.shape[2:]]
            for i,pred in enumerate(processed):
                coeff=pred.pop('extra')
                binary=self.process(proto[i],coeff,pred['bboxes'],shape=shape)
                pred['masks']=binary
                high=torch.nonzero(pred['conf']>=CONF,as_tuple=False).flatten()
                fields={}
                if high.numel():
                    c,h,w=proto[i].shape
                    raw=(coeff[high]@proto[i].float().view(c,-1)).reshape(-1,h,w)
                    ratios=pred['bboxes'].new_tensor([[w/shape[1],h/shape[0],w/shape[1],h/shape[0]]])
                    box_support=ops.crop_mask(torch.ones_like(raw),pred['bboxes'][high]*ratios)>0
                    require(torch.equal((raw>0)&box_support,binary[high].bool()),'Raw logits changed native zero-cutoff masks')
                    fields={int(j):(raw[k].cpu().numpy(),box_support[k].cpu().numpy()) for k,j in enumerate(high)}
                pred['probe_fields']=fields
            return processed

    return Capture


def compare(rows):
    families=defaultdict(list)
    for r in rows:
        families[r['family']].append(r)
    report={}
    for group in ('B','C','pooled'):
        target=[g for g in families.values() if group=='pooled' or g[0]['group']==group]
        usable=[g for g in target if all(r['subpixel'] is not None for r in g)]
        views=[r for g in usable for r in g]
        supports={k:[r['subpixel']['supports'][k] for r in views] for k in REPRESENTATIONS}
        stats={k:summarize(grouped_views(v)) for k,v in supports.items()}
        diffs={}
        for x,y in (('binary','midpoint'),('midpoint','logit')):
            diffs[f'{y}_minus_{x}']={cue:{name:100*(stats[y]['metrics'][cue][name]-stats[x]['metrics'][cue][name])
                                   if stats[x]['metrics'][cue][name] is not None and stats[y]['metrics'][cue][name] is not None else None
                                   for name in ('mean_peak_zone_hit','visible_vs_not_visible_concordance')} for cue in METHODS}
        right={k:{s:sum(abs(v['metrics']['contour']['peak']-.5)<1e-6 for v in vs if v['broken']==s) for s in ('yes','no')}
               for k,vs in supports.items()}
        report[group]=dict(families=len(target),complete=len(usable),views=len(views),
                           native_grid_component_count_differences=sum(r['subpixel']['native_binary_components']!=
                               r['subpixel']['grid_components'] for r in views),
                           grid_shapes=dict(Counter('x'.join(map(str,r['subpixel']['grid_shape'])) for r in views)),
                           endpoint=stats,delta_pp=diffs,right_angle_peaks=right)
    return report


def run(a):
    require(ultralytics.__version__=='8.4.96','Wrong Ultralytics version')
    for p,d in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256),(a.checkpoint,ARM_HASHES['HAAR'])):
        require(_sha256(p)==d,f'Wrong input hash: {p.name}')
    ref=json.loads(a.grid_reference.read_text(encoding='utf-8'))
    oracle=json.loads(a.oracle_reference.read_text(encoding='utf-8'))
    cache=json.loads(a.c_cache.read_text(encoding='utf-8'))
    require(ref['protocol']=='auliya-bc-haar-fracture-mask-grid-control-v1' and ref['scope']=='B/C only' and
            ref['checkpoint_sha256']==cache['checkpoint_sha256']==ARM_HASHES['HAAR'] and cache['arm']=='HAAR' and
            ref['oracle_reference_sha256']==_sha256(a.oracle_reference) and ref['matched_reference_exact'] is True and
            ref['training_executed'] is False and ref['test_images_accessed'] is False and
            ref['confidence']==CONF and ref['box_iou']==BOX_IOU,'Wrong frozen mask comparison')
    old={r['id']:{k:v for k,v in r.items() if k not in ('grid_shape','grid_controlled_supports')} for r in ref['rows']}
    chosen=[r for r in oracle['views'] if r['id'] in old]
    require(len(chosen)==len(old)==25 and len({r['family'] for r in chosen})==19 and
            a.output.resolve() not in {p.resolve() for p in (a.grid_reference,a.oracle_reference,a.c_cache)},'Wrong cohort/output')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    result=[]
    with TemporaryDirectory(prefix='auliya-bc-subpixel-cue-') as temp:
        root=Path(temp)
        idx=stage_bc(a.metadata,a.bundle,root)
        require(set(cache['records'])==set(idx['C'].values()),'Wrong C inventory')
        for group in ('B','C'):
            selected=defaultdict(list)
            for r in chosen:
                if r['group']==group:
                    selected[idx[group][r['source']]].append(r)
            captured={}
            model=YOLO(str(a.checkpoint),task='segment')
            require(model.model.frequency_arm=='HAAR' and model.model.model[-1].end2end,'Wrong model')
            print(f'{group}: comparing native and zero-level contours on {len(selected)} reviewed photos',flush=True)
            model.val(validator=capture_for(selected,cache['records'] if group=='C' else None,captured,old),
                      data=str(root/f'{group}.yaml'),split='val',imgsz=640,batch=8,device='cpu',workers=0,
                      plots=False,save_json=False,save_txt=False,verbose=False,project=str(root/'runs'),name=group)
            require(set(captured)==set(selected),'A reviewed B/C photo was skipped')
            result.extend(r for items in captured.values() for r in items)
    require(len(result)==len(old) and all('subpixel' in r and {k:v for k,v in r.items() if k!='subpixel'}==old[r['id']]
            for r in result),'Incomplete or changed native endpoint')
    out=dict(protocol='auliya-bc-haar-fracture-subpixel-v1',scope='B/C only',training_executed=False,
             test_images_accessed=False,thresholds_changed=False,logit_cutoff=0.,native_binary_parity=True,
             previous_endpoint_exact=True,grid_reference_sha256=_sha256(a.grid_reference),
             by_group=compare(result),rows=result)
    _write_json(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('metadata','bundle','checkpoint','c-cache','oracle-reference','grid-reference','output'):
        p.add_argument('--'+key,type=Path,required=True)
    run(p.parse_args())
