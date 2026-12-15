"""Region-oriented annotation feasibility audit on frozen same-class B/C pairs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from auliya_bc_fracture_native_patches import native_crops, stable
from auliya_bc_fracture_patch_scan import scan
from auliya_bc_fracture_same_class import known_views, read_marks
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


CUES=('lab_chroma_spread','haar_detail')


def bc(path,protocol):
    r=json.loads(path.read_text(encoding='utf-8'))
    require(r['protocol']==protocol and r['scope']=='B/C only' and
            r['training_executed'] is False and r['test_images_accessed'] is False,'Invalid review source')
    return r


def paired_rows(matched,oracle,prior_scan,blind_key,ratings):
    old=known_views(oracle,prior_scan)
    fresh=read_marks(ratings,blind_key['rows'])
    sources={r['blind_id']:r for r in old+fresh}
    details={r['id']:r for r in matched['rows']}
    selected=[]
    for i,p in enumerate(matched['pairs'],1):
        for side,state in (('visible','yes'),('not_visible','no')):
            key=p[side+'_id']
            src,r=sources[key],details[key]
            require(src['crop_sha256']==r['crop_sha256'] and src['family']==r['family']==p[side] and
                    src['state']==r['state']==state,'Pair does not preserve the native review crop')
            selected.append(dict(src,old_id=key,pair=i,expected_state=state))
    require(len(selected)==len({r['family'] for r in selected})==10,'Wrong frozen five-pair cohort')
    ordered=sorted(selected,key=lambda r:stable('region:'+r['object_id']))
    return [dict(r,blind_id=f'T{i:02d}') for i,r in enumerate(ordered,1)]


def expanded_rows(patch_key,prior_regions,matched):
    used={r['family'] for r in prior_regions['rows']}
    lineage={f:frozenset(p['consolidated_families']) for p in matched['rows'] for f in p['consolidated_families']}
    excluded=set().union(*(lineage.get(f,{f}) for f in used))
    chosen=[]
    for r in sorted(patch_key['rows'],key=lambda v:stable('region-expansion:'+v['object_id'])):
        if r['family'] in excluded:
            continue
        excluded.update(lineage.get(r['family'],{r['family']}))
        chosen.append(dict(r,old_id=r['blind_id'],pair=None,expected_state='yes',blind_id=f'U{len(chosen)+1:02d}'))
    require(len(chosen)==19 and len({r['family'] for r in chosen})==19,'Unexpected expansion cohort')
    return chosen


def render(cases,out):
    for start in range(0,len(cases),4):
        page=cases[start:start+4]
        board=np.full((352*((len(page)+1)//2),1380,3),248,np.uint8)
        for i,(r,img,_) in enumerate(page):
            x0,y0=690*(i%2),352*(i//2)
            h,w=img.shape[:2]
            scale=300/max(h,w)
            small=cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_NEAREST)
            ph,pw=small.shape[:2]
            x,y = x0+12,y0+37
            g=x+320
            board[y:y+ph,x:x+pw]=small
            grid=small.copy()
            for tick in range(1,10):
                xx,yy=round(pw*tick/10),round(ph*tick/10)
                cv2.line(grid,(xx,0),(xx,ph-1),(255,255,255),1,cv2.LINE_AA)
                cv2.line(grid,(0,yy),(pw-1,yy),(255,255,255),1,cv2.LINE_AA)
                cv2.putText(board,str(tick*10),(g+xx-7,y-5),cv2.FONT_HERSHEY_SIMPLEX,.37,(0,0,0),1,cv2.LINE_AA)
                cv2.putText(board,str(tick*10),(g+pw+5,y+yy+4),cv2.FONT_HERSHEY_SIMPLEX,.37,(0,0,0),1,cv2.LINE_AA)
            board[y:y+ph,g:g+pw]=cv2.addWeighted(small,.7,grid,.3,0)
            cv2.putText(board,r['blind_id']+' native',(x,y-13),cv2.FONT_HERSHEY_SIMPLEX,.68,(16,16,16),1,cv2.LINE_AA)
            cv2.rectangle(board,(x0,y0),(x0+689,y0+351),(200,200,200),1)
        require(cv2.imwrite(str(out/f'region_blind_{1+start//4:02d}.png'),board),'Could not save photo panel')


def validate_mark(mark):
    kind=mark['kind']
    require(kind in ('exposed_face','edge_only','not_visible','uncertain') and mark['note'].strip(),'Invalid manual annotation')
    pts=np.asarray(mark['xy'],dtype=float)
    require((kind=='exposed_face' and len(pts)>=3) or (kind=='edge_only' and len(pts)>=2) or
            (kind in ('not_visible','uncertain') and not len(pts)),'Wrong geometry for the review state')
    require(not len(pts) or (pts.ndim==2 and pts.shape[1]==2 and np.isfinite(pts).all() and
                           ((pts>=0)&(pts<=1)).all()),'Out-of-crop annotation coordinate')
    if kind=='exposed_face':
        require(cv2.contourArea(pts.astype(np.float32))>0,'Empty annotated face area')
    return pts


def region_mask(points,shape):
    h,w=shape
    target=np.zeros(shape,np.uint8)
    p=np.rint(points*[w,h]).astype(np.int32)
    cv2.fillPoly(target,[p],1)
    return target.astype(bool)


def window_metrics(draw,target,cue):
    peak=max(w['metrics'][cue] for w in draw.values())
    maxima=[w for w in draw.values() if abs(w['metrics'][cue]-peak)<=1e-8]
    h,w=target.shape
    hit,cover=[],[]
    for r in maxima:
        l,t,x2,y2=r['window']
        x=int((l+x2)/2)
        y=int((t+y2)/2)
        hit.append(0<=x<w and 0<=y<h and target[y,x])
        a,b,c,d=np.clip(r['window'],0,[w,h,w,h])
        cover.append(int(target[b:d,a:c].sum())/int(target.sum()))
    return dict(peak_center_in_face=sum(hit)/len(hit),mean_fraction_face_covered=float(np.mean(cover)),peak_count=len(maxima))


def evaluate(cases,marks):
    rows=[]
    for r,rgb,mask in cases:
        mark=marks[r['blind_id']]
        points=validate_mark(mark)
        entry=dict(id=r['blind_id'],pair=r['pair'],family=r['family'],group=r['group'],cls=r['cls'],
                   expected_state=r['expected_state'],mark=mark)
        if mark['kind']=='exposed_face':
            raw=region_mask(points,mask.shape)
            target=raw&(mask>0)
            require(raw.any() and target.any(),'Region must overlap the target bean')
            draw=scan(rgb,mask)
            entry.update(face_pixels=int(target.sum()),within_bean=float(target.sum()/raw.sum()),
                         fraction_of_bean=float(target.sum()/mask.sum()),windows=len(draw),
                         metrics={k:window_metrics(draw,target,k) for k in CUES})
        rows.append(entry)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare')
    extend=sub.add_parser('prepare-extension')
    score=sub.add_parser('score')
    for cmd in (prepare,extend,score):
        for k in ('metadata','bundle','output'):
            cmd.add_argument('--'+k,type=Path,required=True)
    for k in ('matched','oracle','prior-scan','blind-key','visibility'):
        prepare.add_argument('--'+k,type=Path,required=True)
    for k in ('matched','patch-key','prior-region-key'):
        extend.add_argument('--'+k,type=Path,required=True)
    for k in ('region-key','marks'):
        score.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    require(_sha256(a.metadata)==METADATA_SHA256 and _sha256(a.bundle)==PILOT_SHA256,'Wrong B/C inputs')
    cv2.setNumThreads(1)
    base=dict(protocol='auliya-bc-fracture-region-pilot-v1',scope='B/C only',training_executed=False,test_images_accessed=False)
    if a.command=='prepare':
        rows=paired_rows(bc(a.matched,'auliya-bc-fracture-same-class-v1'),bc(a.oracle,'auliya-bc-fracture-edge-cue-v1'),
                         bc(a.prior_scan,'auliya-bc-native-fracture-blind-scan-v1'),bc(a.blind_key,'auliya-bc-fracture-same-class-v1'),a.visibility)
        a.output.mkdir(parents=True,exist_ok=False)
        with ZipFile(a.metadata) as meta,ZipFile(a.bundle) as z:
            render(list(native_crops(meta,z,rows)),a.output)
        _write_json(a.output/'unblind_key.json',dict(base,rows=rows,matched_sha256=_sha256(a.matched)))
    elif a.command=='prepare-extension':
        old=bc(a.prior_region_key,base['protocol'])
        require(old['matched_sha256']==_sha256(a.matched),'Wrong regional pilot match anchor')
        chosen=expanded_rows(bc(a.patch_key,'auliya-bc-native-fracture-patches-v1'),old,
                             bc(a.matched,'auliya-bc-fracture-same-class-v1'))
        a.output.mkdir(parents=True,exist_ok=False)
        with ZipFile(a.metadata) as meta,ZipFile(a.bundle) as z:
            render(list(native_crops(meta,z,chosen)),a.output)
        _write_json(a.output/'unblind_key.json',dict(base,rows=chosen,phase='visible_family_extension',
                    prior_regions_sha256=_sha256(a.prior_region_key),patch_key_sha256=_sha256(a.patch_key),matched_sha256=_sha256(a.matched)))
    else:
        key=bc(a.region_key,base['protocol'])
        annotations=json.loads(a.marks.read_text(encoding='utf-8'))
        n=19 if key.get('phase')=='visible_family_extension' else 10
        require(set(annotations)=={r['blind_id'] for r in key['rows']} and len(annotations)==n,'Incomplete coordinates')
        with ZipFile(a.metadata) as meta,ZipFile(a.bundle) as z:
            result=evaluate(native_crops(meta,z,key['rows']),annotations)
        faces=[r for r in result if r['mark']['kind']=='exposed_face']
        stats={k:{v:float(np.mean([r['metrics'][k][v] for r in faces])) if faces else None
                  for v in ('peak_center_in_face','mean_fraction_face_covered')} for k in CUES}
        overview={s:dict(Counter(r['mark']['kind'] for r in result if r['expected_state']==s)) for s in ('yes','no')}
        out=dict(base,phase=key.get('phase','matched_pilot'),detector_inference=False,thresholds_changed=False,marks_sha256=_sha256(a.marks),
                 key_sha256=_sha256(a.region_key),counts=overview,face_count=len(faces),face_alignment=stats,rows=result)
        _write_json(a.output,out)
        print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))


if __name__=='__main__':
    main()
