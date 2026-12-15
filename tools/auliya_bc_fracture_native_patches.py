"""Paired native-pixel texture probe: visible fracture vs controls on the same bean."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from auliya_bc_defect_visibility import inventory
from auliya_bc_fracture_edge_probe import crop_for
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _archive_paths, _sha256, _write_json, require


COLS='ABCDEFGHIJ'
ROLES=('fracture','intact_edge','seam','shadow')
FEATURES=('haar_detail','orientation_dispersion','lab_chroma_spread')


def stable(key):
    return hashlib.sha256(('fracture-local-pairs-v1:'+key).encode()).hexdigest()


def selected_families(ref):
    eligible={f['family'] for f in ref['families'] if f['eligible'] and f['state']=='yes'}
    groups=defaultdict(list)
    for v in ref['views']:
        if v['family'] in eligible:
            groups[v['family']].append(v)
    require(len(groups)==22,'Wrong visible-fracture cohort')
    rows=[min(v,key=lambda x:stable(x['object_id'])) for v in groups.values()]
    rows.sort(key=lambda x:stable(x['object_id']))
    return [dict(r,blind_id=f'P{i:02d}') for i,r in enumerate(rows,1)]


def native_crops(meta,bundle,rows):
    allowed=set(inventory(meta))
    for row in rows:
        require((row['source'],row['group']) in allowed,'Photo outside verified B/C inputs')
        im,lab=_archive_paths(row['source'],row['group'])
        frame=cv2.imdecode(np.frombuffer(bundle.read(im),np.uint8),cv2.IMREAD_COLOR)
        require(frame is not None,'Could not decode authorized image')
        labels=[x.split() for x in bundle.read(lab).decode('utf-8').splitlines() if x.strip()]
        roi,poly=crop_for(frame,labels,row)
        mask=np.zeros(roi.shape[:2],np.uint8)
        cv2.fillPoly(mask,[np.rint(poly).astype(np.int32)],1)
        yield row,roi,mask


def render(cases,out):
    for start in range(0,len(cases),6):
        page=cases[start:start+6]
        board=np.full((265*((len(page)+1)//2),1050,3),248,np.uint8)
        for i,(r,img,_) in enumerate(page):
            x0,y0=525*(i%2),265*(i//2)
            h,w=img.shape[:2]
            sc=207/max(h,w)
            small=cv2.resize(img,(max(1,round(w*sc)),max(1,round(h*sc))),interpolation=cv2.INTER_NEAREST)
            hh,ww=small.shape[:2]
            a,b=x0+10,y0+35
            c=a+266
            board[b:b+hh,a:a+ww]=small
            board[b:b+hh,c:c+ww]=small
            cv2.putText(board,r['blind_id']+' clean',(a,b-13),cv2.FONT_HERSHEY_SIMPLEX,.59,(15,15,15),1,cv2.LINE_AA)
            grid=board[b:b+hh,c:c+ww].copy()
            for step in range(1,10):
                cv2.line(grid,(ww*step//10,0),(ww*step//10,hh-1),(249,249,249),1)
                cv2.line(grid,(0,hh*step//10),(ww-1,hh*step//10),(249,249,249),1)
            board[b:b+hh,c:c+ww]=cv2.addWeighted(small,.62,grid,.38,0)
            for step,letter in enumerate(COLS):
                cv2.putText(board,letter,(c+round(ww*(step+.12)/10),b-4),cv2.FONT_HERSHEY_SIMPLEX,.34,(0,0,0),1,cv2.LINE_AA)
                cv2.putText(board,str(step+1),(c+ww+4,b+round(hh*(step+.65)/10)),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,0),1,cv2.LINE_AA)
            cv2.rectangle(board,(x0,y0),(x0+524,y0+264),(205,205,205),1)
        require(cv2.imwrite(str(out/f'patch_blind_{1+start//6:02d}.png'),board),'Could not render crop panel')


def cell_window(cell, shape):
    h,w=shape
    require(len(cell)>=2 and cell[0] in COLS and cell[1:].isdigit() and 1<=int(cell[1:])<=10,'Bad patch grid coordinate')
    cx=(COLS.index(cell[0])+.5)*w/10
    cy=(int(cell[1:])-.5)*h/10
    side=max(6,round(.20*max(h,w)))
    x,y=int(np.floor(cx-side/2)),int(np.floor(cy-side/2))
    return x,y,x+side,y+side


def positive_overlap(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])


def feature_planes(rgb,mask):
    lab=cv2.cvtColor(rgb.astype(np.float32)/255.,cv2.COLOR_BGR2LAB)
    lum=(lab[:,:,0]/100.).copy()
    scale=max(1,round(max(lum.shape)/96))
    bands=[]
    for s in (scale,2*scale):
        smooth=cv2.blur(lum,(2*s+1,2*s+1),borderType=cv2.BORDER_REFLECT_101)
        p=cv2.copyMakeBorder(smooth,s,s,s,s,cv2.BORDER_REFLECT_101)
        dx=p[s:-s,2*s:]-p[s:-s,:-2*s]
        dy=p[2*s:,s:-s]-p[:-2*s,s:-s]
        bands.append(np.hypot(dx,dy))
    valid=cv2.erode(mask,np.ones((8*scale+1,8*scale+1),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    lx=cv2.Sobel(lum,cv2.CV_32F,1,0,ksize=3)
    ly=cv2.Sobel(lum,cv2.CV_32F,0,1,ksize=3)
    return np.mean(bands,axis=0),lx,ly,lab[:,:,1:],valid


def patch_values(window, planes):
    level,dx,dy,ab,valid=planes
    h,w=valid.shape
    x0,y0,x1,y1=window
    bounds=np.clip(window,0,[w,h,w,h])
    x,y,r,b=bounds
    roi=np.s_[y:b,x:r]
    ok=valid[roi]
    area=(x1-x0)*(y1-y0)
    support=int(ok.sum())
    if support<max(32,.25*area):
        return None
    xx,yy=dx[roi][ok],dy[roi][ok]
    a,b,c=float(np.mean(xx*xx)),float(np.mean(yy*yy)),float(np.mean(xx*yy))
    orientation=1-np.hypot(a-b,2*c)/max(a+b,1e-12) if a+b>1e-12 else 0.
    chroma=np.diff(np.quantile(ab[roi][ok],[.25,.75],axis=0),axis=0)[0]
    return dict(eligible_fraction=support/area,haar_detail=float(np.quantile(level[roi][ok],.75)),
                orientation_dispersion=float(orientation),lab_chroma_spread=float(np.linalg.norm(chroma)))


def evaluate(cases, markings):
    results=[]
    for r,roi,mask in cases:
        notes=markings[r['blind_id']]
        require(notes['note'].strip(),f'Missing marking note for {r["blind_id"]}')
        windows={k:cell_window(notes[k].strip().upper(),mask.shape) for k in ROLES if notes[k].strip() not in ('','-')}
        f=feature_planes(roi,mask)
        patches={k:patch_values(w,f) for k,w in windows.items()}
        paired={}
        for k in ROLES[1:]:
            if k not in windows or 'fracture' not in windows:
                status='not_marked'
            elif positive_overlap(windows['fracture'],windows[k]):
                status='overlap'
            elif patches['fracture'] is None or patches[k] is None:
                status='insufficient_inside_mask'
            else:
                status='paired'
            paired[k]=dict(status=status)
            if status=='paired':
                paired[k]['deltas']={cue:patches['fracture'][cue]-patches[k][cue] for cue in FEATURES}
        results.append(dict(id=r['blind_id'],family=r['family'],group=r['group'],cls=r['cls'],annotations=notes,
                            windows=windows,patches=patches,pairs=paired))
    return results


def summary(results):
    report={}
    for g in ('B','C','pooled'):
        rows=[r for r in results if r['group']==g or g=='pooled']
        comps={}
        for k in ROLES[1:]:
            v=[r['pairs'][k] for r in rows]
            scored=[a['deltas'] for a in v if a['status']=='paired']
            metrics={}
            for cue in FEATURES:
                d=np.array([r[cue] for r in scored])
                metrics[cue]=dict(wins=int((d>1e-8).sum()),ties=int((np.abs(d)<=1e-8).sum()),
                                  losses=int((d<-1e-8).sum()),median_delta=float(np.median(d)) if len(d) else None)
            comps[k]=dict(status=dict(Counter(r['status'] for r in v)),metrics=metrics)
        # Combine controls per family, not per patch, and retain denominators.
        combined={}
        for cue in FEATURES:
            d=[np.median([v['deltas'][cue] for v in r['pairs'].values() if v['status']=='paired']) for r in rows
               if any(v['status']=='paired' for v in r['pairs'].values())]
            d=np.asarray(d)
            combined[cue]=dict(families=len(d),wins=int((d>1e-8).sum()),ties=int((np.abs(d)<=1e-8).sum()),losses=int((d<-1e-8).sum()))
        report[g]=dict(reviewed_families=len(rows),controls=comps,median_control_per_family=combined)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare')
    score=sub.add_parser('score')
    for cmd in (prepare,score):
        for k in ('metadata','bundle','output'):
            cmd.add_argument('--'+k,type=Path,required=True)
    prepare.add_argument('--reference',type=Path,required=True)
    score.add_argument('--key',type=Path,required=True)
    score.add_argument('--ratings',type=Path,required=True)
    args=parser.parse_args()
    require(_sha256(args.metadata)==METADATA_SHA256 and _sha256(args.bundle)==PILOT_SHA256,'Wrong B/C input')
    cv2.setNumThreads(1)
    if args.command=='prepare':
        ref=json.loads(args.reference.read_text(encoding='utf-8'))
        require(ref['protocol']=='auliya-bc-fracture-edge-cue-v1' and ref['scope']=='B/C only' and
                ref['training_executed'] is False and ref['test_images_accessed'] is False,'Wrong fracture reference')
        rows=selected_families(ref)
        args.output.mkdir(parents=True,exist_ok=False)
        with ZipFile(args.metadata) as meta,ZipFile(args.bundle) as bundle:
            render(list(native_crops(meta,bundle,rows)),args.output)
        _write_json(args.output/'unblind_key.json',dict(protocol='auliya-bc-native-fracture-patches-v1',scope='B/C only',
                    training_executed=False,test_images_accessed=False,ref_sha256=_sha256(args.reference),rows=rows))
        print(f'{len(rows)} native crop families prepared for blinded patch marking.')
    else:
        data=json.loads(args.key.read_text(encoding='utf-8'))
        require(data['protocol']=='auliya-bc-native-fracture-patches-v1' and data['scope']=='B/C only' and
                data['training_executed'] is False and data['test_images_accessed'] is False,'Wrong crop key')
        with args.ratings.open(encoding='utf-8-sig',newline='') as f:
            ratings=list(csv.DictReader(f))
        marks={r['id']:r for r in ratings}
        rows=data['rows']
        require(len(marks)==len(ratings)==len(rows)==22 and set(marks)=={r['blind_id'] for r in rows} and
                len({r['family'] for r in rows})==22,'Wrong marked crop records')
        with ZipFile(args.metadata) as meta,ZipFile(args.bundle) as bundle:
            result=evaluate(native_crops(meta,bundle,rows),marks)
        out=dict(protocol=data['protocol'],scope='B/C only',training_executed=False,test_images_accessed=False,
                 thresholds_changed=False,key_sha256=_sha256(args.key),ratings_sha256=_sha256(args.ratings),
                 summary=summary(result),rows=result)
        _write_json(args.output,out)
        print(json.dumps(out['summary'],indent=2))


if __name__=='__main__':
    main()
