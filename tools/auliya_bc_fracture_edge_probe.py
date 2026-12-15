"""Fixed, family-weighted local contour/Haar probe on previously reviewed B/C crops."""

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
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _archive_paths, _sha256, _write_json, require


N = 256
SIZE = 192
METHODS = ('contour','haar','joint')


def uniform_contour(poly):
    poly = np.asarray(poly,dtype=np.float64)
    next_pt = np.roll(poly,-1,axis=0)
    length = np.linalg.norm(next_pt-poly,axis=1)
    good = length>1e-6
    require(good.sum()>=3,'Degenerate contour')
    poly,next_pt,length = poly[good],next_pt[good],length[good]
    cumulative = np.r_[0.,np.cumsum(length)]
    d = np.arange(N)*cumulative[-1]/N
    segment = np.searchsorted(cumulative,d,side='right')-1
    frac = (d-cumulative[segment])/length[segment]
    return poly[segment]+frac[:,None]*(next_pt[segment]-poly[segment])


def contour_cue(points):
    angles = []
    for offset in (8,16):
        u = points-np.roll(points,offset,axis=0)
        v = np.roll(points,-offset,axis=0)-points
        norm = np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
        angle = np.arccos(np.clip((u*v).sum(axis=1)/np.maximum(norm,1e-8),-1,1))/np.pi
        angles.append(angle)
    return np.mean(angles,axis=0)


def haar_cue(gray):
    band = []
    for s in (2,4):
        smooth = cv2.blur(gray,(2*s+1,2*s+1),borderType=cv2.BORDER_REFLECT_101)
        p = cv2.copyMakeBorder(smooth,s,s,s,s,cv2.BORDER_REFLECT_101)
        dx = p[s:-s,2*s:]-p[s:-s,:-2*s]
        dy = p[2*s:,s:-s]-p[:-2*s,s:-s]
        band.append(np.hypot(dx,dy)/np.sqrt(2.))
    return np.mean(band,axis=0,dtype=np.float32)


def score_edge(rgb, polygon):
    h,w = rgb.shape[:2]
    scale = SIZE/max(h,w)
    w2,h2 = max(1,round(w*scale)),max(1,round(h*scale))
    gray = (cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),(w2,h2),interpolation=cv2.INTER_LINEAR)
            .astype(np.float32)/255.)
    polygon = polygon*[w2/w,h2/h]
    mask = np.zeros(gray.shape,np.uint8)
    cv2.fillPoly(mask,[np.rint(polygon).astype(np.int32)],1)
    # Largest footprint reaches 8 px from a sample; include one pixel for interpolation.
    inside = cv2.erode(mask,np.ones((19,19),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    points = uniform_contour(polygon)
    direction = np.roll(points,-2,axis=0)-np.roll(points,2,axis=0)
    signed_area = (polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1)).sum()
    require(abs(signed_area)>0,'Empty polygon area')
    normal = np.c_[-direction[:,1],direction[:,0]]*np.sign(signed_area)
    normal = normal/np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-8)
    local = haar_cue(gray)
    strength = np.full(len(points),-1.)
    for depth in (.045,.070,.095):
        xy = (points+normal*(SIZE*depth)).astype(np.float32)
        x,y = xy[:,0,None],xy[:,1,None]
        support = cv2.remap(inside,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).ravel().astype(bool)
        val = cv2.remap(local,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).ravel()
        strength[support] = np.maximum(strength[support],val[support])
    valid = strength>=0
    ang = contour_cue(points)[valid]
    mag = strength[valid]
    return points[valid]/[w2,h2], dict(contour=ang,haar=mag,joint=np.sqrt(ang*mag))


def mark_zones(points):
    ix = np.clip((points*3).astype(int),0,2)
    inside = np.all((points>=0)&(points<=1),axis=1)
    return np.asarray(['TMB'[y]+'LCR'[x] if ok else 'outside' for (x,y),ok in zip(ix,inside,strict=True)])


def crop_rows(first, reread_key, ratings):
    with ratings.open(encoding='utf-8-sig',newline='') as f:
        marks={r['id']:r for r in csv.DictReader(f)}
    require(set(marks)=={r['blind_id'] for r in reread_key['rows']},'Wrong re-read ratings')
    rows = [dict(r,review='initial') for r in first['review_rows']]
    family0 = {r['family'] for r in rows}
    for r in reread_key['rows']:
        if r['role']!='new_family':
            continue
        z = marks[r['blind_id']]
        require(r['family'] not in family0,'Re-read repeated a first-pass family')
        rows.append(dict(r,review='fresh',id=r['blind_id'],broken={'ya':'yes','tidak':'no','ragu':'uncertain'}[z['broken_edge']],
                         broken_zone=z['zone']))
    require(len(rows)==71 and len({r['object_id'] for r in rows})==71 and len({r['family'] for r in rows})==54,
            'Wrong combined review population')
    return rows


def crop_for(frame, labels, row):
    x,y,x2,y2 = row['bounds']
    rgb = frame[y:y2,x:x2].copy()
    digest = hashlib.sha256(f'{rgb.shape}'.encode()+rgb.tobytes()).hexdigest()
    require(digest==row['crop_sha256'],'Photograph crop digest mismatch')
    label = labels[row['polygon']]
    require(int(label[0])==row['cls'],'Wrong annotation at crop position')
    h,w = frame.shape[:2]
    poly = np.asarray(label[1:],dtype=float).reshape(-1,2)*[w,h]-[x,y]
    return rgb,poly


def per_view(row, points, scores):
    if not len(points):
        return dict(row,eligible_edge_points=0,uniform_zone_hit=None,metrics={})
    positive = row['broken']=='yes'
    zones = mark_zones(points)
    hit = np.isin(zones,row['broken_zone'].split('+')) if positive else None
    metrics={}
    for k,v in scores.items():
        peak = v.max()
        peaks = np.flatnonzero(np.isclose(v,peak,rtol=0,atol=1e-10))
        metrics[k]=dict(peak=float(peak),hit=float(hit[peaks].mean()) if positive else None,
                        top_xy=points[peaks[0]].tolist(),top_zone=str(zones[peaks[0]]),ties=len(peaks))
    return dict(row,eligible_edge_points=len(points),uniform_zone_hit=float(hit.mean()) if positive else None,metrics=metrics)


def grouped_views(views):
    buckets=defaultdict(list)
    for v in views:
        buckets[v['family']].append(v)
    result=[]
    for key,v in buckets.items():
        states={r['broken'] for r in v}
        group={r['group'] for r in v}
        require(len(group)==1,'Unexpected B/C overlap in reviewed family')
        state=next(iter(states)) if len(states)==1 else 'conflict'
        eligible = state in ('yes','no') and all(r['eligible_edge_points']>0 for r in v)
        out=dict(family=key,group=next(iter(group)),state=state,views=len(v),eligible=eligible,
                 photo_ids=[r['id'] for r in v])
        if eligible:
            out['metrics']={k:dict(peak=float(np.mean([r['metrics'][k]['peak'] for r in v])),
                                   hit=float(np.mean([r['metrics'][k]['hit'] for r in v])) if state=='yes' else None)
                            for k in METHODS}
            out['uniform_zone_hit']=float(np.mean([r['uniform_zone_hit'] for r in v])) if state=='yes' else None
        result.append(out)
    return result


def mean(seq):
    return float(np.mean(seq)) if len(seq) else None


def concordance(p,n):
    diffs=np.asarray(p)[:,None]-n
    return float(((diffs>0).sum()+.5*(diffs==0).sum())/diffs.size) if diffs.size else None


def summarize(families):
    p=[r for r in families if r['eligible'] and r['state']=='yes']
    n=[r for r in families if r['eligible'] and r['state']=='no']
    metrics={}
    for k in METHODS:
        yes=[r['metrics'][k]['peak'] for r in p]
        no=[r['metrics'][k]['peak'] for r in n]
        metrics[k]=dict(mean_peak_zone_hit=mean([r['metrics'][k]['hit'] for r in p]),
                        median_peak_visible=float(np.median(yes)) if yes else None,
                        median_peak_not_visible=float(np.median(no)) if no else None,
                        visible_vs_not_visible_concordance=concordance(yes,no))
    wins={}
    for k in ('contour','haar'):
        d=np.asarray([r['metrics']['joint']['hit']-r['metrics'][k]['hit'] for r in p])
        wins[k]=dict(joint_better=int((d>1e-9).sum()),tie=int((np.abs(d)<=1e-9).sum()),joint_worse=int((d<-1e-9).sum()))
    return dict(family_count=len(families),visible=len(p),not_visible=len(n),
                exclusions=dict(Counter(r['state'] if r['state'] not in ('yes','no') else 'no_supported_edge'
                                        for r in families if not r['eligible'])),
                positive_families_with_no_eligible_point_in_marked_zone=sum(r['uniform_zone_hit']==0 for r in p),
                uniform_zone_hit=mean([r['uniform_zone_hit'] for r in p]),metrics=metrics,joint_paired_vs= wins)


def run(a):
    require(_sha256(a.metadata)==METADATA_SHA256 and _sha256(a.bundle)==PILOT_SHA256,'Wrong archives')
    first,key,second = [json.loads(path.read_text(encoding='utf-8')) for path in (a.first,a.reread_key,a.reread_result)]
    require(all(j['scope']=='B/C only' and j['test_images_accessed'] is False and j['training_executed'] is False
                for j in (first,key,second)) and key['anchor_sha256']==first['review_key_sha256'] and
            second['ratings_sha256']==_sha256(a.reread_ratings) and second['key_sha256']==_sha256(a.reread_key),
            'Wrong audit inputs')
    rows = crop_rows(first,key,a.reread_ratings)
    per_photo = defaultdict(list)
    for row in rows:
        per_photo[(row['source'],row['group'])].append(row)
    cv2.setNumThreads(1)
    views = []
    with ZipFile(a.metadata) as meta,ZipFile(a.bundle) as bundle:
        require(set(per_photo)<=set(inventory(meta)),'Found a non-B/C source')
        for (source,group),review in sorted(per_photo.items()):
            im,lab=_archive_paths(source,group)
            frame=cv2.imdecode(np.frombuffer(bundle.read(im),np.uint8),cv2.IMREAD_COLOR)
            require(frame is not None,'Bad B/C photograph')
            labels=[line.split() for line in bundle.read(lab).decode().splitlines() if line.strip()]
            for r in review:
                roi,polygon=crop_for(frame,labels,r)
                points,scores=score_edge(roi,polygon)
                views.append(per_view(r,points,scores))
    fam=grouped_views(views)
    out=dict(protocol='auliya-bc-fracture-edge-cue-v1',scope='B/C only',training_executed=False,
             test_images_accessed=False,thresholds_changed=False,crop_views=len(views),
             first_sha256=_sha256(a.first),reread_sha256=_sha256(a.reread_result),
             by_group={'pooled':summarize(fam),**{g:summarize([r for r in fam if r['group']==g]) for g in ('B','C')}},
             families=fam,views=views)
    _write_json(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k not in ('families','views')},indent=2))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    for name in ('metadata','bundle','first','reread-key','reread-ratings','reread-result','output'):
        arg.add_argument('--'+name,type=Path,required=True)
    run(arg.parse_args())
