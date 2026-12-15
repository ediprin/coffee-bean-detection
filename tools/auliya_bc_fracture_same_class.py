"""Blind B/C fracture extension with appearance-matched same-class families."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from auliya_bc_defect_visibility import LINK, family_components
from auliya_bc_fracture_native_patches import native_crops, render, stable
from auliya_bc_fracture_patch_scan import scan, score_outcome
from auliya_bc_haar_crop_provenance import compare as register_pair, extract_features
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


CLASSES = {6:'Biji Hitam Pecah',11:'Biji Pecah'}
CUES = ('lab_chroma_spread','haar_detail')
SCALES = np.array([15.,8.,8.,.35,.15,.5])
MATCH_RADIUS = .75


def blind_sample(key, ref):
    excluded={r['family'] for r in ref['families']}
    rows=[]
    for group in ('B','C'):
        for cls in CLASSES:
            stratum=[]
            for f,grouped in key['families'].items():
                if f in excluded:
                    continue
                current=[r for r in grouped if r['group']==group and r['cls']==cls]
                if current:
                    stratum.append(dict(min(current,key=lambda r:stable(r['object_id'])),family=f))
            require(len(stratum)>=8,'Not enough untouched families in this stratum')
            rows.extend(sorted(stratum,key=lambda r:stable('extension:'+r['family']))[:8])
    return [dict(r,blind_id=f'M{i:02d}') for i,r in enumerate(sorted(rows,key=lambda r:stable('blind:'+r['object_id'])),1)]


def variation_index(meta):
    lines=meta.read('metadata/split_manifest_v4.csv').decode('utf-8-sig').splitlines()
    return {(f"{r['split']}/images/{Path(r['file']).with_suffix('.jpg').name}",r['kelompok']):r['var']
            for r in csv.DictReader(lines) if (r['kelompok'],r['var']) in {('B','V3'),('B','V4'),('C','V5')}}


def coarse_appearance(rgb,mask):
    h,w=mask.shape
    # Color medians (not chroma spread) and whole silhouette, no local patch score.
    core=cv2.erode(mask,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    require(core.any(),'Empty appearance support')
    lab=cv2.cvtColor(rgb.astype(np.float32)/255.,cv2.COLOR_BGR2LAB)
    return np.r_[np.median(lab[core],axis=0),np.log(w/h),mask.mean(),np.log(max(h,w))].tolist()


def match_pairs(positive,negative):
    if not positive or not negative:
        return []
    left=np.asarray([r['appearance'] for r in positive])
    right=np.asarray([r['appearance'] for r in negative])
    d=np.sqrt(np.mean(((left[:,None,:]-right)/SCALES)**2,axis=-1))
    valid=d<=MATCH_RADIUS
    cost=np.where(valid,d,1+min(d.shape)*MATCH_RADIUS)
    x,y=linear_sum_assignment(cost)
    return [(positive[i],negative[j],float(d[i,j])) for i,j in zip(x,y,strict=True) if valid[i,j]]


def known_views(ref,scanned):
    by_id={r['id']:r for r in ref['views']}
    out=[]
    for r in scanned['rows']:
        if r['cls'] not in CLASSES:
            continue
        old=by_id[r['source_id']]
        require(old['family']==r['family'] and old['broken']==r['state'] and old['crop_sha256']==r['crop_sha256'],
                'Old visibility and scan lost alignment')
        out.append(dict(old,blind_id=r['scan_id'],cohort='prior',state=r['state'],marked_cell=r['marked_cell']))
    return out


def read_marks(path, selected):
    with path.open(encoding='utf-8-sig',newline='') as f:
        raw=list(csv.DictReader(f))
    ids={r['blind_id'] for r in selected}
    marks={r['id']:r for r in raw}
    require(len(marks)==len(raw)==len(ids)==32 and set(marks)==ids,'Incomplete blind review key')
    rows=[]
    for r in selected:
        t=marks[r['blind_id']]
        require(t['state'] in ('yes','no','uncertain') and t['note'].strip(),'Unfinished blind state')
        p=t['fracture_cell'].upper().strip()
        require((t['state']=='yes' and p not in ('','-')) or (t['state']!='yes' and p in ('','-')),'Wrong fracture point field')
        rows.append(dict(r,cohort='extension',state=t['state'],marked_cell=p if t['state']=='yes' else None,note=t['note']))
    return rows


def consolidate(evaluated, features):
    # Recheck all pairs in each class/group, including uncertain views; no
    # approximate shortlist here. Use the same strict earlier family rule.
    by_stratum=defaultdict(list)
    for i,r in enumerate(evaluated):
        by_stratum[r['group'],r['cls']].append(i)
    edges=[]
    lineage=[]
    for members in by_stratum.values():
        for k,i in enumerate(members):
            for j in members[k+1:]:
                p,q=evaluated[i],evaluated[j]
                if p['crop_sha256']==q['crop_sha256']:
                    proof={'exact':True}
                else:
                    proof=register_pair(features[i],features[j])
                    if not all(proof[k2] is not None and proof[k2]>=t for k2,t in LINK.items()):
                        continue
                edges.append((i,j))
                lineage.append(dict(left=p['family'],right=q['family'],**proof))
    unique=[]
    excluded=[]
    repeated=[]
    for members in family_components(evaluated,edges).values():
        state={r['state'] for r in members}
        families=sorted(r['family'] for r in members)
        if len(members)>1:
            repeated.append(dict(families=families,states=sorted(state)))
        if len(state)!=1 or state=={'uncertain'}:
            excluded.append(dict(families=families,states=sorted(state)))
            continue
        rep=min(members,key=lambda r:stable('representative:'+r['object_id']))
        unique.append(dict(rep,consolidated_families=families))
    return unique,dict(checked=len(evaluated),duplicate_links=lineage,repeated_components=repeated,excluded=excluded)


def evaluate(rows, meta, archive):
    variants=variation_index(meta)
    results=[]
    texture=[]
    for r,rgb,mask in native_crops(meta,archive,rows):
        variation=variants[(r['source'],r['group'])]
        texture.append(extract_features(rgb,mask))
        out={}
        if r['state']!='uncertain':
            draw=scan(rgb,mask)
            target=r['marked_cell'] if r['marked_cell'] in draw else None
            out=dict(has_supported_mark=target is not None,**score_outcome(draw,target,{}))
        # Record availability; absent localized support is not silently zeroed.
        results.append(dict(id=r['blind_id'],family=r['family'],cls=r['cls'],group=r['group'],variation=variation,
                            cohort=r['cohort'],state=r['state'],appearance=coarse_appearance(rgb,mask),
                            crop_sha256=r['crop_sha256'],object_id=r['object_id'],**out))
    return consolidate(results,texture)


def compare(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['group'],r['cls'],r['variation'])].append(r)
    pairs=[]
    cells={}
    for (g,c,v),items in sorted(groups.items()):
        yes=sorted([r for r in items if r['state']=='yes'],key=lambda r:r['family'])
        no=sorted([r for r in items if r['state']=='no'],key=lambda r:r['family'])
        paired=match_pairs(yes,no)
        cells[f'{g}:{CLASSES[c]}:{v}']=dict(visible=len(yes),not_visible=len(no),matched=len(paired))
        for a,b,d in paired:
            contrasts={}
            for cue in CUES:
                p,n=a['features'][cue],b['features'][cue]['peak']
                contrasts[cue]={'peak_minus_peak':p['peak']-n,**{k:p[k]-n if p[k] is not None else None
                                for k in ('marked_value','peak_nonoverlapping_marked_patch')}}
            pairs.append(dict(group=g,cls=c,variation=v,appearance_distance=d,
                              visible=a['family'],not_visible=b['family'],visible_id=a['id'],not_visible_id=b['id'],contrasts=contrasts))
    require(len({r[k] for r in pairs for k in ('visible','not_visible')})==2*len(pairs),'A family was counted twice')
    return pairs,cells


def summarize(pairs):
    out={}
    for g in ('B','C','pooled'):
        rows=[r for r in pairs if r['group']==g or g=='pooled']
        metrics={}
        for cue in CUES:
            metrics[cue]={}
            for m in ('peak_minus_peak','marked_value','peak_nonoverlapping_marked_patch'):
                d=np.asarray([r['contrasts'][cue][m] for r in rows if r['contrasts'][cue][m] is not None])
                metrics[cue][m]=dict(n=len(d),wins=int((d>1e-8).sum()),ties=int((np.abs(d)<=1e-8).sum()),
                    losses=int((d<-1e-8).sum()),median_delta=float(np.median(d)) if len(d) else None)
        out[g]=dict(pairs=len(rows),appearance_distances=[r['appearance_distance'] for r in rows],metrics=metrics)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare')
    score=sub.add_parser('score')
    for c in (prepare,score):
        for k in ('metadata','bundle','oracle','output'):
            c.add_argument('--'+k,type=Path,required=True)
    prepare.add_argument('--family-key',type=Path,required=True)
    for k in ('blind-key','ratings','prior-scan'):
        score.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    require(_sha256(a.metadata)==METADATA_SHA256 and _sha256(a.bundle)==PILOT_SHA256,'Wrong B/C archive inputs')
    cv2.setNumThreads(1)
    def bc(path,protocol):
        d=json.loads(path.read_text(encoding='utf-8'))
        require(d['scope']=='B/C only' and d['protocol']==protocol and d['training_executed'] is False and
                d['test_images_accessed'] is False,'Wrong report scope')
        return d
    ref=bc(a.oracle,'auliya-bc-fracture-edge-cue-v1')
    base=dict(protocol='auliya-bc-fracture-same-class-v1',scope='B/C only',training_executed=False,test_images_accessed=False,
              oracle_sha256=_sha256(a.oracle))
    if a.command=='prepare':
        master=bc(a.family_key,'auliya-bc-defect-visibility-v1')
        selected=blind_sample(master,ref)
        a.output.mkdir(parents=True,exist_ok=False)
        with ZipFile(a.metadata) as meta,ZipFile(a.bundle) as bundle:
            render(list(native_crops(meta,bundle,selected)),a.output)
        _write_json(a.output/'unblind_key.json',dict(base,rows=selected,family_key_sha256=_sha256(a.family_key)))
    else:
        key=bc(a.blind_key,base['protocol'])
        require(base['oracle_sha256']==key['oracle_sha256'],'Wrong blind review anchor')
        extended=read_marks(a.ratings,key['rows'])
        old=known_views(ref,bc(a.prior_scan,'auliya-bc-native-fracture-blind-scan-v1'))
        allrows=old+extended
        require(len({r['family'] for r in allrows})==len(allrows),'Duplicated review family')
        with ZipFile(a.metadata) as meta,ZipFile(a.bundle) as bundle:
            rows,duplicates=evaluate(allrows,meta,bundle)
        pairs,cells=compare(rows)
        out=dict(base,analysis='same class + set + acquisition variation + appearance; 1:1 family matching',
                 thresholds_changed=False,appearance_distance_radius=MATCH_RADIUS,appearance_normalizers=SCALES.tolist(),
                 new_review_counts=dict(Counter(r['state'] for r in extended)),
                 all_review_counts=dict(Counter(r['state'] for r in allrows)),
                 ratings_sha256=_sha256(a.ratings),duplicate_recheck=duplicates,strata=cells,
                 summary=summarize(pairs),pairs=pairs,rows=rows)
        _write_json(a.output,out)
        print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))


if __name__=='__main__':
    main()
