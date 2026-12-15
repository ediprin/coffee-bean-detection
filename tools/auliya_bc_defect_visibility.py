"""Blind B/C review of broken edges and dark areas, weighted by crop family."""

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

from auliya_bc_haar_crop_provenance import compare, extract_features
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _archive_paths, _sha256, _write_json, require


CLASSES = {5:'Biji Hitam', 6:'Biji Hitam Pecah', 11:'Biji Pecah'}
PARTITIONS = {'B':{'V3','V4'},'C':{'V5'}}
EXPECTED_COUNTS = {'B':375,'C':420}
LINK = dict(inliers=24,feature_coverage=.16,common_interior=.70,detail_corr=.70)
STATES = {'yes','no','uncertain'}
ZONES = {'TL','TC','TR','ML','MC','MR','BL','BC','BR','whole'}


def stable(key):
    return hashlib.sha256(('auliya-bc-visible-evidence-v1:'+key).encode()).hexdigest()


def inventory(meta):
    rows = []
    for r in csv.DictReader(meta.read('metadata/split_manifest_v4.csv').decode('utf-8-sig').splitlines()):
        if r['kelompok'] in PARTITIONS and r['var'] in PARTITIONS[r['kelompok']]:
            key = f"{r['split']}/images/{Path(r['file']).with_suffix('.jpg').name}"
            rows.append((key,r['kelompok']))
    require(dict(Counter(g for _,g in rows))==EXPECTED_COUNTS and len(set(rows))==len(rows),'B/C manifest mismatch')
    return sorted(rows)


def read_objects(metadata, bundle):
    samples = []
    with ZipFile(metadata) as meta, ZipFile(bundle) as data:
        contract = json.loads(data.read('development/development_contract.json'))
        require(contract['groups']=={'train':'B','val':'C','held_out':'A'} and
                [contract['names'][c] for c in CLASSES]==['biji_hitam','biji_hitam_pecah','biji_pecah'],
                'Wrong development contract or class map')
        for key,group in inventory(meta):
            image,label = _archive_paths(key,group)
            annotations = [x.split() for x in data.read(label).decode().splitlines() if x.strip()]
            hits = [(i,int(p[0]),p[1:]) for i,p in enumerate(annotations) if int(p[0]) in CLASSES]
            if not hits:
                continue
            frame = cv2.imdecode(np.frombuffer(data.read(image),np.uint8),cv2.IMREAD_COLOR)
            require(frame is not None,f'Missing authorized image: {key}')
            h,w = frame.shape[:2]
            for mark,cls,coords in hits:
                p = np.array(coords,dtype=float).reshape(-1,2)*[w,h]
                box = np.r_[np.floor(p.min(0)),np.ceil(p.max(0))].astype(int).clip(0,[w,h,w,h])
                x,y,r,b = box
                roi = frame[y:b,x:r].copy()
                require(roi.size>0,f'Empty source polygon: {key} {mark}')
                mask = np.zeros(roi.shape[:2],np.uint8)
                cv2.fillPoly(mask,[np.rint(p-[x,y]).astype(np.int32)],255)
                samples.append((dict(object_id=f'{group}:{key}:{mark}',group=group,cls=cls,source=key,polygon=mark,
                                     bounds=box.tolist(),crop_sha256=hashlib.sha256(f'{roi.shape}'.encode()+roi.tobytes()).hexdigest()),roi,mask))
    return samples


def candidate_pairs(feat):
    # Approximate retrieval proposes neighbors; precise registration decides membership.
    descriptors,owners = [],[]
    for i,(_,desc,_,_) in enumerate(feat):
        if desc is not None and len(desc):
            subset = desc[np.linspace(0,len(desc)-1,min(len(desc),112),dtype=int)]
            descriptors.append(subset)
            owners.extend([i]*len(subset))
    if not descriptors:
        return []
    vectors = np.ascontiguousarray(np.concatenate(descriptors),dtype=np.float32)
    owners = np.asarray(owners,dtype=int)
    k = min(len(vectors),18)
    cv2.setRNGSeed(42)
    idx = cv2.flann_Index(vectors,dict(algorithm=1,trees=4))
    neighbors,_ = idx.knnSearch(vectors,k,params=dict(checks=48))
    votes = defaultdict(Counter)
    for source,matches in zip(owners,neighbors,strict=True):
        targets = {int(owners[j]) for j in matches if j>=0 and owners[j]!=source}
        votes[source].update(targets)
    return sorted({tuple(sorted((int(i),j))) for i,v in votes.items() for j,_ in v.most_common(14)})


def family_components(records, edges):
    parent=list(range(len(records)))

    def root(x):
        while parent[x]!=x:
            x=parent[x]
        return x

    for i,j in edges:
        x,y = root(i),root(j)
        parent[max(x,y)] = min(x,y)
    grouped=defaultdict(list)
    for i,r in enumerate(records):
        grouped[root(i)].append(r)
    return {f'F{ordinal:03d}':members for ordinal,members in enumerate(grouped.values(),1)}


def families(samples):
    records = [r for r,_,_ in samples]
    feat = [extract_features(img,mask) for _,img,mask in samples]
    proposals = set(candidate_pairs(feat))
    by_bytes = defaultdict(list)
    for i,r in enumerate(records):
        by_bytes[r['crop_sha256']].append(i)
    exact = {(g[0],j) for g in by_bytes.values() for j in g[1:]}
    result = list(exact)
    # Evaluate fewer descriptors initially; confirm potential links with full geometric/texture evidence.
    light=[]
    for points,desc,detail,mask in feat:
        chosen = np.linspace(0,len(points)-1,min(len(points),256),dtype=int) if len(points) else []
        light.append((points[chosen],desc[chosen] if desc is not None else None,detail,mask))
    links=[]
    for i,j in sorted(proposals-exact):
        v = compare(light[i],light[j])
        if v['inliers']<7 or (v['detail_corr'] is not None and v['detail_corr']<.45):
            continue
        v = compare(feat[i],feat[j])
        if all(v[k] is not None and v[k]>=limit for k,limit in LINK.items()):
            result.append((i,j))
            links.append(dict(left=records[i]['object_id'],right=records[j]['object_id'],**v))
    print(f'{len(records)} crops, {len(proposals)} candidate pairs, {len(result)} image-based links',flush=True)
    return family_components(records,result),links,len(proposals),len(exact)


def review_sample(grouped):
    selected=[]
    for group in PARTITIONS:
        for cls in CLASSES:
            candidates=[]
            for f, family in grouped.items():
                members=sorted([r for r in family if r['group']==group and r['cls']==cls],key=lambda r:stable(r['object_id']))
                if members:
                    candidates.append((f,members))
            repeated=sorted([p for p in candidates if len(p[1])>1],key=lambda p:stable(p[0]+group+str(cls)))
            singles=sorted([p for p in candidates if len(p[1])==1],key=lambda p:stable(p[0]+group+str(cls)))
            # Up to five per class/group: prioritize including both repeated and singleton families.
            pick=repeated[:3]+singles[:2]
            fill=[p for p in repeated+singles if p not in pick]
            for f,members in (pick+fill)[:5]:
                second=next((r for r in members[1:] if r['source']!=members[0]['source']),None)
                sample=[members[0]]+([second] if second is not None else [])
                selected.extend(dict(r,family=f,view=i+1) for i,r in enumerate(sample))
    return [dict(r,id=f'D{i:02d}') for i,r in enumerate(sorted(selected,key=lambda r:stable(r['object_id'])),1)]


def render(rows, images, root):
    for page,start in enumerate(range(0,len(rows),12),1):
        batch=rows[start:start+12]
        canvas=np.full((218*((len(batch)+3)//4),248*4,3),246,np.uint8)
        for i,r in enumerate(batch):
            x,y = 248*(i%4)+6,218*(i//4)
            img=images[r['object_id']]
            h,w=img.shape[:2]
            scale=188/max(h,w)
            img=cv2.resize(img,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_NEAREST)
            cv2.putText(canvas,r['id'],(x,y+21),cv2.FONT_HERSHEY_SIMPLEX,.63,(14,14,14),1,cv2.LINE_AA)
            canvas[y+24:y+24+img.shape[0],x:x+img.shape[1]]=img
            cv2.rectangle(canvas,(x-6,y),(x+241,y+217),(203,203,203),1)
        require(cv2.imwrite(str(root/f'blind_{page:02d}.png'),canvas),'Cannot write review panel')


def review(rows, ratings):
    observed={r['id']:r for r in ratings}
    require(len(observed)==len(ratings)==len(rows) and set(observed)=={r['id'] for r in rows},'Ratings must cover exact blinded IDs')
    bucket=defaultdict(list)
    for r in rows:
        label=observed[r['id']]
        require(label['notes'].strip(),f'Missing note: {r["id"]}')
        for cue in ('broken','dark'):
            require(label[cue] in STATES,f'Bad rating: {r["id"]} {cue}')
            zones=label[cue+'_zone'].split('+')
            require(set(zones)<=ZONES if label[cue]=='yes' else zones==['-'],f'Bad localization: {r["id"]} {cue}')
        bucket[(r['family'],r['group'],r['cls'])].append(dict(r,**{k:v for k,v in label.items() if k!='id'}))
    per_group={}
    for group in PARTITIONS:
        for cls in CLASSES:
            items=[v for (_,g,c),v in bucket.items() if (g,c)==(group,cls)]
            repeat=[v for v in items if len(v)>1]
            key=f'{group}:{CLASSES[cls]}'
            per_group[key]={'families':len(items),'views':sum(map(len,items)),'two_view_families':len(repeat)}
            for cue in ('broken','dark'):
                votes=[{r[cue] for r in v} for v in items]
                # Mixed views and unresolved single views are not affirmative evidence.
                counts=Counter(next(iter(s)) if len(s)==1 else 'discordant' for s in votes)
                per_group[key][cue]=dict(family_states=dict(counts),repeat_agreement=sum(len({r[cue] for r in v})==1 for v in repeat),
                                         repeat_positive_both=sum(all(r[cue]=='yes' for r in v) for v in repeat),
                                         repeat_positive_zone_overlap=sum(all(r[cue]=='yes' for r in v) and
                                             bool(set.intersection(*(set(r[cue+'_zone'].split('+')) for r in v))) for v in repeat))
            expected={'broken':'no' if cls==5 else 'yes','dark':'no' if cls==11 else 'yes'}
            per_group[key]['both_expected_all_reviewed_views']=sum(all(all(r[k]==v for k,v in expected.items()) for r in t) for t in items)
    return per_group,dict(reviewed_unique_families=len({k[0] for k in bucket}),reviewed_family_by_split=len(bucket),
                          views=len(rows),review_rows=[r for t in bucket.values() for r in t])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare')
    for k in ('metadata','bundle','output'):
        prep.add_argument('--'+k,type=Path,required=True)
    summary=sub.add_parser('summarize')
    for k in ('key','ratings','output'):
        summary.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.command=='prepare':
        for path,expected in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256)):
            require(_sha256(path)==expected,f'Wrong input hash: {path.name}')
        cv2.setNumThreads(1)
        a.output.mkdir(parents=True,exist_ok=False)
        samples=read_objects(a.metadata,a.bundle)
        print(f'B/C target crop counts: {dict(Counter((r["group"],r["cls"]) for r,_,_ in samples))}',flush=True)
        fam,links,proposals,exact=families(samples)
        rows=review_sample(fam)
        render(rows,{r['object_id']:v for r,v,_ in samples},a.output)
        info=dict(protocol='auliya-bc-defect-visibility-v1',scope='B/C only',training_executed=False,test_images_accessed=False,
                  image_counts=EXPECTED_COUNTS,link_diagnostic=LINK,sample_policy='up to five families per class/group; two distinct frames if available',
                  crops=len(samples),proposals=proposals,exact_pixel_links=exact,registered_links=links,families=fam,rows=rows)
        _write_json(a.output/'unblind_key.json',info)
        print(f'{len(fam)} provisional families; {len(rows)} blind views emitted',flush=True)
    else:
        data=json.loads(a.key.read_text(encoding='utf-8'))
        require(data['protocol']=='auliya-bc-defect-visibility-v1' and data['scope']=='B/C only' and
                data['training_executed'] is False and data['test_images_accessed'] is False,'Wrong blind review key')
        with a.ratings.open(encoding='utf-8',newline='') as f:
            scores=list(csv.DictReader(f))
        groups,cohort=review(data['rows'],scores)
        result=dict(protocol=data['protocol'],scope=data['scope'],training_executed=False,test_images_accessed=False,
                    review_key_sha256=_sha256(a.key),ratings_sha256=_sha256(a.ratings),groups=groups,**cohort)
        _write_json(a.output,result)
        print(json.dumps({k:v for k,v in result.items() if k!='review_rows'},indent=2))


if __name__=='__main__':
    main()
