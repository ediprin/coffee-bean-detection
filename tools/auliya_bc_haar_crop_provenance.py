"""Register native C bean crops and audit what their annotations can establish."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _archive_paths, _sha256, _write_json, require


CLASS_IDS = {'bertutul':2,'berlubang_satu':1,'berlubang_lebih_dari_satu':0}
RECURRENTS = ('vertical_top_pit','mottled_side_notch','diagonal_tip_pit')


def iou(boxes, box):
    inter = np.maximum(0,np.minimum(boxes[:,2:],box[2:])-np.maximum(boxes[:,:2],box[:2])).prod(1)
    return inter/(np.prod(box[2:]-box[:2])+np.prod(boxes[:,2:]-boxes[:,:2],axis=1)-inter)


def native_object(frame, annotation, row):
    h,w = frame.shape[:2]
    require([h,w]==row['original_shape'],'Wrong original frame dimensions')
    fields = [line.split() for line in annotation.splitlines() if line.strip()]
    polygons = [np.asarray(p[1:],dtype=np.float64).reshape(-1,2)*[w,h] for p in fields]
    boxes = np.asarray([[*p.min(0),*p.max(0)] for p in polygons])
    truth_box = np.array(row['gt_box']).clip(0,[w,h,w,h])
    overlap = iou(boxes,truth_box)
    ranking = np.argsort(-overlap)
    j = int(ranking[0])
    require(overlap[j]>.97 and (len(ranking)==1 or overlap[ranking[1]]<.90) and
            int(fields[j][0])==row['gt_class'],'Cannot uniquely recover the matched C annotation')
    left,top,right,bottom = np.r_[np.floor(boxes[j,:2]),np.ceil(boxes[j,2:])].astype(int).clip(0,[w,h,w,h])
    rgb = frame[top:bottom,left:right].copy()
    require(rgb.size>0,'Invalid native C crop')
    p = polygons[j]-[left,top]
    mask = np.zeros(rgb.shape[:2],np.uint8)
    cv2.fillPoly(mask,[np.rint(p).astype(np.int32)],255)
    return rgb,mask,dict(raw_polygon_index=j,label_class=int(fields[j][0]),
                         vertices=len(p),native_box=boxes[j].tolist(),polygon_box_iou=float(overlap[j]))


def extract_features(rgb, mask):
    h,w = rgb.shape[:2]
    shape = tuple(max(1,round(s*384/max(h,w))) for s in (w,h))
    gray = cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),shape,interpolation=cv2.INTER_LINEAR)
    inner = cv2.erode(cv2.resize(mask,shape,interpolation=cv2.INTER_NEAREST),np.ones((9,9),np.uint8))
    keypoints, desc = cv2.SIFT_create(nfeatures=1000,contrastThreshold=.018).detectAndCompute(gray,inner)
    smooth = cv2.GaussianBlur(gray.astype(np.float32),(0,0),1)
    detail = smooth-cv2.GaussianBlur(gray.astype(np.float32),(0,0),4)
    return np.asarray([p.pt for p in keypoints],np.float32).reshape(-1,2),desc,detail,inner


def mutual_matches(a, b):
    if a is None or b is None or min(len(a),len(b))<2:
        return []
    detector = cv2.BFMatcher(cv2.NORM_L2)

    def ranked(p,q):
        return {(m.queryIdx,m.trainIdx) for m,n in detector.knnMatch(p,q,k=2) if m.distance<.75*n.distance}

    return sorted(ranked(a,b)&{(q,p) for p,q in ranked(b,a)})


def compare(a, b):
    ap,ad,ax,am = a
    bp,bd,bx,bm = b
    edges = mutual_matches(ad,bd)
    report = dict(mutual_matches=len(edges),inliers=0,feature_coverage=None,common_interior=None,detail_corr=None)
    if len(edges)<4:
        return report
    u,v = np.asarray(edges).T
    cv2.setRNGSeed(0)
    transform, support = cv2.estimateAffinePartial2D(ap[u],bp[v],method=cv2.RANSAC,ransacReprojThreshold=2.)
    if transform is None:
        return report
    valid = support.ravel().astype(bool)
    report['inliers'] = int(valid.sum())
    if valid.sum()<4:
        return report
    inner_area_a = cv2.countNonZero(am)
    inner_area_b = cv2.countNonZero(bm)
    report['feature_coverage'] = float(min(cv2.contourArea(cv2.convexHull(ap[u][valid]))/max(1,inner_area_a),
                                           cv2.contourArea(cv2.convexHull(bp[v][valid]))/max(1,inner_area_b)))
    size = (bx.shape[1],bx.shape[0])
    warped_inner = cv2.warpAffine(am,transform,size,flags=cv2.INTER_NEAREST)>0
    common = warped_inner & (bm>0)
    report['common_interior'] = float(common.sum()/max(1,(warped_inner|(bm>0)).sum()))
    if common.sum()>1:
        warped = cv2.warpAffine(ax,transform,size)
        va,vb = warped[common],bx[common]
        if va.std()>0 and vb.std()>0:
            report['detail_corr'] = float(np.corrcoef(va,vb)[0,1])
    return report


def distribution(values):
    if not values:
        return None
    return dict(min=float(min(values)),median=float(np.median(values)),max=float(max(values)))


def pair_summary(pairs):
    return dict(pairs=len(pairs),registered=sum(r['detail_corr'] is not None for r in pairs),
                inliers=distribution([r['inliers'] for r in pairs]),
                detail_corr=distribution([r['detail_corr'] for r in pairs if r['detail_corr'] is not None]),
                common_interior=distribution([r['common_interior'] for r in pairs if r['common_interior'] is not None]),
                feature_coverage=distribution([r['feature_coverage'] for r in pairs if r['feature_coverage'] is not None]),
                identical_native_pixel_crops=sum(r['same_crop_sha256'] for r in pairs),
                distinct_frame_pairs=sum(not r['same_frame_sha256'] for r in pairs))


def c_inventory(meta):
    reader = csv.DictReader(meta.read('metadata/split_manifest_v4.csv').decode('utf-8-sig').splitlines())
    rows = {f"{r['split']}__{Path(r['file']).with_suffix('.jpg').name}":r for r in reader if r['kelompok']=='C' and r['var']=='V5'}
    require(len(rows)==420,'Unexpected C manifest')
    return rows,reader.fieldnames


def run(a):
    for path,expected in ((a.metadata,METADATA_SHA256),(a.bundle,PILOT_SHA256)):
        require(_sha256(path)==expected,f'Bad archive hash: {path.name}')
    visual = json.loads(a.review.read_text(encoding='utf-8'))
    geometry = json.loads(a.geometry.read_text(encoding='utf-8'))
    key = json.loads(a.key.read_text(encoding='utf-8'))
    require(visual['protocol']=='auliya-bc-haar-blind-visual-review-v1' and
            geometry['protocol']=='auliya-bc-haar-c-source-geometry-v1' and
            visual['key_sha256']==_sha256(a.key) and geometry['margin_report_sha256']==key['margin_report_sha256'] and
            all(r['scope']=='C only' and r['training_executed'] is False and r['test_images_accessed'] is False
                for r in (visual,geometry,key)), 'Wrong C review and geometry contract')
    cases = {r['id']:r for group in visual['groups'].values() for r in group}
    require(len(cases)==38 and set(cases)==set(geometry['rows'])=={r['id'] for r in key['rows']},'Wrong visual cohort')
    a.output.mkdir(parents=True,exist_ok=False)
    feat, provenance = {}, {}
    cv2.setNumThreads(1)
    with ZipFile(a.metadata) as meta, ZipFile(a.bundle) as src:
        inventory, metadata_fields = c_inventory(meta)
        for k,r in sorted(cases.items()):
            g = geometry['rows'][k]
            require(r['image'] in inventory and CLASS_IDS[r['source']]==g['gt_class'] and r['tp']==g['mask_tp'],
                    f'Image outside frozen C or class mismatch: {k}')
            info = inventory[r['image']]
            image,label = _archive_paths(f"{info['split']}/images/{Path(info['file']).with_suffix('.jpg').name}",'C')
            raw = src.read(image)
            frame = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            rgb,mask,notes = native_object(frame,src.read(label).decode('utf-8'),g)
            feat[k] = extract_features(rgb,mask)
            require(cv2.imwrite(str(a.output/f'{k}_original_bean.png'),rgb),'Could not save native C crop')
            provenance[k] = dict(**notes,source=r['source'],appearance=r['appearance'],motif=r['motif'],
                                 original_shape=g['original_shape'],native_crop_shape=list(rgb.shape[:2]),image=r['image'],
                                 frame_sha256=hashlib.sha256(raw).hexdigest(),native_crop_sha256=hashlib.sha256(
                                     f'{rgb.shape}'.encode()+rgb.tobytes()).hexdigest(),
                                 series=info['seri'],series_number=info['no'])
    pairs = []
    for x,y in itertools.combinations(sorted(feat),2):
        u,v = provenance[x],provenance[y]
        pairs.append(dict(x=x,y=y,same_source_class=u['source']==v['source'],
                          shared_motif=u['motif'] if u['motif']==v['motif'] else None,
                          same_frame_sha256=u['frame_sha256']==v['frame_sha256'],
                          same_crop_sha256=u['native_crop_sha256']==v['native_crop_sha256'],**compare(feat[x],feat[y])))
    motifs = {k:pair_summary([r for r in pairs if r['shared_motif']==k]) for k in RECURRENTS}
    controls = pair_summary([r for r in pairs if r['shared_motif'] is None and r['same_source_class']])
    other = pair_summary([r for r in pairs if not r['same_source_class']])
    result = dict(protocol='auliya-bc-haar-c-crop-provenance-v1',scope='C only',training_executed=False,
                  test_images_accessed=False,thresholds_changed=False,metadata_fields=metadata_fields,
                  review_sha256=_sha256(a.review),geometry_sha256=_sha256(a.geometry),visual_key_sha256=_sha256(a.key),
                  selected_crops=len(cases),distinct_c_frames=len({r['frame_sha256'] for r in provenance.values()}),
                  recurring_motifs=motifs,same_class_different_motif=controls,different_class=other,
                  total_pairs=len(pairs),source_annotations=provenance,pairs=pairs)
    _write_json(a.output/'provenance_result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_annotations','pairs')},indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('metadata','bundle','review','geometry','key','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    run(p.parse_args())
