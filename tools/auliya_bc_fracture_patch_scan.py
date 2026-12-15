"""Blind native-pixel patch scan: localization and intact-looking controls."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from auliya_bc_fracture_native_patches import (COLS, FEATURES, cell_window, feature_planes, native_crops,
                                             patch_values, positive_overlap, stable)
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


CELLS = tuple(f'{x}{y}' for y in range(1,11) for x in COLS)


def scan(roi, mask):
    """No rating or class input: score all cells with the previous patch operator."""
    planes=feature_planes(roi,mask)
    out={}
    for cell in CELLS:
        window=cell_window(cell,mask.shape)
        values=patch_values(window,planes)
        if values is not None:
            out[cell]=dict(window=list(window),metrics=values)
    return out


def inside_window(center_window, ref):
    x=(center_window[0]+center_window[2])/2
    y=(center_window[1]+center_window[3])/2
    return ref[0]<=x<ref[2] and ref[1]<=y<ref[3]


def score_outcome(draw, target, controls):
    require(draw,'No eligible windows for reviewed crop')
    pos=target is not None
    if pos:
        require(target in draw,'Previously valid fracture reference cell failed scan support')
    hit={c:inside_window(v['window'],draw[target]['window']) if pos else False for c,v in draw.items()}
    outside=[v for v in draw.values() if not positive_overlap(v['window'],draw[target]['window'])] if pos else []
    out={}
    for k in FEATURES:
        peak=max(r['metrics'][k] for r in draw.values())
        tied=[c for c,v in draw.items() if abs(v['metrics'][k]-peak)<=1e-8]
        if pos:
            marked=draw[target]['metrics'][k]
            gt=[v['metrics'][k]-marked for v in draw.values()]
            rank_percentile=(sum(a < -1e-8 for a in gt)+.5*sum(abs(a)<=1e-8 for a in gt))/len(gt)
        else:
            marked=rank_percentile=None
        out[k]=dict(peak=float(peak),peak_cells=tied,peak_inside_marked_patch=sum(hit[c] for c in tied)/len(tied) if pos else None,
                    marked_value=marked,marked_percentile=rank_percentile,
                    peak_nonoverlapping_marked_patch=max(v['metrics'][k] for v in outside) if outside else None,
                    peak_inside_manual_control={k2:sum(inside_window(draw[c]['window'],window) for c in tied)/len(tied)
                                                for k2,window in controls.items()} if pos else {})
    return dict(eligible_windows=len(draw),uniform_hit=sum(hit.values())/len(hit) if pos else None,features=out)


def cohort(oracle, patches, key):
    results={r['id']:r for r in patches['rows']}
    positive=[dict(r,state='yes',mark_id=r['blind_id']) for r in key['rows']]
    require(len(positive)==len(results)==22 and {r['mark_id'] for r in positive}==set(results),'Wrong marked fracture cohort')
    absent={r['family'] for r in oracle['families'] if r['eligible'] and r['state']=='no'}
    pool=defaultdict(list)
    for v in oracle['views']:
        if v['family'] in absent:
            require(v['broken']=='no','Intact-looking control family was uncertain')
            pool[v['family']].append(v)
    negative=[dict(min(v,key=lambda r:stable(r['object_id'])),state='no',mark_id=None) for v in pool.values()]
    require(len(negative)==17 and len({r['family'] for r in positive+negative})==39,'Wrong independent family census')
    rows=sorted(positive+negative,key=lambda r:stable(r['object_id']))
    return [dict(r,scan_id=f'S{i:02d}') for i,r in enumerate(rows,1)],results


def pairwise(p,n):
    a=np.asarray(p)[:,None]-n
    return float(((a>1e-8).sum()+.5*(np.abs(a)<=1e-8).sum())/a.size) if a.size else None


def summarize(rows):
    groups={}
    for g in ('B','C','pooled'):
        chosen=[r for r in rows if r['group']==g or g=='pooled']
        p=[r for r in chosen if r['state']=='yes']
        n=[r for r in chosen if r['state']=='no']
        scores={}
        for cue in FEATURES:
            vp=[r['features'][cue] for r in p]
            vn=[r['features'][cue] for r in n]
            pmax=[r['peak'] for r in vp]
            nmax=[r['peak'] for r in vn]
            target=[r['marked_value'] for r in vp]
            disjoint=[r['peak_nonoverlapping_marked_patch'] for r in vp if r['peak_nonoverlapping_marked_patch'] is not None]
            roles={k:float(np.mean([v['peak_inside_manual_control'][k] for v in vp if k in v['peak_inside_manual_control']]))
                   for k in ('intact_edge','seam','shadow') if any(k in v['peak_inside_manual_control'] for v in vp)}
            scores[cue]=dict(peak_in_marked_patch=float(np.mean([r['peak_inside_marked_patch'] for r in vp])),
                             median_marked_cell_percentile=float(np.median([r['marked_percentile'] for r in vp])),
                             peak_vs_peak_concordance=pairwise(pmax,nmax),marked_vs_negative_peak_concordance=pairwise(target,nmax),
                             posthoc_disjoint_peak_vs_negative_peak_concordance=pairwise(disjoint,nmax),
                             posthoc_disjoint_visible_families=len(disjoint),
                             median_visible_peak=float(np.median(pmax)),median_not_visible_peak=float(np.median(nmax)),
                             peak_hits_among_available_manual_control_patches=roles)
        groups[g]=dict(visible=len(p),not_visible=len(n),uniform_hit=float(np.mean([r['uniform_hit'] for r in p])),
                       median_windows_visible=float(np.median([r['eligible_windows'] for r in p])),
                       median_windows_not_visible=float(np.median([r['eligible_windows'] for r in n])),metrics=scores)
    return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('metadata','bundle','oracle','patch-key','patch-result','output'):
        parser.add_argument('--'+k,type=Path,required=True)
    a=parser.parse_args()
    require(_sha256(a.metadata)==METADATA_SHA256 and _sha256(a.bundle)==PILOT_SHA256,'Wrong B/C archives')
    oracle,key,patches=[json.loads(p.read_text(encoding='utf-8')) for p in (a.oracle,a.patch_key,a.patch_result)]
    require(all(r['scope']=='B/C only' and r['training_executed'] is False and r['test_images_accessed'] is False for r in (oracle,key,patches)) and
            key['ref_sha256']==_sha256(a.oracle) and patches['key_sha256']==_sha256(a.patch_key) and
            oracle['protocol']=='auliya-bc-fracture-edge-cue-v1' and patches['protocol']==key['protocol']=='auliya-bc-native-fracture-patches-v1',
            'Wrong frozen visibility and patch references')
    require(a.output.resolve() not in {p.resolve() for p in (a.oracle,a.patch_key,a.patch_result)},'Unsafe output path')
    cases,marks=cohort(oracle,patches,key)
    cv2.setNumThreads(1)
    rows=[]
    with ZipFile(a.metadata) as meta,ZipFile(a.bundle) as bundle:
        for r,rgb,mask in native_crops(meta,bundle,cases):
            draw=scan(rgb,mask)
            # Evaluate locations only after generating all unlabeled window scores.
            marked=marks.get(r['mark_id'])
            target=marked['annotations']['fracture'] if marked else None
            controls={k:v for k,v in marked['windows'].items() if k!='fracture'} if marked else {}
            if marked:
                require(draw[target]['metrics']==marked['patches']['fracture'],'Marked-patch feature replay drift')
            rows.append(dict(scan_id=r['scan_id'],source_id=r['id'],family=r['family'],group=r['group'],cls=r['cls'],
                             state=r['state'],marked_cell=target,crop_sha256=r['crop_sha256'],shape=list(mask.shape),
                             **score_outcome(draw,target,controls),windows=draw))
    report=dict(protocol='auliya-bc-native-fracture-blind-scan-v1',scope='B/C only',training_executed=False,
                test_images_accessed=False,thresholds_changed=False,marking_replay_exact=True,
                patch_result_sha256=_sha256(a.patch_result),groups=summarize(rows),rows=rows)
    _write_json(a.output,report)
    print(json.dumps(report['groups'],indent=2))


if __name__=='__main__':
    main()
