"""B/C sensitivity: compare frozen line neighborhoods with matched mask depth."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from auliya_bc_fracture_line_controls import CUES, REGION_PROTOCOL, ROLES, bc
from auliya_bc_fracture_native_patches import feature_planes, native_crops
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


DRAWS = 64
MIN_PIXELS = 32
LINE_PROTOCOL = 'auliya-bc-fracture-line-controls-v1'


def mask_depth(mask):
    padded = np.pad((mask > 0).astype(np.uint8), 1)
    depth = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.floor(depth[1:-1, 1:-1] + 1e-6).astype(np.int32)


def unique_support(samples, indices, valid):
    h, w = valid.shape
    area = np.zeros_like(valid, dtype=bool)
    for i in indices:
        x, y, r, b = np.clip(samples[i]['window'], 0, [w, h, w, h])
        area[y:b, x:r] = True
    return np.flatnonzero(area & valid)


def depth_buckets(a, b, depth):
    shape = np.ravel(depth)
    out = []
    for d in np.intersect1d(shape[a], shape[b]):
        left, right = a[shape[a] == d], b[shape[b] == d]
        out.append((int(d), left, right, min(len(left), len(right))))
    return out


def read_cues(haar, ab, pixels):
    iqr = np.diff(np.quantile(ab[pixels], [.25, .75], axis=0), axis=0)[0]
    return dict(haar_detail=float(np.quantile(haar[pixels], .75)),
                lab_chroma_spread=float(np.linalg.norm(iqr)))


def matched_comparison(a, b, depth, haar, ab, key):
    require(not np.intersect1d(a, b).size, 'Fracture and control share pixels')
    bins = depth_buckets(a, b, depth)
    matched = sum(k for _, _, _, k in bins)
    record = dict(unique_pixels=dict(fracture=len(a), control=len(b), matched_per_line=matched),
                  bins=[dict(depth_pixels=d, fracture=len(f), control=len(c), matched=k)
                        for d, f, c, k in bins])
    if matched < MIN_PIXELS:
        return dict(record, status='insufficient_common_depth')

    haar, ab = haar.ravel(), ab.reshape(-1, 2)
    raw_f, raw_c = read_cues(haar, ab, a), read_cues(haar, ab, b)
    seed = int.from_bytes(hashlib.sha256(('fracture-depth-v1:' + key).encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    diffs = {cue: [] for cue in CUES}
    for _ in range(DRAWS):
        f = np.concatenate([rng.choice(x, size=k, replace=False) if k < len(x) else x for _, x, _, k in bins])
        c = np.concatenate([rng.choice(y, size=k, replace=False) if k < len(y) else y for _, _, y, k in bins])
        f_scores, c_scores = read_cues(haar, ab, f), read_cues(haar, ab, c)
        for cue in CUES:
            diffs[cue].append(f_scores[cue] - c_scores[cue])
    metrics = {cue: dict(raw_delta=raw_f[cue] - raw_c[cue], matched_delta=float(np.median(v)),
                         positive_draw_fraction=float((np.asarray(v) > 1e-8).mean()))
               for cue, v in diffs.items()}
    return dict(record, status='matched', metrics=metrics)


def summarize(rows):
    out = {}
    for scope in ('B', 'C', 'pooled'):
        selected = [r for r in rows if scope == 'pooled' or r['group'] == scope]
        scopes = {}
        for role in ROLES:
            entries = [r['comparisons'][role] for r in selected]
            matched = [e for e in entries if e['status'] == 'matched']
            stats = {}
            for cue in CUES:
                counts = {}
                for k in ('raw_delta', 'matched_delta'):
                    d = np.asarray([e['metrics'][cue][k] for e in matched])
                    counts[k] = dict(wins=int((d > 1e-8).sum()), ties=int((np.abs(d) <= 1e-8).sum()),
                                     losses=int((d < -1e-8).sum()),
                                     median=float(np.median(d)) if d.size else None)
                stats[cue] = counts
            scopes[role] = dict(status=dict(Counter(e['status'] for e in entries)),
                                median_common_pixels=float(np.median([e['unique_pixels']['matched_per_line']
                                                                      for e in matched])) if matched else None,
                                metrics=stats)
        out[scope] = scopes
    return out


def run(args):
    require(_sha256(args.metadata) == METADATA_SHA256 and _sha256(args.bundle) == PILOT_SHA256,
            'Wrong B/C inputs')
    key = bc(args.key, REGION_PROTOCOL)
    lines = bc(args.lines, LINE_PROTOCOL)
    require(key['phase'] == 'visible_family_extension' and lines['key_sha256'] == _sha256(args.key) and
            lines['detector_inference'] is False and lines['thresholds_changed'] is False, 'Wrong frozen line run')
    cases = {r['blind_id']: r for r in key['rows']}
    refs = lines['rows']
    require(len(refs) == len({r['family'] for r in refs}) == 11 and
            len({r['id'] for r in refs}) == 11, 'Wrong frozen cohort')
    require(not args.output.exists(), 'Refusing to overwrite evidence')
    rows = []
    cv2.setNumThreads(1)
    with ZipFile(args.metadata) as meta, ZipFile(args.bundle) as bundle:
        for ref, (r, rgb, mask) in zip(refs, native_crops(meta, bundle, [cases[q['id']] for q in refs]), strict=True):
            require(all(ref[k] == r[k] for k in ('family', 'group', 'cls', 'crop_sha256')) and
                    ref['shape'] == list(mask.shape) and r['group'] in ('B', 'C'), 'Frozen crop mismatch')
            haar, _, _, ab, valid = feature_planes(rgb, mask)
            depth = mask_depth(mask)
            comparisons = {}
            for role in ROLES:
                pair = ref['comparisons'][role]
                if pair['status'] != 'paired':
                    comparisons[role] = dict(status=pair['status'])
                    continue
                retained = pair['retained_windows']
                f = unique_support(ref['samples']['fracture'], retained['fracture'], valid)
                c = unique_support(ref['samples'][role], retained['control'], valid)
                comparisons[role] = matched_comparison(f, c, depth, haar, ab, f'{r["family"]}:{role}')
            rows.append(dict(id=ref['id'], family=r['family'], group=r['group'], cls=r['cls'],
                             comparisons=comparisons))
    result = dict(protocol='auliya-bc-fracture-depth-match-v1', scope='B/C only',
                  training_executed=False, test_images_accessed=False, detector_inference=False,
                  thresholds_changed=False, draws=DRAWS, lines_sha256=_sha256(args.lines),
                  key_sha256=_sha256(args.key), groups=summarize(rows), rows=rows)
    _write_json(args.output, result)
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    for flag in ('metadata', 'bundle', 'key', 'lines', 'output'):
        args.add_argument('--' + flag, type=Path, required=True)
    print(json.dumps(run(args.parse_args())['groups'], indent=2))


if __name__ == '__main__':
    main()
