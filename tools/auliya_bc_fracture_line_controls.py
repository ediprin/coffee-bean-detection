"""Compare frozen fracture traces with visual controls on the same B/C crop."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from auliya_bc_fracture_native_patches import feature_planes, native_crops, patch_values, positive_overlap
from auliya_bc_fracture_region_labels import CUES, bc, validate_mark
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


REGION_PROTOCOL = 'auliya-bc-fracture-region-pilot-v1'
ROLES = ('rim', 'groove')
N_WINDOWS = 5
MIN_WINDOWS = 3


def trace_windows(points, shape):
    """Sample by arc length in pixels, not normalized crop coordinates."""
    h, w = shape
    xy = np.asarray(points, dtype=float) * [w, h]
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    require((np.diff(distances) > 0).all(), 'Repeated vertex in line')
    side = max(6, round(.20 * max(h, w)))
    grid = (np.arange(N_WINDOWS) + .5) * distances[-1] / N_WINDOWS
    x = np.interp(grid, distances, xy[:, 0])
    y = np.interp(grid, distances, xy[:, 1])
    corners = np.floor(np.stack((x, y), axis=-1) - side / 2).astype(int)
    return [tuple(map(int, (a, b, a + side, b + side))) for a, b in corners]


def read_trace(xy, note, shape, planes):
    pts = validate_mark(dict(kind='edge_only', xy=xy, note=note))
    return [dict(window=box, metrics=patch_values(box, planes))
            for box in trace_windows(pts, shape)]


def compare(fracture, control):
    if not control:
        return dict(status='control_not_marked')

    def retained(a, b):
        return [i for i, x in enumerate(a) if x['metrics'] is not None and
                not any(positive_overlap(x['window'], y['window']) for y in b)]

    n_valid = {k: sum(x['metrics'] is not None for x in v)
               for k, v in (('fracture', fracture), ('control', control))}
    fi, ci = retained(fracture, control), retained(control, fracture)
    record = dict(valid_windows=n_valid, retained_windows=dict(fracture=fi, control=ci))
    if min(n_valid.values()) < MIN_WINDOWS:
        return dict(record, status='insufficient_inside_mask')
    if min(len(fi), len(ci)) < MIN_WINDOWS:
        return dict(record, status='overlapping_neighborhoods')
    paired = {}
    for cue in CUES + ('eligible_fraction',):
        f = float(np.median([fracture[i]['metrics'][cue] for i in fi]))
        c = float(np.median([control[i]['metrics'][cue] for i in ci]))
        paired[cue] = dict(fracture=f, control=c, delta=f - c)
    return dict(record, status='paired', metrics=paired)


def summary(rows):
    groups = {}
    for scope in ('B', 'C', 'pooled'):
        selected = [r for r in rows if scope == 'pooled' or scope == r['group']]
        controls = {}
        for role in ROLES:
            pairs = [r['comparisons'][role] for r in selected]
            matched = [p['metrics'] for p in pairs if p['status'] == 'paired']
            scores = {}
            for cue in CUES:
                d = np.asarray([p[cue]['delta'] for p in matched])
                scores[cue] = dict(wins=int((d > 1e-8).sum()), ties=int((np.abs(d) <= 1e-8).sum()),
                                   losses=int((d < -1e-8).sum()),
                                   median_delta=float(np.median(d)) if d.size else None)
            support = {k: float(np.median([p['eligible_fraction'][k] for p in matched]))
                       if matched else None for k in ('fracture', 'control')}
            controls[role] = dict(paired_families=len(matched), status=dict(Counter(p['status'] for p in pairs)),
                                  metrics=scores, median_inside_support=support)
        groups[scope] = dict(families=len(selected), controls=controls)
    return groups


def run(args):
    require(_sha256(args.metadata) == METADATA_SHA256 and _sha256(args.bundle) == PILOT_SHA256,
            'Wrong B/C archives')
    key, regions = bc(args.key, REGION_PROTOCOL), bc(args.regions, REGION_PROTOCOL)
    require(key['phase'] == regions['phase'] == 'visible_family_extension' and
            regions['key_sha256'] == _sha256(args.key) and
            regions['detector_inference'] is False and regions['thresholds_changed'] is False,
            'Wrong frozen trace source')
    edges = {r['id']: r for r in regions['rows'] if r['mark']['kind'] == 'edge_only'}
    controls = json.loads(args.controls.read_text(encoding='utf-8'))
    require(len(edges) == 11 and set(edges) == set(controls), 'Missing or unexpected line controls')
    cases = [r for r in key['rows'] if r['blind_id'] in edges]
    require(len(cases) == len({r['family'] for r in cases}) == 11, 'Duplicate crop families')
    require(not args.output.exists(), 'Refusing to overwrite existing evidence')
    rows = []
    cv2.setNumThreads(1)
    with ZipFile(args.metadata) as meta, ZipFile(args.bundle) as bundle:
        for r, rgb, mask in native_crops(meta, bundle, cases):
            i = r['blind_id']
            edge, control = edges[i], controls[i]
            require(all(r[k] == edge[k] for k in ('family', 'group', 'cls')) and r['group'] in ('B', 'C'),
                    'Frozen trace does not match B/C crop')
            require(set(control) == {'rim', 'groove', 'note'} and control['rim'] and control['note'].strip(),
                    'Invalid control record')
            planes = feature_planes(rgb, mask)
            f = read_trace(edge['mark']['xy'], edge['mark']['note'], mask.shape, planes)
            n = {k: read_trace(control[k], control['note'], mask.shape, planes) if control[k] else []
                 for k in ROLES}
            rows.append(dict(id=i, family=r['family'], group=r['group'], cls=r['cls'],
                             crop_sha256=r['crop_sha256'], shape=list(mask.shape),
                             annotations=dict(fracture=edge['mark'], **control),
                             samples=dict(fracture=f, **n), comparisons={k: compare(f, n[k]) for k in ROLES}))
    result = dict(protocol='auliya-bc-fracture-line-controls-v1', scope='B/C only',
                  training_executed=False, detector_inference=False, test_images_accessed=False,
                  thresholds_changed=False, key_sha256=_sha256(args.key), regions_sha256=_sha256(args.regions),
                  control_marks_sha256=_sha256(args.controls), groups=summary(rows), rows=rows)
    _write_json(args.output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('metadata', 'bundle', 'key', 'regions', 'controls', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    result = run(parser.parse_args())
    print(json.dumps(result['groups'], indent=2))


if __name__ == '__main__':
    main()
