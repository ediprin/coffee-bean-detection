"""Transfer the frozen B/C whole-contour probe to previously unread families."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from auliya_bc_defect_visibility import LINK, inventory
from auliya_bc_fracture_edge_probe import METHODS, concordance, crop_for, score_edge
from auliya_bc_fracture_native_patches import native_crops, stable
from auliya_bc_fracture_region_labels import bc, render
from auliya_bc_fracture_same_class import variation_index
from auliya_bc_haar_crop_provenance import compare, extract_features
from auliya_bc_hole_fp_audit import METADATA_SHA256, PILOT_SHA256, _archive_paths, _sha256, _write_json, require


PROTOCOL = 'auliya-bc-fracture-unmarked-transfer-v1'
STRATA = tuple((g, c) for g in ('B', 'C') for c in (6, 11))
PER_STRATUM = 4
HIT_RADIUS = .10


def reference_rows(a):
    master = bc(a.master, 'auliya-bc-defect-visibility-v1')
    edge = bc(a.edge, 'auliya-bc-fracture-edge-cue-v1')
    same = bc(a.same_class, 'auliya-bc-fracture-same-class-v1')
    pilot = bc(a.pilot, 'auliya-bc-fracture-region-pilot-v1')
    extension = bc(a.extension, 'auliya-bc-fracture-region-pilot-v1')
    require(same['family_key_sha256'] == _sha256(a.master) and same['oracle_sha256'] == _sha256(a.edge) and
            extension['prior_regions_sha256'] == _sha256(a.pilot) and
            extension['phase'] == 'visible_family_extension', 'Wrong prior review references')
    prior = {}
    for row in master['rows'] + edge['views'] + same['rows'] + pilot['rows'] + extension['rows']:
        prior[row['object_id']] = row
    return master, list(prior.values())


def choose(master, prior, meta, bundle):
    excluded = {r['family'] for r in prior}
    known_sha = {r['crop_sha256'] for r in prior}
    references = defaultdict(list)
    relevant = [r for r in prior if (r['group'], r['cls']) in STRATA]
    for r, rgb, mask in native_crops(meta, bundle, relevant):
        references[(r['group'], r['cls'])].append((r, extract_features(rgb, mask)))
    accepted, rejected = [], []
    for group, cls in STRATA:
        stratum = []
        for family, members in master['families'].items():
            if family in excluded:
                continue
            candidates = [r for r in members if r['group'] == group and r['cls'] == cls]
            if candidates:
                row = min(candidates, key=lambda r: stable('transfer-view:' + r['object_id']))
                stratum.append(dict(row, family=family))
        stratum.sort(key=lambda r: stable('transfer-family:' + r['family']))
        count = 0
        for r, rgb, mask in native_crops(meta, bundle, stratum):
            if r['family'] in excluded:
                continue
            if r['crop_sha256'] in known_sha:
                rejected.append(dict(family=r['family'], reason='exact_crop_repeat'))
                continue
            features = extract_features(rgb, mask)
            link = None
            for q, previous in references[(group, cls)]:
                proof = compare(features, previous)
                if all(proof[k] is not None and proof[k] >= v for k, v in LINK.items()):
                    link = dict(family=r['family'], reason='registration_repeat', other_family=q['family'], proof=proof)
                    break
            if link:
                rejected.append(link)
                continue
            accepted.append(r)
            known_sha.add(r['crop_sha256'])
            excluded.add(r['family'])
            references[(group, cls)].append((r, features))
            count += 1
            if count == PER_STRATUM:
                break
        require(count == PER_STRATUM, f'Insufficient new families in {(group, cls)}')
    chosen = sorted(accepted, key=lambda r: stable('transfer-anonymous:' + r['object_id']))
    return [dict(r, blind_id=f'E{i:02d}') for i, r in enumerate(chosen, 1)], rejected


def score_record(row, shape, points, scores, review):
    positive = review['state'] == 'yes'
    h, w = shape
    if positive:
        near = np.linalg.norm((points - review['xy']) * [w, h], axis=1) <= HIT_RADIUS * max(h, w)
    else:
        near = np.zeros(len(points), dtype=bool)
    metrics = {}
    for k in METHODS:
        values = scores[k]
        peak = float(values.max()) if values.size else None
        maxima = np.flatnonzero(np.isclose(values, peak, rtol=0, atol=1e-10)) if values.size else []
        metrics[k] = dict(peak=peak, hit=(float(near[maxima].mean()) if len(maxima) else 0.) if positive else None,
                          top_locations=points[maxima].tolist() if len(maxima) else [])
    return dict(id=row['blind_id'], group=row['group'], cls=row['cls'], family=row['family'],
                review=review, uniform_hit=(float(near.mean()) if len(near) else 0.) if positive else None,
                reachable=bool(near.any()) if positive else None, eligible_points=len(points), metrics=metrics)


def summary(rows):
    cohorts = {}
    strata = defaultdict(list)
    for r in rows:
        strata[(r['group'], r['cls'], r['variation'])].append(r)
    for group in ('B', 'C', 'pooled'):
        set_rows = [r for r in rows if group == 'pooled' or group == r['group']]
        yes = [r for r in set_rows if r['review']['state'] == 'yes']
        metrics = {}
        for cue in METHODS:
            weighted, pairs = 0., 0
            for (g, _, _), values in strata.items():
                if group != 'pooled' and g != group:
                    continue
                peaks = {s: [r['metrics'][cue]['peak'] for r in values
                             if r['review']['state'] == s and r['metrics'][cue]['peak'] is not None]
                         for s in ('yes', 'no')}
                n = len(peaks['yes']) * len(peaks['no'])
                if n:
                    weighted += n * concordance(peaks['yes'], peaks['no'])
                    pairs += n
            hit = [r['metrics'][cue]['hit'] for r in yes]
            metrics[cue] = dict(hit_credit=sum(hit), peak_hit=float(np.mean(hit)) if hit else None,
                                same_stratum_concordance=weighted / pairs if pairs else None,
                                same_stratum_comparisons=pairs)
        cohorts[group] = dict(states=dict(Counter(r['review']['state'] for r in set_rows)),
                              positive_with_reachable_target=sum(r['reachable'] for r in yes),
                              uniform_eligible_hit=float(np.mean([r['uniform_hit'] for r in yes])) if yes else None,
                              metrics=metrics)
    return cohorts


def read_marks(path, cases):
    marks = json.loads(path.read_text(encoding='utf-8'))
    require(set(marks) == {r['blind_id'] for r in cases}, 'Incomplete review')
    for review in marks.values():
        s, xy = review['state'], review['xy']
        require(s in ('yes', 'no', 'uncertain') and review['note'].strip(), 'Invalid review state')
        require((s == 'yes' and len(xy) == 2 and all(0 <= x <= 1 for x in xy)) or
                (s != 'yes' and not xy), 'Only visible cases have a target point')
    return marks


def run(a):
    require(_sha256(a.metadata) == METADATA_SHA256 and _sha256(a.bundle) == PILOT_SHA256,
            'Wrong B/C archives')
    cv2.setNumThreads(1)
    base = dict(protocol=PROTOCOL, scope='B/C only', test_images_accessed=False, training_executed=False,
                detector_inference=False, thresholds_changed=False)
    with ZipFile(a.metadata) as meta, ZipFile(a.bundle) as bundle:
        if a.command == 'prepare':
            family, prior = reference_rows(a)
            rows, rejected = choose(family, prior, meta, bundle)
            a.output.mkdir(parents=True, exist_ok=False)
            render(list(native_crops(meta, bundle, rows)), a.output)
            refs = {k: _sha256(getattr(a, k)) for k in ('master', 'edge', 'same_class', 'pilot', 'extension')}
            _write_json(a.output / 'unblind_key.json', dict(base, rows=rows, reference_sha256=refs,
                        prior_view_count=len(prior), rejected_repeats=rejected))
            print(f'{len(rows)} anonymous crops; {len(rejected)} repeats rejected.')
        else:
            key = bc(a.key, PROTOCOL)
            cases = key['rows']
            require(len(cases) == len({r['family'] for r in cases}) == len(STRATA) * PER_STRATUM and
                    Counter((r['group'], r['cls']) for r in cases) == {s: PER_STRATUM for s in STRATA},
                    'Wrong blind cohort')
            marks = read_marks(a.marks, cases)
            allowed, variation = set(inventory(meta)), variation_index(meta)
            require(not a.output.exists(), 'Refusing to overwrite evidence')
            rows = []
            for r in cases:
                photo = (r['source'], r['group'])
                require(photo in allowed, 'Photo outside verified B/C inputs')
                im, lab = _archive_paths(*photo)
                image = cv2.imdecode(np.frombuffer(bundle.read(im), np.uint8), cv2.IMREAD_COLOR)
                require(image is not None, 'Bad B/C photograph')
                labels = [s.split() for s in bundle.read(lab).decode().splitlines() if s.strip()]
                rgb, polygon = crop_for(image, labels, r)
                points, scores = score_edge(rgb, polygon)
                rows.append(dict(score_record(r, rgb.shape[:2], points, scores, marks[r['blind_id']]),
                                 variation=variation[photo], crop_sha256=r['crop_sha256']))
            report = dict(base, hit_radius_fraction=HIT_RADIUS, key_sha256=_sha256(a.key),
                          marks_sha256=_sha256(a.marks), groups=summary(rows), rows=rows)
            _write_json(a.output, report)
            print(json.dumps(report['groups'], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare, score = sub.add_parser('prepare'), sub.add_parser('score')
    for command in (prepare, score):
        for flag in ('metadata', 'bundle', 'output'):
            command.add_argument('--' + flag, type=Path, required=True)
    for flag in ('master', 'edge', 'same-class', 'pilot', 'extension'):
        prepare.add_argument('--' + flag, type=Path, required=True)
    for flag in ('key', 'marks'):
        score.add_argument('--' + flag, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
