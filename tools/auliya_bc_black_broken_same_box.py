"""Audit the original anchor scores behind the 26 Biji Hitam false positives."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

from auliya_bc_hole_fp_audit import stage_c
from auliya_bc_local_fusion_one_to_one import verified_matches
from auliya_bc_local_fusion_pretopk import C_HASH, NATIVE_FLOOR, validator_for
from auliya_bc_local_fusion_score_overlap import PROTOCOL as SCORE_PROTOCOL, fp_type
from auliya_bc_paired_holes import ARM_HASHES, METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


PROTOCOL = 'auliya-bc-black-broken-same-box-v1'
SCORE_HASH = '975c940e08331c6494558f83ab913d608caa9a947b286648062c027f38353ddb'
BLACK = 5
BLACK_BROKEN = 6


def cohort(report):
    grouped = defaultdict(dict)
    rows = [r for r in report['rows'] if r['cls'] == BLACK and r['score'] >= .25 and not r['tp_mask50']]
    require(len(rows) == 27, 'Wrong high-score black FP census')
    for r in rows:
        if r['fp_type'] == 'other_class_box_overlap' and r['other_source'] == str(BLACK_BROKEN):
            require(r['native_row'] not in grouped[r['image']], 'Duplicate frozen FP')
            grouped[r['image']][r['native_row']] = r['score']
    require(sum(map(len, grouped.values())) == 26, 'Wrong frozen Biji Hitam Pecah overlap census')
    return dict(grouped)


def anchor_scores(assigned, raw_boxes, raw_scores, pair_ids, pair_classes, keep):
    require(pair_classes[keep[assigned]] == BLACK, 'Not the selected Biji Hitam detection')
    anchor = int(pair_ids[keep[assigned]])
    scores = raw_scores[anchor]
    p, q = float(scores[BLACK]), float(scores[BLACK_BROKEN])
    same = np.equal(raw_boxes[pair_ids[keep]], raw_boxes[anchor]).all(1)
    broken = pair_classes[keep] == BLACK_BROKEN
    on_anchor = np.flatnonzero(broken & (pair_ids[keep] == anchor))
    on_box = np.flatnonzero(broken & same)
    return dict(anchor=anchor, black_score=p, black_broken_score=q, broken_minus_black=q - p,
                relation='black_broken_higher' if q > p else 'black_higher' if p > q else 'tie',
                black_rank=int(1 + (scores > p).sum()),
                black_broken_rank=int(1 + (scores > q).sum()),
                top_class=int(scores.argmax()), rival_rows_same_anchor=on_anchor.tolist(),
                rival_rows_exact_box=on_box.tolist())


def inspect(scene, cached, selected, boxes, scores, pair_ids, pair_classes, keep):
    cls, y = np.asarray(cached['cls'], dtype=np.int64), np.asarray(cached['target'], dtype=np.int64)
    conf = np.asarray(cached['conf'])
    box = np.asarray(cached['box_iou'], dtype=np.float32).reshape(len(y), len(cls))
    mask = np.asarray(cached['mask_iou'], dtype=np.float32).reshape(len(y), len(cls))
    assignment, _ = verified_matches(mask, cls, y)[0]
    credited = set(assignment.values())
    result = []
    for j, old_score in selected.items():
        require(cls[j] == BLACK and j not in credited and conf[j] == old_score and
                fp_type(BLACK, y, box[:, j], mask[:, j]) == ('other_class_box_overlap', str(BLACK_BROKEN)),
                f'Frozen association drift: {scene} row {j}')
        eligible = np.flatnonzero((y != BLACK) & (box[:, j] >= .50))
        t = int(eligible[box[eligible, j].argmax()])
        record = anchor_scores(j, boxes, scores, pair_ids, pair_classes, keep)
        require(y[t] == BLACK_BROKEN and record['black_score'] == old_score, 'Wrong reconstructed anchor or GT')
        mate = assignment.get(t)
        result.append(dict(image=scene, native_row=j, target_annotation_index=t, fp_box_iou=float(box[t, j]),
                           fp_mask_iou=float(mask[t, j]), target_mask50_tp_row=mate,
                           target_mask50_tp_score=float(conf[mate]) if mate is not None else None,
                           same_anchor_rival_credited=mate in record['rival_rows_same_anchor'], **record))
    return result


def summarize(rows):
    def describe(values):
        return dict(zip(('min', 'q25', 'median', 'q75', 'max'),
                        map(float, np.quantile(values, [0., .25, .50, .75, 1.])), strict=True))

    return dict(
        fp_detections=len(rows), distinct_annotated_objects=len({(r['image'], r['target_annotation_index']) for r in rows}),
        score_relation=Counter(r['relation'] for r in rows),
        black_top_rank=sum(r['black_rank'] == 1 for r in rows),
        black_broken_top_rank=sum(r['black_broken_rank'] == 1 for r in rows),
        black_score=describe([r['black_score'] for r in rows]),
        black_broken_score=describe([r['black_broken_score'] for r in rows]),
        broken_minus_black=describe([r['broken_minus_black'] for r in rows]),
        same_anchor_rival_already_emitted=sum(bool(r['rival_rows_same_anchor']) for r in rows),
        same_exact_box_rival_already_emitted=sum(bool(r['rival_rows_exact_box']) for r in rows),
        same_anchor_rival_credited=sum(r['same_anchor_rival_credited'] for r in rows),
        associated_object_already_has_any_mask50_tp=sum(r['target_mask50_tp_row'] is not None for r in rows),
    )


def run(a):
    for path, digest in ((a.metadata, METADATA_SHA256), (a.bundle, PILOT_SHA256), (a.checkpoint, ARM_HASHES['RGB']),
                         (a.cache, C_HASH), (a.score_report, SCORE_HASH)):
        require(_sha256(path) == digest, f'Unpinned input: {path.name}')
    require(not a.output.exists() and ultralytics.__version__ == '8.4.96', 'Existing result or wrong runtime')
    cache = json.loads(a.cache.read_text(encoding='utf-8'))
    prior = json.loads(a.score_report.read_text(encoding='utf-8'))
    require(cache['role'] == 'C' and cache['full'] and cache['runtime'] == 'cpu' and
            cache['test_images_accessed'] is False and prior['test_images_accessed'] is False and
            prior['cache_sha256'] == C_HASH and prior['protocol'] == SCORE_PROTOCOL, 'Wrong frozen C report')
    selected = cohort(prior)
    out = {}
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix='auliya-black-rival-c-') as tmp:
        root = Path(tmp)
        data, _, pictures = stage_c(a.metadata, a.bundle, root)
        require(pictures == set(cache['rows']), 'Wrong C inventory')
        model = YOLO(str(a.checkpoint), task='segment')
        require(model.model.frequency_arm == 'RGB', 'Expected the pinned native RGB checkpoint')
        model.val(data=str(data), validator=validator_for(
            cache['rows'], selected, model.model.model[-1], out, inspect=inspect),
            split='val', imgsz=640, batch=8, conf=NATIVE_FLOOR, device='cpu', workers=0,
            plots=False, save_json=False, save_txt=False, project=str(root), name='rival', verbose=False)
    require(set(out) == set(selected), 'Missing replay scene')
    rows = [r for name in sorted(out) for r in out[name]]
    require(len(rows) == 26, 'Wrong replayed detection count')
    report = dict(protocol=PROTOCOL, scope='C only from B→C', training_executed=False,
                  detector_inference=True, test_images_accessed=False, score_or_threshold_changed=False,
                  cache_sha256=C_HASH, score_report_sha256=SCORE_HASH, checkpoint_sha256=ARM_HASHES['RGB'],
                  photos=len(out), results=summarize(rows), rows=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('metadata', 'bundle', 'checkpoint', 'cache', 'score-report', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    run(parser.parse_args())
