"""Audit native target-class TP and FP scores on every C validation image."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics.utils.metrics import ap_per_class

from auliya_bc_local_fusion_one_to_one import verified_matches
from auliya_bc_local_fusion_pretopk import C_HASH, CUTS, NATIVE_FLOOR
from auliya_bc_paired_holes import _sha256, _write_json, require
from coffee_detector.analysis.auliya_local_lab_haar import TARGET


PROTOCOL = 'auliya-bc-local-fusion-score-overlap-v1'
CLASS_NAMES = {5: 'Biji Hitam', 6: 'Biji Hitam Pecah', 11: 'Biji Pecah'}


def fp_type(predicted, labels, box, mask):
    same = labels == predicted
    if (same & (mask >= .50)).any():
        return 'same_class_mask_duplicate_or_conflict', None
    if (same & (box >= .50)).any():
        return 'same_class_box_weak_mask', None
    other = np.flatnonzero(~same & (box >= .50))
    if not other.size:
        return 'no_box_overlap_at_50', None
    best = other[int(box[other].argmax())]
    if ((labels[other] != labels[best]) & ((box[best] - box[other]) < .05)).any():
        return 'other_class_box_overlap', 'ambiguous'
    return 'other_class_box_overlap', str(labels[best])


def score_summary(tp, fp):
    if len(tp) == 0 or len(fp) == 0:
        return None
    fp = np.sort(fp)
    lower = np.searchsorted(fp, tp, side='left')
    equal = np.searchsorted(fp, tp, side='right') - lower
    return float((lower + .5 * equal).sum() / (len(tp) * len(fp)))


def describe(rows, n_gt):
    scores = np.asarray([r['score'] for r in rows])
    good = np.asarray([r['tp_mask50'] for r in rows], dtype=bool)
    tp, fp = scores[good], scores[~good]
    stats = dict(target_gt=n_gt, predictions=len(rows), tp_count=len(tp), fp_count=len(fp),
                 tp_quantiles={str(q): float(np.quantile(tp, q)) for q in (.25, .50, .75)} if tp.size else {},
                 fp_quantiles={str(q): float(np.quantile(fp, q)) for q in (.25, .50, .75)} if fp.size else {},
                 pairwise_tp_ranks_above_fp=score_summary(tp, fp),
                 fp_at_or_above_tp_median=int((fp >= np.median(tp)).sum()) if tp.size else None)
    cuts = {}
    for t in CUTS:
        kept = scores > t if t == NATIVE_FLOOR else scores >= t
        a, b = int((kept & good).sum()), int((kept & ~good).sum())
        wrong = [r for r, k in zip(rows, kept, strict=True) if k and not r['tp_mask50']]
        cuts[str(t)] = dict(tp=a, fp=b, fn=n_gt - a, precision=a / (a + b) if a + b else None,
                            recall=a / n_gt if n_gt else None,
                            fp_types=Counter(r['fp_type'] for r in wrong),
                            other_class_sources=Counter(r['other_source'] for r in wrong
                                                       if r['other_source'] is not None))
    stats['cuts'] = cuts
    return stats


def run(a):
    require(_sha256(a.cache) == C_HASH, 'Unpinned C cache')
    require(not a.output.exists() and ultralytics.__version__ == '8.4.96', 'Wrong version or existing output')
    cache = json.loads(a.cache.read_text(encoding='utf-8'))
    require(cache['role'] == 'C' and cache['full'] and len(cache['rows']) == 420 and
            cache['test_images_accessed'] is False and cache['offline_native_ap_max_error'] == 0,
            'Wrong frozen C scope')
    tp_matrices, all_scores, all_cls, all_y = [], [], [], []
    streams = defaultdict(list)
    support = Counter()
    for image, s in cache['rows'].items():
        y = np.asarray(s['target'], dtype=np.int64)
        cls = np.asarray(s['cls'], dtype=np.int64)
        scores = np.asarray(s['conf'])
        require(np.isfinite(scores).all() and (scores > NATIVE_FLOOR).all(), 'Unexpected native confidence')
        shape = (len(y), len(cls))
        box = np.asarray(s['box_iou'], dtype=np.float32).reshape(shape)
        mask = np.asarray(s['mask_iou'], dtype=np.float32).reshape(shape)
        mates = verified_matches(mask, cls, y)
        tp = np.zeros((len(cls), len(mates)), dtype=bool)
        for i, (gt_to_det, _) in enumerate(mates):
            tp[list(gt_to_det.values()), i] = True
        tp_matrices.append(tp)
        all_scores.append(scores)
        all_cls.append(cls)
        all_y.append(y)
        support.update(y.tolist())
        gt_by_detection = {p: g for g, p in mates[0][0].items()}
        for p in np.flatnonzero(np.isin(cls, TARGET)):
            c = int(cls[p])
            if tp[p, 0]:
                kind, source = None, None
            else:
                kind, source = fp_type(c, y, box[:, p], mask[:, p])
            streams[c].append(dict(image=image, native_row=int(p), cls=c, score=float(scores[p]),
                                   tp_mask50=bool(tp[p, 0]), gt_index=gt_by_detection.get(p),
                                   fp_type=kind, other_source=source))

    _, _, _, _, _, ap, ids, *_ = ap_per_class(
        *(np.concatenate(v) for v in (tp_matrices, all_scores, all_cls, all_y)))
    require(sum(support.values()) == 1265 and set(ids.tolist()) == set(range(21)), 'C target census mismatch')
    endpoint = dict(zip(ids.tolist(), ap.mean(1), strict=True))
    drift = max(abs(endpoint[int(c)] - v) for c, v in cache['native']['mask'].items())
    require(drift < 1e-8, f'Native mask AP replay drift: {drift}')
    per_class = {}
    for c in TARGET:
        i = ids.tolist().index(c)
        per_class[str(c)] = dict(name=CLASS_NAMES[c], ap50=float(ap[i, 0]), ap50_95=float(endpoint[c]),
                                **describe(streams[c], support[c]))
    flat = [r for c in TARGET for r in streams[c]]
    # The pooled count is useful, but do not pool score ranking across classes.
    totals = {}
    for t in map(str, CUTS):
        a_tp, a_fp, a_fn = (sum(v['cuts'][t][k] for v in per_class.values()) for k in ('tp', 'fp', 'fn'))
        totals[t] = dict(tp=a_tp, fp=a_fp, fn=a_fn, precision=a_tp / (a_tp + a_fp), recall=a_tp / (a_tp + a_fn))
    report = dict(protocol=PROTOCOL, scope='C only from B→C', training_executed=False, detector_inference=False,
                  test_images_accessed=False, score_or_threshold_changed=False, cache_sha256=C_HASH, images=420,
                  target_gt=sum(support[c] for c in TARGET), native_mask_ap_max_abs_drift=drift,
                  native_mask_tp_exact=True, per_class=per_class, pooled_cuts=totals, rows=flat)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
