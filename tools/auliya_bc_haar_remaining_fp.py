"""Audit frozen Haar C survivors after the Berkulit Tanduk-only rule."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import box_iou, mask_iou

from auliya_bc_hole_fp_audit import ARM_HASHES, METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require, stage_c
from auliya_bc_hole_fp_sources import BOX_IOU, CONF, GT_AMBIGUITY, NEAR_SAME_BOX, SparseLoader
from auliya_bc_hole_rival_filter import HAAR_RULES, TARGET, select


RULE = 'berkulit_tanduk_only'
MASK_IOU = .50


def assigned_predictions(overlap, targets, classes):
    """Return GT→detection identity using the pinned native .50 matching order."""
    iou = overlap * (targets[:, None] == classes)
    pairs = np.argwhere(iou >= MASK_IOU)
    if len(pairs) > 1:
        pairs = pairs[iou[pairs[:, 0], pairs[:, 1]].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
    return {int(g): int(p) for g, p in pairs}


def score_relation(scores, eligible, target_score):
    if not eligible.any():
        return {'relation': 'not_emitted', 'best_score': None}
    s = float(scores[eligible].max())
    relation = 'higher' if s > target_score else 'lower' if s < target_score else 'tie'
    return {'relation': relation, 'best_score': s}


def describe_fp(j, boxes, scores, classes, targets, biou, miou, assigned, prediction_overlap):
    order = np.argsort(-biou[:, j], kind='stable')
    g = int(order[0]) if len(order) and biou[order[0], j] >= BOX_IOU else None
    eligible_gt = np.flatnonzero((targets == TARGET) & (miou[:, j] >= MASK_IOU))
    claimed = [int(k) for k in eligible_gt if k in assigned]
    row = {'score': float(scores[j]), 'candidate_index_after_filter': int(j),
           'box': boxes[j].tolist(), 'gt_index': g, 'source_class': int(targets[g]) if g is not None else None,
           'best_gt_box_iou': float(biou[:, j].max(initial=0)), 'max_gt_mask_iou': float(miou[:, j].max(initial=0)),
           'association_ambiguous': bool(g is not None and len(order) > 1 and biou[g, j] - biou[order[1], j] < GT_AMBIGUITY)}
    if claimed:
        dup_gt = max(claimed, key=lambda k: miou[k, j])
        row.update(cause='duplicate', duplicate_gt_index=dup_gt, duplicate_winner_score=float(scores[assigned[dup_gt]]))
    elif len(eligible_gt):
        row['cause'] = 'same_class_assignment_conflict'
    elif g is None:
        row['cause'] = 'box_miss_or_background'
    elif targets[g] == TARGET:
        row['cause'] = 'valid_box_mask_below_iou'
    else:
        correct_class = classes == targets[g]
        exact = np.all(boxes == boxes[j], axis=1)
        on_gt = biou[g] >= BOX_IOU
        row.update(cause='wrong_class', source_mask_iou=float(miou[g, j]),
                   correct_exact=score_relation(scores, correct_class & exact, scores[j]),
                   correct_near=score_relation(scores, correct_class & on_gt & (prediction_overlap >= NEAR_SAME_BOX), scores[j]),
                   correct_any_on_gt=score_relation(scores, correct_class & on_gt, scores[j]))
    return row


def capture_for(ref, selected, historical_traces, rows, counts):
    class Capture(SegmentationValidator):
        def get_dataloader(self, path, batch):
            require(self.args.overlap_mask, 'The historical overlap-mask policy changed')
            return SparseLoader(super().get_dataloader(path, batch), selected, full_batches=True)

        def update_metrics(self, preds, batch):
            for i, pred in enumerate(preds):
                name = Path(batch['im_file'][i]).name
                if name not in selected:
                    continue
                require(name not in counts, f'Repeated C image: {name}')
                old = ref[name]
                gt = self._prepare_batch(i, batch)
                scores = np.asarray(old['conf'])
                classes = pred['cls'].numpy().astype(int)
                targets = gt['cls'].numpy().astype(int)
                require(np.array_equal(classes, old['pred_cls']) and np.array_equal(targets, old['target_cls']) and
                        np.allclose(pred['conf'].numpy(), scores, rtol=0, atol=1e-6), f'Native stream changed: {name}')
                base = self._process_batch(pred, gt)
                require(all(np.array_equal(base[k], old[v]) for k, v in (('tp', 'tp_box'), ('tp_m', 'tp_mask'))),
                        f'Native TP flags changed: {name}')
                keep, removed = select(pred['bboxes'].numpy(), scores, classes, HAAR_RULES[RULE])
                trace = [{'rival': int(classes[q]), 'score_target': float(scores[p]), 'score_rival': float(scores[q]),
                          'was_mask_tp50': bool(base['tp_m'][p, 0]), 'was_box_tp50': bool(base['tp'][p, 0])}
                         for p, q in removed.items()]
                require(trace == historical_traces.get(name, []), f'Frozen suppression trace changed: {name}')
                filtered = {k: v[keep] for k, v in pred.items()}
                post = self._process_batch(filtered, gt)
                scores, classes = scores[keep], classes[keep]
                high = (classes == TARGET) & (scores >= CONF)
                counts[name] = {'before': mask_counts(np.asarray(old['pred_cls']), np.asarray(old['conf']), base['tp_m']),
                                'after': {kind: mask_counts(classes, scores, post[k])
                                          for kind, k in (('mask', 'tp_m'), ('box', 'tp'))}}
                fp = np.flatnonzero(high & ~post['tp_m'][:, 0])
                if not len(fp):
                    continue
                boxes = filtered['bboxes'].numpy()
                biou = box_iou(gt['bboxes'], filtered['bboxes']).numpy()
                miou = (mask_iou(gt['masks'].flatten(1), filtered['masks'].flatten(1).float()).numpy()
                        if len(targets) else np.zeros_like(biou))
                assigned = assigned_predictions(miou, targets, classes)
                require(set(assigned.values()) == set(np.flatnonzero(post['tp_m'][:, 0])), f'Mask match identity drift: {name}')
                near = box_iou(filtered['bboxes'][fp], filtered['bboxes']).numpy()
                rows[name] = [describe_fp(j, boxes, scores, classes, targets, biou, miou, assigned, near[i])
                              for i, j in enumerate(fp)]

        def get_stats(self):
            return {}

        def print_results(self):
            pass

    return Capture


def mask_counts(classes, scores, tp):
    high = (classes == TARGET) & (scores >= CONF)
    return {'tp': int((high & tp[:, 0]).sum()), 'fp': int((high & ~tp[:, 0]).sum())}


def overview(rows, names):
    all_rows = [r for scene in rows.values() for r in scene]
    wrong = [r for r in all_rows if r['cause'] == 'wrong_class']
    clear = [r for r in wrong if not r['association_ambiguous']]
    per_class = {}
    relations = ('higher', 'lower', 'tie', 'not_emitted')
    lookups = ('correct_exact', 'correct_near', 'correct_any_on_gt')

    def score_cases(items):
        return {key: {rel: sum(r[key]['relation'] == rel for r in items) for rel in relations} for key in lookups}

    for cls, n in Counter(r['source_class'] for r in wrong).most_common():
        subset = [r for r in clear if r['source_class'] == cls]
        per_class[names[cls]] = {'best_gt': n, 'clear_gt': len(subset), **score_cases(subset)}
    return {'fp': len(all_rows), 'fp_images': len(rows), 'causes': dict(Counter(r['cause'] for r in all_rows)),
            'wrong_class_by_gt': per_class, 'wrong_class_ambiguous': len(wrong)-len(clear),
            'wrong_class_also_has_source_mask_iou_at_50': sum(r['source_mask_iou'] >= MASK_IOU for r in wrong),
            'wrong_class_clear_score_relations': score_cases(clear)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('metadata', 'bundle', 'checkpoint', 'cache', 'breakdown', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    a = parser.parse_args()
    require(a.output.resolve() not in {a.cache.resolve(), a.breakdown.resolve()}, 'Do not overwrite an audit input')
    require(ultralytics.__version__ == '8.4.96', 'Require pinned Ultralytics 8.4.96')
    for p, sha in ((a.metadata, METADATA_SHA256), (a.bundle, PILOT_SHA256), (a.checkpoint, ARM_HASHES['HAAR'])):
        require(_sha256(p) == sha, f'Bad hash: {p.name}')
    ref_report = json.loads(a.breakdown.read_text(encoding='utf-8'))
    cache = json.loads(a.cache.read_text(encoding='utf-8'))
    require(ref_report['protocol'] == 'auliya-bc-haar-hole-rival-breakdown-v1' and
            ref_report['checkpoint_sha256'] == cache['checkpoint_sha256'] == ARM_HASHES['HAAR'] and cache['arm'] == 'HAAR' and
            ref_report['rules'][RULE] == list(HAAR_RULES[RULE]) and ref_report['target_class'] == TARGET and
            ref_report['training_executed'] is False and ref_report['test_images_accessed'] is False and
            ref_report['combined_reference_exact'] is True, 'Wrong frozen filter or Haar inputs')
    ref = cache['records']
    trace = ref_report['removals'][RULE]
    expected = ref_report['per_filter'][RULE]
    selected = {name for name, r in ref.items() if any(c == TARGET and s >= CONF
                for c, s in zip(r['pred_cls'], r['conf'], strict=True))}
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    rows, counts = {}, {}
    with TemporaryDirectory(prefix='auliya-haar-residual-fp-') as temp:
        root = Path(temp)
        data, names, inventory = stage_c(a.metadata, a.bundle, root/'c_only')
        require(set(ref) == inventory and names[TARGET] == 'biji_berlubang_lebih_satu' and
                names[HAAR_RULES[RULE][0]] == 'biji_kulit_tanduk', 'Wrong C inventory or class mapping')
        model = YOLO(str(a.checkpoint), task='segment')
        require(model.model.frequency_arm == 'HAAR' and model.model.model[-1].end2end, 'Wrong checkpoint output mode')
        print(f'Haar: replaying {len(selected)} C scenes with a target score >= {CONF}', flush=True)
        model.val(validator=capture_for(ref, selected, trace, rows, counts), data=str(data), split='val', imgsz=640,
                  batch=8, device='cpu', workers=0, plots=False, save_json=False, save_txt=False, verbose=False,
                  project=str(root/'runs'), name='haar_c')
    require(set(counts) == selected, 'A C scene was not analyzed')
    before = {k: sum(r['before'][k] for r in counts.values()) for k in ('tp', 'fp')}
    after = {kind: {k: sum(r['after'][kind][k] for r in counts.values()) for k in ('tp', 'fp')} for kind in ('mask', 'box')}
    key = str(CONF)
    target = str(TARGET)
    require(before == expected['baseline'][target]['mask']['at_iou_50'][key] == {'tp': 17, 'fp': 44}, 'Baseline count drift')
    require(all(after[k] == expected['filtered'][target][k]['at_iou_50'][key] for k in after) and
            after['mask'] == {'tp': 17, 'fp': 34}, 'Filtered count drift')
    summary = overview(rows, names)
    require(summary['fp'] == after['mask']['fp'], 'Missing or duplicated attribution rows')
    result = dict(protocol='auliya-bc-haar-remaining-fp-v1', scope='C only', c_images=len(ref), replayed_images=len(selected),
                  training_executed=False, test_images_accessed=False, filter_changed=False, thresholds_changed=False,
                  checkpoint_sha256=ARM_HASHES['HAAR'], breakdown_sha256=_sha256(a.breakdown), class_names=names,
                  audited_prediction_score=CONF, mask_iou=MASK_IOU, bbox_iou=BOX_IOU, near_box_iou=NEAR_SAME_BOX,
                  association_ambiguity_margin=GT_AMBIGUITY, counts_before=before, counts_after=after, summary=summary, rows=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
