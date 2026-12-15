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
MARGIN_RIVALS = {'bertutul': 2, 'berlubang_satu': 1}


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


def exact_rival_margins(j, boxes, scores, classes):
    exact = np.all(boxes == boxes[j], axis=1)
    target_score = float(scores[j])
    result = {}
    for name, rival in MARGIN_RIVALS.items():
        score = score_relation(scores, exact & (classes == rival), target_score)['best_score']
        result[name] = {'score': score, 'margin': target_score-score if score is not None else None}
    return result


def capture_for(ref, selected, historical_traces, rows, counts, margin_rows=None, visual_capture=None):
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
                boxes = filtered['bboxes'].numpy()
                if visual_capture is not None:
                    visual_capture(name,batch['img'][i],gt,boxes,high,filtered,post['tp_m'][:,0])
                if margin_rows is not None:
                    margin_rows[name] = [dict(index=int(j), score=float(scores[j]), tp=bool(post['tp_m'][j, 0]),
                                              rival_margins=exact_rival_margins(j, boxes, scores, classes))
                                         for j in np.flatnonzero(high)]
                fp = np.flatnonzero(high & ~post['tp_m'][:, 0])
                if not len(fp):
                    continue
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


def margin_comparison(tp, fp, feature):
    def group(rows):
        values = [(feature(r), r['score']) for r in rows]
        observed = [(v,s) for v,s in values if v is not None]
        return np.asarray(observed, dtype=float).reshape(-1,2), len(rows)-len(observed)

    def stats(x, missing):
        return dict(n=len(x), missing=missing, minimum=float(x.min()) if len(x) else None,
                    median=float(np.median(x)) if len(x) else None, maximum=float(x.max()) if len(x) else None,
                    negative=int((x<0).sum()), zero=int((x==0).sum()))

    def concordance(t, f):
        pairs = t[:,None]-f
        return float(((pairs>0).sum()+.5*(pairs==0).sum())/pairs.size) if pairs.size else None

    t, t_missing = group(tp)
    f, f_missing = group(fp)
    return dict(tp=stats(t[:,0],t_missing), fp=stats(f[:,0],f_missing),
                observed_ranges_overlap=bool(t[:,0].min()<=f[:,0].max() and f[:,0].min()<=t[:,0].max()) if len(t) and len(f) else None,
                all_observed_tp_above_all_fp=bool(t[:,0].min()>f[:,0].max()) if len(t) and len(f) else None,
                concordance_tp_higher=concordance(t[:,0],f[:,0]),
                same_subset_target_score_concordance=concordance(t[:,1],f[:,1]))


def margin_breakdown(captures, fp_rows):
    tp, by_class, fp = [], {k:[] for k in MARGIN_RIVALS}, []
    id_to_name = {v:k for k,v in MARGIN_RIVALS.items()}
    for image, detections in captures.items():
        gt_rows = {r['candidate_index_after_filter']:r for r in fp_rows.get(image, [])}
        require(set(gt_rows) == {r['index'] for r in detections if not r['tp']}, f'FP identities changed: {image}')
        for r in detections:
            if r['tp']:
                tp.append(dict(r, image=image, source='berlubang_lebih_dari_satu'))
                continue
            label = gt_rows[r['index']]
            source = id_to_name.get(label['source_class'])
            if source is None:
                continue
            require(label['cause']=='wrong_class' and not label['association_ambiguous'] and label['score']==r['score'],
                    f'FP rival calibration changed: {image}')
            require(label['correct_exact']['best_score']==r['rival_margins'][source]['score'],
                    f'FP same-box score changed: {image}')
            item = dict(r, image=image, source=source)
            by_class[source].append(item)
            fp.append(item)
    require(len(tp)==17 and [len(by_class[k]) for k in MARGIN_RIVALS]==[14,7], 'Wrong margin cohort counts')

    def margin(r, k):
        return r['rival_margins'][k]['margin']

    def two(r):
        return tuple(margin(r,k) for k in MARGIN_RIVALS)

    def strictest(r):
        values = two(r)
        return min(values) if None not in values else None

    t_both, f_both = ([two(r) for r in rows if None not in two(r)] for rows in (tp,fp))
    # Any such pair cannot be cleanly separated by a score monotone in both margins.
    dominating_pairs = sum(all(f>=t for f,t in zip(b,a,strict=True)) for a in t_both for b in f_both)
    return dict(cohorts=[*tp,*fp], rival_specific={k:margin_comparison(tp,by_class[k],lambda r:margin(r,k)) for k in MARGIN_RIVALS},
                pooled_fp={k:margin_comparison(tp,fp,lambda r:margin(r,k)) for k in MARGIN_RIVALS},
                strongest_rival_complete_cases=margin_comparison(tp,fp,strictest),
                target_score_control=margin_comparison(tp,fp,lambda r:r['score']),
                two_margin_dominance={'fp_at_least_as_large_in_both':dominating_pairs,'comparable_pairs':len(t_both)*len(f_both)},
                distinct_images={'tp':len({r['image'] for r in tp}), 'fp':len({r['image'] for r in fp})})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('metadata', 'bundle', 'checkpoint', 'cache', 'breakdown', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--margin-reference', type=Path,
                        help='Audit exact-box margins against a prior residual-FP report; no threshold sweep')
    parser.add_argument('--visual-cohort',type=Path,help='Frozen C margin result to reproduce before rendering crops')
    parser.add_argument('--visual-dir',type=Path,help='New directory for anonymized source/Haar contact sheets')
    a = parser.parse_args()
    require((a.visual_cohort is None and a.visual_dir is None) or
            (a.visual_cohort is not None and a.visual_dir is not None and a.margin_reference is not None),
            'Visual capture requires a frozen margin cohort, residual report and new output directory')
    paths = (a.cache,a.breakdown,a.margin_reference,a.visual_cohort)
    require(a.output.resolve() not in {p.resolve() for p in paths if p is not None}, 'Do not overwrite an audit input')
    require(ultralytics.__version__ == '8.4.96', 'Require pinned Ultralytics 8.4.96')
    for p, sha in ((a.metadata, METADATA_SHA256), (a.bundle, PILOT_SHA256), (a.checkpoint, ARM_HASHES['HAAR'])):
        require(_sha256(p) == sha, f'Bad hash: {p.name}')
    ref_report = json.loads(a.breakdown.read_text(encoding='utf-8'))
    cache = json.loads(a.cache.read_text(encoding='utf-8'))
    margin_ref = json.loads(a.margin_reference.read_text(encoding='utf-8')) if a.margin_reference is not None else None
    captures = {} if margin_ref is not None else None
    visual_ref = None
    if a.visual_cohort is not None:
        visual_ref = json.loads(a.visual_cohort.read_text(encoding='utf-8'))
        require(not a.visual_dir.exists() and visual_ref['protocol']=='auliya-bc-haar-hole-margin-v1' and
                visual_ref['scope']=='C only' and len(visual_ref['rows'])==38 and
                visual_ref['test_images_accessed'] is False and visual_ref['training_executed'] is False,
                'Wrong visual cohort or existing output directory')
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
        if margin_ref is not None:
            require([names[k] for k in MARGIN_RIVALS.values()]==['biji_bertutul_tutul','biji_berlubang_satu'],
                    'Wrong rival class mapping')
        model = YOLO(str(a.checkpoint), task='segment')
        require(model.model.frequency_arm == 'HAAR' and model.model.model[-1].end2end, 'Wrong checkpoint output mode')
        visual_capture = None
        if visual_ref is not None:
            from auliya_bc_haar_hole_visual import collector
            visual_capture, crops = collector(visual_ref['rows'],model.model.input_enhancer)
        print(f'Haar: replaying {len(selected)} C scenes with a target score >= {CONF}', flush=True)
        model.val(validator=capture_for(ref, selected, trace, rows, counts, captures, visual_capture), data=str(data), split='val', imgsz=640,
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
    if margin_ref is not None:
        require(margin_ref==result, 'Prior residual C report did not reproduce exactly')
        breakdown = margin_breakdown(captures, rows)
        result.pop('rows')
        result.update(protocol='auliya-bc-haar-hole-margin-v1', margin_reference_sha256=_sha256(a.margin_reference),
                      residual_reference_exact=True, margin_rivals=MARGIN_RIVALS, threshold_search_executed=False,
                      margin_summary={k:v for k,v in breakdown.items() if k!='cohorts'}, rows=breakdown['cohorts'])
    if visual_ref is not None:
        from auliya_bc_haar_hole_visual import write_panels
        require(visual_ref==result,'Frozen C margin cohort did not reproduce exactly')
        write_panels(result['rows'],crops,a.visual_dir,_sha256(a.visual_cohort))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
