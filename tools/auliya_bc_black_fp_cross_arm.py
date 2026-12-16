"""Follow the same RGB false-positive anchors into native AF2 and Haar."""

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
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import box_iou, mask_iou

from auliya_bc_black_broken_same_box import PROTOCOL as BASE_PROTOCOL, SCORE_HASH
from auliya_bc_black_pair_source_replay import CACHES, raw_refs
from auliya_bc_hole_fp_audit import stage_c
from auliya_bc_hole_fp_sources import SparseLoader
from auliya_bc_local_fusion_one_to_one import verified_matches
from auliya_bc_local_fusion_pretopk import C_HASH, NATIVE_FLOOR
from auliya_bc_paired_holes import ARM_HASHES, METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


PROTOCOL = 'auliya-bc-black-fp-cross-arm-v1'
BASE_HASH = '76d1840dc8b535f6e5d335ab635f4c251de1e8415f5ba8531dbcbbe5201b3789'
BLACK, BROKEN = 5, 6
ARMS = ('RGB', 'AF2', 'HAAR')


def aligned_anchors(boxes, reference, anchor):
    iou = box_iou(torch.as_tensor(reference, dtype=torch.float32).reshape(1, 4),
                  torch.as_tensor(boxes, dtype=torch.float32))[0].numpy()
    geometric = anchor if iou[anchor] == iou.max() else int(iou.argmax())
    return (anchor, float(iou[anchor])), (geometric, float(iou[geometric]))


def snapshot(anchor, iou, boxes, scores, native_anchors, emitted_cls, emitted_scores, target_tp):
    p = scores[anchor]
    selected = np.flatnonzero(native_anchors == anchor)
    return dict(anchor=anchor, pixels_xyxy=boxes[anchor].tolist(), iou_to_rgb=iou,
                black=float(p[BLACK]), black_broken=float(p[BROKEN]), raw_top1=int(p.argmax()),
                broken_over_black=bool(p[BROKEN] > p[BLACK]),
                emitted=[dict(row=int(i), cls=int(emitted_cls[i]), score=float(emitted_scores[i]))
                         for i in selected],
                black_emitted_at_025=bool(((emitted_cls[selected] == BLACK) & (emitted_scores[selected] >= .25)).any()),
                broken_emitted=bool((emitted_cls[selected] == BROKEN).any()),
                credited_broken_tp_here=target_tp in selected)


def validator_for(arm, refs, cache, head, original, result):
    class Capture(SegmentationValidator):
        def get_dataloader(self, path, batch_size):
            return SparseLoader(super().get_dataloader(path, batch_size), set(refs), full_batches=True)

        def postprocess(self, preds):
            native, _ = preds[0]
            branch = preds[1]['one2one']
            dense = head._inference(branch).transpose(1, 2).float()
            require(head.nc == 21 and not head.agnostic_nms and torch.equal(head.postprocess(dense), native),
                    'Dense anchors do not reproduce native top-k')
            self.grid = [list(f.shape[-2:]) + [int(s)] for f, s in zip(branch['feats'], head.stride, strict=True)]
            _, cls, idx = head.get_topk_index(dense[:, :, 4:25], head.max_det)
            self.dense = dense.cpu().numpy()
            self.native = native.cpu().numpy()
            self.ids = idx.squeeze(-1).cpu().numpy()
            self.cls = cls.squeeze(-1).cpu().numpy().astype(int)
            return super().postprocess(preds)

        def update_metrics(self, preds, batch):
            for i, pred in enumerate(preds):
                name = Path(batch['im_file'][i]).name
                if name not in refs:
                    continue
                require(name not in result, f'Repeated C scene: {name}')
                cached, gt = cache[name], self._prepare_batch(i, batch)
                y = gt['cls'].cpu().numpy().astype(np.int64)
                nc = pred['cls'].cpu().numpy().astype(np.int64)
                ns = pred['conf'].cpu().numpy()
                keep = np.flatnonzero(self.native[i, :, 4] > self.args.conf)[:self.args.max_det]
                native_anchors = self.ids[i, keep]
                boxes, scores = self.dense[i, :, :4], self.dense[i, :, 4:25]
                require(np.array_equal(nc, cached['pred_cls']) and np.array_equal(y, cached['target_cls']) and
                        np.allclose(ns, cached['conf'], rtol=0, atol=1e-6) and
                        np.array_equal(ns >= .25, np.asarray(cached['conf']) >= .25) and
                        np.array_equal(nc, self.cls[i, keep]) and
                        np.array_equal(boxes[native_anchors], pred['bboxes'].cpu().numpy()),
                        f'Native prediction alignment drift: {arm} {name}')
                overlaps = mask_iou(gt['masks'].flatten(1), pred['masks'].flatten(1).float()).cpu().numpy()
                tp = self.match_predictions(pred['cls'], gt['cls'], torch.from_numpy(overlaps)).cpu().numpy()
                require(np.array_equal(tp, cached['tp_mask']), f'Native mask TP drift: {arm} {name}')
                assigned, _ = verified_matches(overlaps, nc, y)[0]
                rows = {}
                for ref in refs[name]:
                    j, a, t = ref['native_row'], ref['anchor'], ref['target_annotation_index']
                    require(y[t] == BROKEN, 'Original Biji Hitam Pecah annotation not aligned')
                    mate = assigned.get(t)
                    if arm == 'RGB':
                        require(nc[j] == BLACK and native_anchors[j] == a and not tp[j, 0] and
                                float(scores[a, BLACK]) == ref['black_score'] and
                                float(scores[a, BROKEN]) == ref['black_broken_score'] and
                                int(scores[a].argmax()) == ref['top_class'] and mate == ref['target_mask50_tp_row'],
                                'Original RGB FP anchor did not replay')
                        same, geo = (a, 1.), (a, 1.)
                    else:
                        ref_grid = original[name][j]
                        require(self.grid == ref_grid['grid'], 'Same-anchor feature grids differ')
                        same, geo = aligned_anchors(boxes, ref_grid['same_anchor']['pixels_xyxy'], a)
                    rows[j] = dict(grid=self.grid, same_anchor=snapshot(*same, boxes, scores, native_anchors, nc, ns, mate),
                                   geometry=snapshot(*geo, boxes, scores, native_anchors, nc, ns, mate),
                                   any_native_broken_tp=mate is not None,
                                   any_native_broken_tp_score=float(ns[mate]) if mate is not None else None)
                result[name] = rows

        def get_stats(self):
            return {}

        def print_results(self):
            pass

    return Capture


def outcomes(b, f):
    if f['raw_top1'] == BROKEN:
        return 'black_broken_top1'
    if f['raw_top1'] != BLACK:
        return 'other_class_top1'
    return 'still_black_score_down' if f['black'] < b['black'] else 'still_black_score_not_down'


def summarize(rows, arm, mode, minimum_iou=None):
    eligible = [r for r in rows if minimum_iou is None or r[arm][mode]['iou_to_rgb'] >= minimum_iou]
    v = [r[arm][mode] for r in eligible]
    b = [r['RGB']['same_anchor'] for r in eligible]
    decisions = [outcomes(x, y) for x, y in zip(b, v, strict=True)]
    baseline_black = [i for i, x in enumerate(b) if x['raw_top1'] == BLACK]
    def median(key):
        return float(np.median([r[key] for r in v])) if v else None
    return dict(cases=len(v), iou_median=median('iou_to_rgb'), iou_min=min((r['iou_to_rgb'] for r in v), default=None),
                iou_at_least_090=sum(r['iou_to_rgb'] >= .90 for r in v),
                median_black_score=median('black'), median_broken_score=median('black_broken'),
                raw_outcomes=Counter(decisions), originally_black_top1_cases=len(baseline_black),
                originally_black_top1_outcomes=Counter(decisions[i] for i in baseline_black),
                black_score_decreased=sum(y['black'] < x['black'] for x, y in zip(b, v, strict=True)),
                broken_score_increased=sum(y['black_broken'] > x['black_broken'] for x, y in zip(b, v, strict=True)),
                broken_ahead_of_black=sum(r['broken_over_black'] for r in v),
                black_emitted_at_025=sum(r['black_emitted_at_025'] for r in v),
                broken_emitted=sum(r['broken_emitted'] for r in v),
                credited_broken_tp_here=sum(r['credited_broken_tp_here'] for r in v))


def run(a):
    for p, sha in ((a.metadata, METADATA_SHA256), (a.bundle, PILOT_SHA256), (a.reference, BASE_HASH)):
        require(_sha256(p) == sha, f'Wrong fixed artifact: {p.name}')
    require(not a.output.exists() and ultralytics.__version__ == '8.4.96', 'Wrong runtime or output exists')
    prior = json.loads(a.reference.read_text(encoding='utf-8'))
    require(prior['protocol'] == BASE_PROTOCOL and prior['cache_sha256'] == C_HASH and
            prior['score_report_sha256'] == SCORE_HASH and prior['test_images_accessed'] is False, 'Wrong RGB cohort')
    source = raw_refs(a)
    refs = defaultdict(list)
    for r in prior['rows']:
        refs[r['image']].append(r)
    require(len(refs) == 13 and sum(map(len, refs.values())) == 26 and all(
        len(v) == len({r['native_row'] for r in v}) for v in refs.values()), 'Wrong frozen case count')
    captured = {arm: {} for arm in ARMS}
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix='auliya-black-cross-c-') as t:
        root = Path(t)
        yaml, names, inventory = stage_c(a.metadata, a.bundle, root)
        require([names[i] for i in (BLACK, BROKEN)] == ['biji_hitam', 'biji_hitam_pecah'], 'Wrong ontology')
        for arm in ARMS:
            checkpoint = getattr(a, arm.lower())
            require(_sha256(checkpoint) == ARM_HASHES[arm] and set(source[arm]['records']) == inventory,
                    'Wrong checkpoint or C inventory')
            model = YOLO(str(checkpoint), task='segment')
            require(model.model.frequency_arm == arm, 'Wrong checkpoint runtime arm')
            print(f'{arm}: replay {len(refs)} C photos', flush=True)
            model.val(data=str(yaml), validator=validator_for(arm, refs, source[arm]['records'],
                      model.model.model[-1], captured['RGB'], captured[arm]), split='val', imgsz=640, batch=8,
                      conf=NATIVE_FLOOR, device='cpu', workers=0, plots=False, save_json=False, save_txt=False,
                      project=str(root), name=arm, verbose=False)
            require(set(captured[arm]) == set(refs), 'Missing captured scenes')
    rows = [dict(image=name, rgb_native_row=r['native_row'], target_annotation_index=r['target_annotation_index'],
                 **{arm: captured[arm][name][r['native_row']] for arm in ARMS})
            for name, entries in sorted(refs.items()) for r in entries]
    stats = {arm: dict(same_anchor=summarize(rows, arm, 'same_anchor'), geometry=summarize(rows, arm, 'geometry'),
                       geometry_iou090=summarize(rows, arm, 'geometry', .90),
                       associated_objects_with_any_mask50_tp=len({
                           (r['image'], r['target_annotation_index']) for r in rows if r[arm]['any_native_broken_tp']}))
             for arm in ARMS}
    report = dict(protocol=PROTOCOL, scope='C only', training_executed=False,
                  test_images_accessed=False, score_or_threshold_changed=False, reference_sha256=BASE_HASH,
                  caches_sha256=CACHES, scenes=13,
                  distinct_annotated_objects=len({(r['image'], r['target_annotation_index']) for r in rows}),
                  classes=dict(enumerate(names)), arms=stats, rows=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('rows', 'classes')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('metadata', 'bundle', 'reference', 'cache-dir', 'rgb', 'af2', 'haar', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    run(parser.parse_args())
