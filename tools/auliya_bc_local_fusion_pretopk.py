"""Replay the frozen 113 out-of-route C errors at both native top-k stages."""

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
from ultralytics.utils.metrics import box_iou

from auliya_bc_fracture_region_labels import bc
from auliya_bc_hole_fp_audit import stage_c
from auliya_bc_hole_fp_sources import SparseLoader
from auliya_bc_local_lab_haar import ARM_HASHES, METADATA_SHA256, NATIVE_FLOOR, PILOT_SHA256, PROTOCOL
from auliya_bc_paired_holes import _sha256, _write_json, match, require
from coffee_detector.analysis.auliya_local_lab_haar import TARGET


AUDIT = 'auliya-bc-local-fusion-pretopk-v1'
C_HASH = '121c7f1c704f2f03c95167b6c571598451d30ea020fe0215ca86a18c781651d9'
RESULT_HASH = '33cecda5d5cc4a429539fafe3695feb843954b3b7ba4f55e9be21deaca7cfaac'
CUTS = (NATIVE_FLOOR, .05, .25)


def cohort(old):
    selected = {}
    for name, scene in old.items():
        rows = {m['row']: m for m in scene['matched_targets'] if scene['cls'][m['row']] not in TARGET}
        if rows:
            selected[name] = rows
    require(sum(map(len, selected.values())) == 113, 'Wrong frozen out-of-route cohort')
    return selected


def classify(score, iou, stage1, pairs, emitted, labels, true, same, floor=NATIVE_FLOOR):
    spatial = iou >= .50
    visible = (labels == true) & spatial[pairs] & emitted
    if (visible & same).any():
        return 'emitted_same_box'
    if visible.any():
        return 'emitted_other_box'
    above = spatial & (score > floor)
    if not above.any():
        return 'below_native_floor'
    if not above[stage1].any():
        return 'filtered_anchor_topk'
    require(not ((labels == true) & above[pairs]).any(), 'Above-floor true pair unexpectedly not emitted')
    return 'filtered_class_topk'


def details(gt_iou, gt_mask_iou, matched_row, family, true, boxes, scores, stage1, pair_ids, pair_classes,
            keep, k):
    anchor = int(pair_ids[keep[matched_row]])
    native_class = int(pair_classes[keep[matched_row]])
    winner_score = float(scores[anchor, native_class])
    true_scores = scores[:, true]
    same = np.equal(boxes[pair_ids], boxes[anchor]).all(axis=1)
    emitted = np.zeros(len(pair_ids), dtype=bool)
    emitted[keep] = True
    available = (pair_classes == true) & emitted
    # Mask IoUs use the aligned, frozen native cache; no oracle mask is fed to the detector.
    good_native = (gt_iou[pair_ids[keep]] >= .50) & (pair_classes[keep] == true)
    summary = {}
    for box_floor in (.50, .75):
        spatial = gt_iou >= box_floor
        after_anchor = spatial[stage1]
        after_pair = spatial[pair_ids] & available
        summary[f'{box_floor:.2f}'] = dict(
            spatial_anchors=int(spatial.sum()), max_raw=float(true_scores[spatial].max(initial=0.)),
            max_after_anchor_topk=float(true_scores[stage1][after_anchor].max(initial=0.)),
            max_emitted=float(true_scores[pair_ids][after_pair].max(initial=0.)),
        )
    return dict(family=family, native_row=matched_row, native_anchor=anchor, true_class=true,
                native_class=native_class, assigned_true_score=float(true_scores[anchor]),
                assigned_wrong_score=winner_score, assigned_true_rank=int(1 + (scores[anchor] > true_scores[anchor]).sum()),
                assigned_box_iou=float(gt_iou[anchor]), anchor_budget=k, class_pair_budget=len(pair_ids),
                best_emitted_mask_iou=float(gt_mask_iou[good_native].max(initial=0.)),
                true_emitted_same_anchor=bool((available & (pair_ids == anchor)).any()),
                disposition=classify(true_scores, gt_iou, stage1, pair_ids, emitted, pair_classes, true, same),
                alternatives=summary)


def validator_for(old, selected, head, records, inspect=None):
    class Capture(SegmentationValidator):
        def get_dataloader(self, path, batch_size):
            return SparseLoader(super().get_dataloader(path, batch_size), set(selected), full_batches=True)

        def postprocess(self, preds):
            native, _ = preds[0]
            dense = head._inference(preds[1]['one2one']).transpose(1, 2).float()
            require(not head.agnostic_nms and head.nc == 21 and torch.equal(head.postprocess(dense), native),
                    'Native two-stage top-k did not replay')
            scores = dense[:, :, 4:4 + head.nc]
            k = min(head.max_det, dense.shape[1])
            stage1 = scores.max(dim=-1).values.topk(k).indices
            _, classes, indices = head.get_topk_index(scores, head.max_det)
            self.raw_boxes = dense[:, :, :4].cpu()
            self.raw_scores = scores.cpu().numpy()
            self.stage1 = stage1.cpu().numpy()
            self.pairs = indices.squeeze(-1).cpu().numpy()
            self.classes = classes.squeeze(-1).cpu().numpy().astype(int)
            self.native = native.cpu()
            self.k = k
            return super().postprocess(preds)

        def update_metrics(self, preds, batch):
            for i, pred in enumerate(preds):
                name = Path(batch['im_file'][i]).name
                if name not in selected:
                    continue
                require(name not in records, 'Repeated validation scene')
                cached = old[name]
                gt = self._prepare_batch(i, batch)
                labels = gt['cls'].cpu().numpy().astype(int)
                classes = pred['cls'].cpu().numpy().astype(int)
                boxes = pred['bboxes'].cpu().numpy()
                conf = pred['conf'].cpu().numpy()
                ids = self.pairs[i]
                keep = np.flatnonzero(self.native[i, :, 4].numpy() > self.args.conf)[:self.args.max_det]
                ip = box_iou(gt['bboxes'].cpu(), pred['bboxes'].cpu()).numpy()
                require(np.array_equal(classes, cached['cls']) and np.array_equal(conf, cached['conf']) and
                        np.array_equal(labels, cached['target']) and np.array_equal(ip, cached['box_iou']) and
                        np.array_equal(boxes, self.raw_boxes[i, ids[keep]].numpy()) and
                        np.array_equal(classes, self.classes[i, keep]), f'Frozen candidate drift in {name}')
                if inspect is not None:
                    records[name] = inspect(name, cached, selected[name], self.raw_boxes[i].numpy(),
                                            self.raw_scores[i], ids, self.classes[i], keep)
                    continue
                # Reconstruct the exact geometry-only primary matching used by the local screen.
                primaries = list({tuple(b): j for j, b in reversed(list(enumerate(boxes)))}.values())
                primaries.sort()
                mapped = {primaries[p]: target for target, p in match(ip[:, primaries]).items()}
                raw = box_iou(gt['bboxes'].cpu(), self.raw_boxes[i]).numpy()
                require(np.array_equal(raw[:, ids[keep]], ip), f'Dense-to-native box mapping drift in {name}')
                scene = []
                for j, case in selected[name].items():
                    t = mapped[j]
                    require(labels[t] == case['target'] and classes[j] not in TARGET, 'Frozen target matching drift')
                    scene.append(dict(image=name, **details(raw[t], np.asarray(cached['mask_iou'][t]), j,
                        case['family'], int(labels[t]), self.raw_boxes[i].numpy(), self.raw_scores[i],
                        self.stage1[i], ids, self.classes[i], keep, self.k)))
                records[name] = scene

        def get_stats(self):
            return {}

        def print_results(self):
            pass

    return Capture


def summarize(rows):
    cuts = {}
    for iou in ('0.50', '0.75'):
        levels = {}
        for t in CUTS:
            def passes(s):
                return s > t if t == NATIVE_FLOOR else s >= t
            values = [r['alternatives'][iou] for r in rows]
            levels[str(t)] = {k: sum(passes(r[k]) for r in values)
                              for k in ('max_raw', 'max_after_anchor_topk', 'max_emitted')}
        cuts[iou] = levels
    return dict(cases=len(rows), provisional_families=len({r['family'] for r in rows}),
                disposition=Counter(r['disposition'] for r in rows),
                median_assigned_true_score=float(np.median([r['assigned_true_score'] for r in rows])),
                median_assigned_wrong_score=float(np.median([r['assigned_wrong_score'] for r in rows])),
                median_assigned_true_rank=float(np.median([r['assigned_true_rank'] for r in rows])),
                median_best_raw_true_score_iou50=float(np.median([r['alternatives']['0.50']['max_raw'] for r in rows])),
                true_top3_at_assigned_anchor=sum(r['assigned_true_rank'] <= 3 for r in rows),
                emitted_true_with_box_and_mask_iou50=sum(r['best_emitted_mask_iou'] >= .50 for r in rows),
                availability=cuts)


def run(a):
    for path, expected in ((a.metadata, METADATA_SHA256), (a.bundle, PILOT_SHA256),
                           (a.checkpoint, ARM_HASHES['RGB']), (a.cache, C_HASH), (a.screen, RESULT_HASH)):
        require(_sha256(path) == expected, f'Unpinned audit input: {path.name}')
    require(not a.output.exists() and ultralytics.__version__ == '8.4.96', 'Unsafe destination or wrong runtime')
    cached = bc(a.cache, PROTOCOL)
    screen = json.loads(a.screen.read_text(encoding='utf-8'))
    require(cached['role'] == 'C' and cached['full'] and cached['runtime'] == 'cpu' and
            cached['offline_native_ap_max_error'] == 0 and screen['C_sha256'] == C_HASH and
            screen['test_images_accessed'] is False and
            screen['C_opportunity']['wrong_outside_usable_route'] == 113, 'Wrong frozen C endpoints')
    old = cached['rows']
    selected = cohort(old)
    records = {}
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix='auliya-pretopk-c-') as tmp:
        root = Path(tmp)
        yaml, names, inventory = stage_c(a.metadata, a.bundle, root)
        require(inventory == set(old), 'C inventory differs from cache')
        model = YOLO(str(a.checkpoint), task='segment')
        require(model.model.frequency_arm == 'RGB', 'Not the pinned RGB checkpoint')
        model.val(data=str(yaml), validator=validator_for(old, selected, model.model.model[-1], records),
                  split='val', imgsz=640, batch=8, conf=NATIVE_FLOOR, device='cpu', workers=0,
                  plots=False, save_json=False, save_txt=False, project=str(root), name='dense', verbose=False)
    require(set(selected) == set(records), 'Missing replay scenes')
    rows = [r for name in sorted(records) for r in records[name]]
    require(len(rows) == 113, 'Wrong replay case count')
    report = dict(protocol=AUDIT, scope='C only from B→C', training_executed=False, test_images_accessed=False,
                  score_or_threshold_changed=False, cache_sha256=C_HASH, screen_sha256=RESULT_HASH,
                  checkpoint_sha256=ARM_HASHES['RGB'], scenes=len(records), budgets=sorted({
                      (r['anchor_budget'], r['class_pair_budget']) for r in rows}),
                  pooled=summarize(rows), classwise={names[i]: summarize([r for r in rows if r['true_class'] == i])
                                                      for i in TARGET}, rows=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('rows', 'classwise')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('metadata', 'bundle', 'checkpoint', 'cache', 'screen', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    run(parser.parse_args())
