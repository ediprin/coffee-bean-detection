"""Frozen Hitam/Hitam Pecah second-reader screen on official development only."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import copy, deepcopy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


PROTOCOL = 'auliya-af2-second-reader-v1'
TARGET = (5, 6)
MIN_CONF = 0.25
PAIR_IOU = 0.90
GT_IOU = 0.50
AP_TOLERANCE = 0.001  # 0.10 percentage points, inclusive
CHECKPOINTS = {
    'HAAR_MASK2_ISO': 'a7bc86b802bdd4e7cdc506c5f8d2fb45735806dc826afa9d406ea103995e4cc2',
    'AF2': '08ba964e2c579eefe8163de8b2fb5e4478b0f334c16d26e5274c8fbbcca181e9',
}
METRICS = ('mask_map50_95_18', 'bottom3_mask_ap50_95_18', 'worst_mask_ap50_95_18',
           'mask_ap95_18', 'box_map50_95_21')
TOOLS = Path(__file__).resolve().parent
EVIDENCE = TOOLS.parent / 'docs/evidence/auliya-experiments-2026-12-16'
DIRECTIONAL = EVIDENCE / 'auliya-directional-selectivity-v2/20261215T134641216796Z'
CROSSED = EVIDENCE / 'auliya-train-inference-crossed-v1/20261216T053631089852Z'


def route(ious, base_labels, base_scores, af_labels, af_scores):
    """Mutually unique best box match among all eligible detections, no GT."""
    eligible_base = np.flatnonzero(base_scores >= MIN_CONF)
    eligible_af = np.flatnonzero(af_scores >= MIN_CONF)
    overlap = ious[np.ix_(eligible_base, eligible_af)]
    if not overlap.size:
        return []
    changes = []
    for i, row in enumerate(overlap):
        j = int(row.argmax())
        value = row[j]
        bi, aj = int(eligible_base[i]), int(eligible_af[j])
        old, new = int(base_labels[bi]), int(af_labels[aj])
        col = overlap[:, j]
        if (value >= PAIR_IOU and int(col.argmax()) == i
                and np.count_nonzero(row == value) == np.count_nonzero(col == value) == 1
                and old in TARGET and new in TARGET and old != new):
            changes.append((bi, aj, float(value)))
    return changes


def transitions(gt_labels, before, after, assignment):
    counts = Counter()
    for i, truth in enumerate(gt_labels):
        j = assignment.get(i)
        was = j is not None and before[j] == truth
        now = j is not None and after[j] == truth
        counts[int(truth), 'both_correct' if was and now else 'both_wrong' if not was and not now
               else 'rescue' if now else 'damage'] += 1
    return counts


def load_pipeline():
    # The inherited notebook runner names these unchanged helpers without the auliya_ prefix.
    aliases = {
        'complementarity_audit': 'auliya_complementarity_audit',
        'controlled_cue_v1': 'auliya_controlled_cue_intervention',
        'directional_selectivity_v2': 'auliya_directional_selectivity_v2',
        'frequency_angular_response_surface': 'auliya_frequency_angular_response_surface',
        'frequency_attenuation_training': 'auliya_frequency_attenuation_training',
    }
    hashes = {}
    for short, full in aliases.items():
        source = TOOLS / f'{full}.py'
        hashes[full] = hashlib.sha256(source.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        spec = importlib.util.spec_from_file_location(short, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[short] = module
        spec.loader.exec_module(module)
    return sys.modules['frequency_attenuation_training'], sys.modules['complementarity_audit'].match, hashes


def _expected():
    def row(path, **keys):
        with path.open(newline='', encoding='utf-8') as f:
            result, = [row for row in csv.DictReader(f) if all(row[k] == v for k, v in keys.items())]
        return {k: float(result[k]) for k in METRICS}
    return {
        'AF2': row(DIRECTIONAL/'metrics.csv', arm='AF2', cue='identity'),
        'HAAR_MASK2_ISO': row(CROSSED/'crossed_metrics.csv', training_arm='T1_HAAR', inference_policy='ISO'),
    }


def run(development, haar, af2, out, device):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.metrics import box_iou
    from coffee_detector.auliya_mask2 import CommonMaskGridValidator
    from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    if ultralytics.__version__ != '8.4.210':
        raise RuntimeError('Expected Ultralytics 8.4.210')
    for key, cp in {'HAAR_MASK2_ISO': haar, 'AF2': af2}.items():
        if _sha256(cp) != CHECKPOINTS[key]:
            raise ValueError(f'Wrong checkpoint for {key}: {cp}')
    pipeline, match, hashes = load_pipeline()
    if pipeline.POLICIES['ISO'] != (.12, 0., .5):
        raise ValueError('ISO policy changed')
    data, _, allowed = pipeline.check_dataset(development)
    allowed = {key: Path(val).as_posix() for key, val in allowed.items()}
    # Path.as_posix() also normalizes the native Windows paths_for values.
    expect_gt = json.loads((DIRECTIONAL/'gt_fingerprints.json').read_text(encoding='utf-8'))
    if set(expect_gt) != set(allowed.values()):
        raise ValueError('Validation image inventory differs from frozen fingerprints')
    names = json.loads((data.parent/'official_fold_contract.json').read_text(encoding='utf-8'))['names']
    if [names[i] for i in TARGET] != ['biji_hitam', 'biji_hitam_pecah']:
        raise ValueError('Unexpected label map')
    out.mkdir(parents=True, exist_ok=False)

    af_boxes, input_hashes, changed_rows = {}, {}, []
    counts = Counter()
    seen_primary = set()
    endpoint = _expected()

    def array(t):
        return t.detach().cpu().numpy()

    def gt(validator, i, batch):
        image = allowed[str(Path(batch['im_file'][i]).resolve())]
        g = validator._prepare_batch(i, batch)
        labels = array(g['cls']).reshape(-1).astype(np.int64)
        sig = hashlib.sha256(labels.tobytes() + array(g['bboxes']).tobytes()
                             + array(g['masks']).astype(bool).tobytes()).hexdigest()
        if sig != expect_gt[image]:
            raise RuntimeError(f'GT geometry or raster changed: {image}')
        return image, g, labels

    def input_fingerprint(batch, record):
        for tensor, name in zip(batch['img'], batch['im_file'], strict=True):
            image = allowed[str(Path(name).resolve())]
            digest = hashlib.sha256(array(tensor).tobytes()).hexdigest()
            shape = tuple(tensor.shape)
            if record:
                if image in input_hashes:
                    raise RuntimeError(f'Duplicate AF2 image: {image}')
                input_hashes[image] = (shape, digest)
            elif input_hashes.get(image) != (shape, digest):
                raise RuntimeError(f'Raw input/letterbox mismatch: {image}')

    class AF2Reader(pipeline.validator_for('NONE', allowed=allowed)):
        def preprocess(self, batch):
            input_fingerprint(batch, record=True)
            return super().preprocess(batch)

        def update_metrics(self, preds, batch):
            for i, p in enumerate(preds):
                image, _, _ = gt(self, i, batch)
                af_boxes[image] = tuple(p[k].detach().cpu().clone() for k in ('bboxes', 'cls', 'conf'))
            return super().update_metrics(preds, batch)

    holder = []

    class Primary(pipeline.validator_for('ISO', allowed=allowed)):
        def preprocess(self, batch):
            input_fingerprint(batch, record=False)
            return super().preprocess(batch)

        def init_metrics(self, model):
            super().init_metrics(model)
            self.routed = copy(self)
            self.routed.metrics = deepcopy(self.metrics)
            holder.append(self.routed)

        def update_metrics(self, preds, batch):
            alternative = []
            for i, p in enumerate(preds):
                image, g, truth = gt(self, i, batch)
                if image in seen_primary:
                    raise RuntimeError(f'Duplicate primary image: {image}')
                seen_primary.add(image)
                ab, yl, ys = af_boxes[image]
                bl, bs = array(p['cls']), array(p['conf'])
                yl, ys = array(yl), array(ys)
                q = dict(p, cls=p['cls'].clone())
                overlaps = array(box_iou(p['bboxes'], ab.to(p['bboxes'])))
                changes = route(overlaps, bl, bs, yl, ys)
                assign = match(array(box_iou(g['bboxes'], p['bboxes'])), bs, MIN_CONF, GT_IOU)
                by_row = {j: k for k, j in assign.items()}
                for bi, aj, overlap in changes:
                    q['cls'][bi] = int(yl[aj])
                    k = by_row.get(bi)
                    changed_rows.append({'image': image, 'base_row': bi, 'af2_row': aj,
                                         'base_class': int(bl[bi]), 'af2_class': int(yl[aj]),
                                         'box_iou': overlap, 'base_score': float(bs[bi]), 'af2_score': float(ys[aj]),
                                         'matched_gt_index': k, 'matched_gt_class': int(truth[k]) if k is not None else None})
                counts.update(transitions(truth, bl, array(q['cls']), assign))
                if any(q[k] is not p[k] for k in p if k != 'cls'):
                    raise RuntimeError('Non-label output changed')
                alternative.append(q)
            # The native, class-aware mask and box TP matchers run independently for each endpoint.
            CommonMaskGridValidator.update_metrics(self.routed, alternative, batch)
            return super().update_metrics(preds, batch)

    def evaluate(cp, validator, name):
        print(f'VALIDATION ONLY: {name}', flush=True)
        model = YOLO(str(cp), task='segment')
        result = model.val(validator=validator, data=str(data), split='val', imgsz=640, mask_ratio=2,
                           batch=4, workers=0, device=device, half=False, conf=.001, iou=.7,
                           max_det=300, rect=True, plots=False, save_txt=False, save_json=False,
                           project=str(out), name=name)
        return _metrics(result)

    def drift(key, metrics):
        return {k: 100 * (metrics[k] - endpoint[key][k]) for k in METRICS}

    af = evaluate(af2, AF2Reader, 'AF2')
    if set(af_boxes) != set(expect_gt):
        raise RuntimeError('AF2 validation coverage changed')
    baseline = evaluate(haar, Primary, 'HAAR_MASK2_ISO')
    if seen_primary != set(expect_gt) or sum(counts.values()) != 376:
        raise RuntimeError('Primary validation coverage changed')
    routed, = holder
    routed.get_stats()
    routed.metrics.speed = {}  # offline rescoring is not a latency benchmark
    candidate = _metrics(routed.metrics)
    account = {names[k]: {label: counts[k, label] for label in ('both_correct', 'both_wrong', 'rescue', 'damage')}
               for k in range(len(names))}
    groups = {'target_pair': TARGET, 'primary18': [i for i in range(len(names)) if i not in REUSED_OBJECT_CLASSES],
              'other_classes': [i for i in range(len(names)) if i not in TARGET]}
    totals = {scope: {label: sum(counts[i, label] for i in ids)
                      for label in ('both_correct', 'both_wrong', 'rescue', 'damage')} for scope, ids in groups.items()}
    d = {'AF2': drift('AF2', af), 'HAAR_MASK2_ISO': drift('HAAR_MASK2_ISO', baseline)}
    pass_calibration = all(abs(v) <= 100 * AP_TOLERANCE for x in d.values() for v in x.values())
    report = {'protocol': PROTOCOL, 'evaluation_split': 'val', 'validation_images': len(seen_primary),
              'training_executed': False, 'test_images_accessed': False, 'seed_of_checkpoints': 0,
              'runtime': {'device': device, 'torch': str(torch.__version__), 'ultralytics': ultralytics.__version__},
              'checkpoints_sha256': CHECKPOINTS, 'inherited_code_sha256': hashes,
              'rule': {'af2_and_primary_min_conf': MIN_CONF, 'mutually_unique_box_iou_min': PAIR_IOU,
                       'confidence_reused': 'primary', 'target_class_ids': TARGET, 'iso_policy': pipeline.POLICIES['ISO'],
                       'gt_matching_conf': MIN_CONF, 'gt_matching_box_iou': GT_IOU},
              'box_mask_score_rows_unchanged': True, 'gt_and_raw_input_fingerprints_exact': True,
              'historical_metrics_reproduced_within_0_10_pp': pass_calibration, 'historical_drift_pp': d,
              'status': 'EXPLORATORY_VALIDATION' if pass_calibration else 'UNCONFIRMED_RUNTIME_ENDPOINT_DRIFT',
              'values': {'AF2': af, 'HAAR_MASK2_ISO': baseline, 'SECOND_READER': candidate},
              'delta_pp': {k: 100 * (candidate[k] - baseline[k]) for k in METRICS},
              'target_mask_delta_pp': {names[i]: 100 * (candidate['mask_ap_per_class'][names[i]]
                                            - baseline['mask_ap_per_class'][names[i]]) for i in TARGET},
              'relabeled_predictions': len(changed_rows), 'semantic_transitions': totals,
              'classwise_semantic_transitions': account}
    with (out/'relabeled_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ['image', 'base_row', 'af2_row', 'base_class', 'af2_class', 'box_iou', 'base_score', 'af2_score',
                  'matched_gt_index', 'matched_gt_class']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(changed_rows)
    (out/'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'relabeled_predictions', 'semantic_transitions',
                                            'historical_drift_pp', 'delta_pp', 'target_mask_delta_pp')}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in ('development', 'haar', 'af2', 'output'):
        parser.add_argument(f'--{parameter}', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    run(args.development, args.haar, args.af2, args.output.resolve(), args.device)
