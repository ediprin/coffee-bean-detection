"""Paste as one Kaggle code cell after the original SHAPECOEF1 setup cell."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


CHECKPOINTS = {
    'RGB': '659aecdb973e1a6b79adeb0d9b1ec6b633b7c50397abc72f8c15f334c8ea64b9',
    'SHAPECOEF1': '303c7bf4feac8a521b8b99972ad543238a3850be84d9ae4513b7829cc7c4cf30',
}
CHECKPOINT_OVERRIDE = {}  # optional: {'RGB': '/path/to/last.pt', 'SHAPECOEF1': '/path/to/last.pt'}
TOP_K, IOU, CONF = 500, .50, .25


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def find_checkpoint(arm, input_root, output_root, override=None):
    local = output_root / arm / 'weights/last.pt'
    mounted = sorted(p for p in input_root.rglob('last.pt')
                     if p.parent.name == 'weights' and p.parent.parent.name == arm)
    options = [Path(override)] if override else [local, *mounted]
    for path in dict.fromkeys(options):
        if (path.is_file() and (path.parents[1] / 'validation_result.json').is_file()
                and sha(path) == CHECKPOINTS[arm]):
            return path
    raise FileNotFoundError(f'{arm}: last.pt epoch 50 dan validation_result.json belum terbaca. '
                            'Pasang Notebook Output dari Save Version training, bukan reports.zip. '
                            f'Path yang diperiksa: {options}')


def preselection(head, prediction, top_k=TOP_K):
    require(isinstance(prediction, (tuple, list)) and len(prediction) == 2
            and isinstance(prediction[1], dict) and 'one2one' in prediction[1],
            'Raw one2one tidak tersedia; gunakan checkpoint PyTorch native.')
    raw = prediction[1]['one2one']
    boxes = head._get_decode_boxes(raw).transpose(1, 2)
    scores = raw['scores'].sigmoid().transpose(1, 2)
    native = prediction[0][0]  # YOLO head output after top-k, before validator confidence filter.
    require(head.end2end and boxes.shape[:2] == scores.shape[:2] and scores.shape[-1] == head.nc
            and boxes.shape[-1] == 4 and native.shape[-1] == 6 + head.nm,
            'Unexpected YOLO26-seg output layout')
    top = scores.amax(-1).topk(min(top_k, scores.shape[1]), dim=1).indices
    return boxes, scores, top, native


def candidate_states(raw_iou, probs, top, native_has_target, final_has_target, final_state, focus, names):
    """One object; separate raw eligibility, native top-k, and final one-to-one matching."""
    raw_match = raw_iou >= IOU
    top_iou = raw_iou[top]
    top_match = top_iou >= IOU
    top_scores = probs[top, focus][top_match]
    any_raw, any_top = bool(raw_match.any()), bool(top_match.any())
    target_all = bool(((probs[:, focus] >= CONF) & raw_match).any())
    target_top = bool((top_scores >= CONF).any())
    require(not target_top or target_all, 'Top-500 candidates must be a subset of raw anchors')
    require(not final_has_target or native_has_target, 'Final qualifying target prediction absent from native output')
    if final_state == 'correct':
        require(final_has_target, 'Correct final match has no eligible target detection')
        stage = 'final_correct'
    elif final_has_target:
        stage = 'final_target_exists_but_one_to_one_not_correct'
    elif native_has_target:
        stage = 'native_target_dropped_by_final_filter'
    elif target_all:
        stage = 'raw_target_score_pass_but_native_topk_dropped'
    elif any_raw:
        stage = 'raw_geometry_but_target_score_below_threshold'
    else:
        stage = 'no_raw_geometry'
    record = {'raw_all_iou05': any_raw, 'raw_top500_iou05': any_top, 'raw_all_target_at_025': target_all,
              'raw_top500_target_at_025': target_top, 'native_topk_target_at_025': native_has_target,
              'final_any_target_at_025': final_has_target, 'final_one_to_one': final_state,
              'first_failure': stage, 'raw_all_max_iou': float(raw_iou.max()),
              'top500_max_target_score_at_iou05': float(top_scores.max()) if any_top else None}
    # Rank and rival refer to the best-geometric-match anchor within the audit's top-500 pool.
    if any_top:
        row = probs[top[top_iou.argmax()]]
        rivals = row.clone()
        rivals[focus] = -1
        rival = int(rivals.argmax())
        record.update(top500_best_iou=float(top_iou.max()), rank_at_best_iou=1 + int((row > row[focus]).sum()),
                      score_at_best_iou=float(row[focus]), rival_at_best_iou=names[rival],
                      target_minus_rival_at_best_iou=float(row[focus] - row[rival]))
    return record


def summarize(objects):
    flags = ('raw_all_iou05', 'raw_top500_iou05', 'raw_all_target_at_025', 'raw_top500_target_at_025',
             'native_topk_target_at_025', 'final_any_target_at_025')
    rows = list(objects.values())
    ranked = [r for r in rows if r['raw_top500_iou05']]
    return {'targets': len(rows), **{f: sum(r[f] for r in rows) for f in flags},
            'top1_at_best_iou': sum(r['rank_at_best_iou'] == 1 for r in ranked),
            'mean_rank_at_best_iou': sum(r['rank_at_best_iou'] for r in ranked) / len(ranked) if ranked else None,
            'top500_raw_rivals': dict(Counter(r['rival_at_best_iou'] for r in ranked if r['rank_at_best_iou'] > 1)),
            'final_states': dict(Counter(r['final_one_to_one'] for r in rows)),
            'first_failure': dict(Counter(r['first_failure'] for r in rows)),
            'final_wrong_destinations': dict(Counter(r['final_label'] for r in rows if r['final_one_to_one'] == 'wrong'))}


def make_validator(expected, records, diag, seen):
    import numpy as np
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.models.yolo.segment import SegmentationValidator
    from ultralytics.utils.metrics import box_iou
    from coffee_detector.analysis.auliya_box_consensus import matched_indices
    from coffee_detector.auliya_shape_coeff import FOCUS

    class PredictionFlowValidator(SegmentationValidator):
        def init_metrics(self, model):
            super().init_metrics(model)
            self.audit_head = model.model.model[-1]  # AutoBackend -> model -> head

        def postprocess(self, pred):
            self.audit_raw = preselection(self.audit_head, pred)
            return super().postprocess(pred)

        def update_metrics(self, predictions, batch):
            raw_boxes, probs, top, native = self.audit_raw
            for i, pred in enumerate(predictions):
                truth = DetectionValidator._prepare_batch(self, i, batch)
                path = Path(truth['im_file']).resolve()
                require(path in expected and path not in seen, f'Unexpected validation image: {path}')
                seen.add(path)
                gt, labels, conf = truth['cls'], pred['cls'], pred['conf']
                ious = box_iou(truth['bboxes'], pred['bboxes'])
                pairs = matched_indices(ious.cpu().numpy(), conf.cpu().numpy())
                focus_indices = np.flatnonzero(gt.cpu().numpy() == FOCUS).tolist()
                eligible = conf >= CONF
                tp = self.match_predictions(labels[eligible], gt, ious[:, eligible])[:, 0]
                diag['targets'] += len(focus_indices)
                diag['target_matched'] += sum(k in pairs for k in focus_indices)
                diag['target_correct'] += sum(k in pairs and int(labels[pairs[k]]) == FOCUS for k in focus_indices)
                diag['target_fp'] += int(((labels[eligible] == FOCUS) & ~tp).sum())
                diag['all_fp'] += int((~tp).sum())
                if not focus_indices:
                    continue
                gt_focus = truth['bboxes'][focus_indices]
                raw_overlap = box_iou(gt_focus, raw_boxes[i])
                native_overlap = box_iou(gt_focus, native[i, :, :4])
                native_correct_score = (native[i, :, 5] == FOCUS) & (native[i, :, 4] >= CONF)
                final_correct_score = (labels == FOCUS) & eligible
                for j, k in enumerate(focus_indices):
                    label = int(labels[pairs[k]]) if k in pairs else None
                    final = 'miss' if label is None else ('correct' if label == FOCUS else 'wrong')
                    row = candidate_states(raw_overlap[j], probs[i], top[i],
                                           bool(((native_overlap[j] >= IOU) & native_correct_score).any()),
                                           bool(((ious[k] >= IOU) & final_correct_score).any()), final,
                                           FOCUS, self.names)
                    row['final_label'] = self.names[label] if label is not None else None
                    records[f'{path.name}:{k}'] = row
            del self.audit_raw
            return super().update_metrics(predictions, batch)

    return PredictionFlowValidator


def run_prediction_flow(development, weights, checkpoints, output):
    import torch
    from ultralytics import YOLO
    from coffee_detector.experiments.run_auliya_shape_coeff import (
        BATCH, EPOCHS, IMAGE_SIZE, _load_stage, _summarize_masks, _write_json, run_contract, verify,
    )

    data = verify(development, weights)
    expected = {p.resolve() for p in (data.parent / 'val/images').glob('*.jpg')}
    require(len(expected) == 420 and torch.cuda.is_available() and torch.cuda.get_device_name(0) == 'Tesla T4',
            'Butuh val C (420 gambar) dan Tesla T4 seperti run asli')
    references = {}
    for arm, checkpoint in checkpoints.items():
        ref = json.loads((checkpoint.parents[1] / 'validation_result.json').read_text(encoding='utf-8'))
        require(sha(checkpoint) == ref['checkpoint_sha256'] == CHECKPOINTS[arm]
                and ref['run_contract'] == run_contract(arm, '0') and ref['evaluation_split'] == 'val'
                and ref['test_images_accessed'] is False, f'{arm}: kontrak atau runtime berbeda dari training')
        require(_load_stage(checkpoint, arm)[0] == EPOCHS, f'{arm}: checkpoint bukan epoch 50')
        references[arm] = ref

    records, arms = {}, {}
    with TemporaryDirectory(prefix='auliya-shape-prediction-flow-') as temp:
        for arm, checkpoint in checkpoints.items():
            found, diag, seen = {}, Counter(), set()
            y = YOLO(str(checkpoint), task='segment')
            print(f'VALIDASI C {arm}: raw → native top-k → output akhir', flush=True)
            v = y.val(validator=make_validator(expected, found, diag, seen), data=str(data), split='val',
                      imgsz=IMAGE_SIZE, batch=BATCH, device='0', project=str(Path(temp) / arm),
                      conf=.001, plots=False, verbose=False)
            require(seen == expected and len(found) == diag['targets'] == 60, 'Inventaris validasi C berubah')
            errors = {}
            for name, metrics in (('box', v.box), ('mask', v.seg)):
                reference_ap = references[arm][name][f'{name}_ap_per_class']
                observed = _summarize_masks(metrics, v.names)['mask_ap_per_class']
                require(reference_ap.keys() == observed.keys(), f'{arm}: kelas AP berbeda')
                errors[name] = max(abs(reference_ap[k] - observed[k]) for k in observed)
            require(dict(diag) == references[arm]['focus_at_conf025_iou050'] and max(errors.values()) <= 1e-6,
                    f'{arm}: endpoint tidak cocok: {dict(diag)}, galat AP {errors}')
            arms[arm] = {'calibration_max_ap_error': errors, **summarize(found)}
            records[arm] = found

    rgb, shape = (records[arm] for arm in CHECKPOINTS)
    require(rgb.keys() == shape.keys(), 'RGB dan SHAPECOEF1 tidak mengikuti objek yang sama')
    paired = {}
    for name in ('first_failure', 'final_one_to_one'):
        paired[name] = dict(Counter(f'{rgb[k][name]} → {shape[k][name]}' for k in rgb))
    report = {'checkpoint_sha256': CHECKPOINTS, 'split': 'val', 'images': len(expected),
              'raw_top_k': TOP_K, 'iou': IOU, 'operating_confidence': CONF,
              'arms': arms, 'paired_transitions': paired, 'per_object': records,
              'training_executed': False, 'test_images_accessed': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, report)
    print('FLOW:', json.dumps(arms, indent=2), '\nPAIRED TRANSITIONS:', json.dumps(paired, indent=2))
    print('SUMMARY:', output, '| TRAINING: False | TEST A: False')
    return report


if __name__ == '__main__':
    require(all(k in globals() for k in ('ENV', 'DATA', 'WEIGHTS', 'INPUT', 'OUT')),
            'Jalankan dulu sel setup notebook Kaggle asli; jangan jalankan sel training.')
    source = Path(ENV['PYTHONPATH']).resolve()
    sys.path.insert(0, str(source))
    for name in ('AULIYA_KAGGLE_BUNDLE_SHA256', 'YOLO_CONFIG_DIR'):
        os.environ[name] = ENV[name]
    import coffee_detector
    require(Path(coffee_detector.__file__).resolve().is_relative_to(source), 'Restart kernel; package lama masih dimuat')
    selected = {arm: find_checkpoint(arm, INPUT, OUT, CHECKPOINT_OVERRIDE.get(arm)) for arm in CHECKPOINTS}
    FLOW_RESULT = run_prediction_flow(DATA, WEIGHTS, selected, OUT / 'shape_prediction_flow_audit.json')
