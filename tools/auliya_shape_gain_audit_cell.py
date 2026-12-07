"""Paste this entire file into a Kaggle code cell after the original setup cell.

Uses the saved SHAPECOEF1 run. Does not call training or open group A.
"""

import hashlib
import json
from pathlib import Path
import sys
from collections import Counter
from tempfile import TemporaryDirectory


CHECKPOINT_OVERRIDE = None  # optional exact path to the saved SHAPECOEF1 last.pt
CHECKPOINT_SHA = '303c7bf4feac8a521b8b99972ad543238a3850be84d9ae4513b7829cc7c4cf30'
RUN_DIR = 'auliya-bc-shape-coeff-v1'
TARGET = 'biji_hitam_sebagian'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def find_checkpoint(input_root, output_root, override=None):
    local = output_root / 'SHAPECOEF1/weights/last.pt'
    mounted = sorted(p for p in input_root.rglob('last.pt')
                     if p.parent.name == 'weights' and p.parent.parent.name == 'SHAPECOEF1')
    candidates = [Path(override)] if override else [local, *mounted]
    for p in dict.fromkeys(candidates):
        if p.is_file() and sha(p) == CHECKPOINT_SHA:
            return p
    raise FileNotFoundError('Tidak ada last.pt SHAPECOEF1 epoch 50 dengan SHA yang cocok. '
                            'Di Kaggle, Add Input → Notebook Output versi training (bukan reports.zip). '
                            f'Path yang diperiksa: {candidates}')


def transitions(active, zero):
    require(active.keys() == zero.keys(), 'Objek ground truth berbeda antar-evaluasi')
    return dict(Counter(f'{active[k]}_to_{zero[k]}' for k in active))


def zero_gains(model):
    import torch
    from coffee_detector.auliya_shape_coeff import ShapeSegmentHead

    head = model.model[-1]
    require(isinstance(head, ShapeSegmentHead), 'Checkpoint bukan ShapeSegmentHead')
    with torch.no_grad():
        for name in ('shape_one2one', 'shape_one2many'):
            getattr(head, name).gain.zero_()


def run_gain_audit(data_root, weights, checkpoint, output):
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.models.yolo.segment import SegmentationValidator
    from ultralytics.utils.metrics import box_iou
    from coffee_detector.analysis.auliya_box_consensus import matched_indices
    from coffee_detector.auliya_shape_coeff import ARM, FOCUS, MAX_RESIDUAL
    from coffee_detector.experiments.run_auliya_shape_coeff import (
        BATCH, EPOCHS, IMAGE_SIZE, _load_stage, _summarize_masks, _write_json, run_contract, verify,
    )

    require(sha(checkpoint) == CHECKPOINT_SHA, 'Checkpoint berbeda dari hasil Kaggle')
    report = checkpoint.parents[1] / 'validation_result.json'
    require(report.is_file(), f'Laporan ACTIVE dari output Kaggle tidak ditemukan: {report}')
    historical = json.loads(report.read_text(encoding='utf-8'))
    require(historical.get('checkpoint_sha256') == CHECKPOINT_SHA and historical.get('evaluation_split') == 'val'
            and historical.get('test_images_accessed') is False, 'Laporan ACTIVE bukan endpoint yang dipin')
    require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == 'Tesla T4', 'Gunakan GPU Tesla T4')
    require(historical['run_contract'] == run_contract(ARM, '0'), 'Runtime atau bundle berbeda dari run training')
    data = verify(data_root, weights)
    require(_load_stage(checkpoint, ARM)[0] == EPOCHS, 'Checkpoint bukan epoch terakhir yang dibekukan')
    expected = {p.resolve() for p in (data.parent / 'val/images').glob('*.jpg')}
    require(len(expected) == 420, 'Inventaris validasi C berbeda')

    # Compare raw one-to-one tensors before top-k. Final boxes may change membership via scores.
    probe = YOLO(str(checkpoint), task='segment').model.cuda().eval()
    x = torch.rand((1, 3, 96, 128), generator=torch.Generator().manual_seed(19)).cuda()
    gains = {name: float(getattr(probe.model[-1], name).gain.detach().float().tanh() * MAX_RESIDUAL)
             for name in ('shape_one2one', 'shape_one2many')}
    with torch.inference_mode():
        active_raw = probe(x)[1]['one2one']
        zero_gains(probe)
        zero_raw = probe(x)[1]['one2one']
        same = {k: torch.equal(active_raw[k], zero_raw[k]) for k in ('boxes', 'mask_coefficient', 'proto')}
        other = [i for i in range(21) if i != FOCUS]
        same['non_target_logits'] = torch.equal(active_raw['scores'][:, other], zero_raw['scores'][:, other])
        require(all(same.values()), f'Gain nol mengubah tensor native: {same}')
        focus_delta = float((active_raw['scores'][:, FOCUS] - zero_raw['scores'][:, FOCUS]).abs().max())
    del probe, x, active_raw, zero_raw

    def evaluate(zero, work):
        y = YOLO(str(checkpoint), task='segment')
        if zero:
            zero_gains(y.model)
        diag, wrong, states, seen = Counter(), Counter(), {}, set()

        class Capture(SegmentationValidator):
            def update_metrics(self, preds, batch):
                for i, p in enumerate(preds):
                    truth = DetectionValidator._prepare_batch(self, i, batch)
                    path = Path(truth['im_file']).resolve()
                    require(path in expected and path not in seen, f'Unexpected validation image: {path}')
                    seen.add(path)
                    gt, labels, conf = truth['cls'], p['cls'], p['conf']
                    ious = box_iou(truth['bboxes'], p['bboxes'])
                    pairs = matched_indices(ious.cpu().numpy(), conf.cpu().numpy())
                    focus = np.flatnonzero(gt.cpu().numpy() == FOCUS).tolist()
                    eligible = conf >= .25
                    tp = self.match_predictions(labels[eligible], gt, ious[:, eligible])[:, 0]
                    diag['targets'] += len(focus)
                    diag['target_matched'] += sum(k in pairs for k in focus)
                    diag['target_correct'] += sum(k in pairs and int(labels[pairs[k]]) == FOCUS for k in focus)
                    diag['target_fp'] += int(((labels[eligible] == FOCUS) & ~tp).sum())
                    diag['all_fp'] += int((~tp).sum())
                    for k in focus:
                        label = int(labels[pairs[k]]) if k in pairs else None
                        states[(path.name, k)] = 'miss' if label is None else ('correct' if label == FOCUS else 'wrong')
                        if label is not None and label != FOCUS:
                            wrong[self.names[label]] += 1
                return super().update_metrics(preds, batch)

        print('VALIDASI C:', 'ZERO_GAIN' if zero else 'ACTIVE', flush=True)
        v = y.val(validator=Capture, data=str(data), split='val', imgsz=IMAGE_SIZE, batch=BATCH,
                  device='0', project=str(work), conf=.001, plots=False, verbose=False)
        require(seen == expected and diag['targets'] == 60 and len(states) == 60, 'Inventaris hasil validasi berubah')
        return {'box': {k.replace('mask', 'box'): w for k, w in _summarize_masks(v.box, v.names).items()},
                'mask': _summarize_masks(v.seg, v.names), 'focus_at_conf025_iou050': dict(diag),
                'wrong_destinations': dict(wrong)}, states

    # Stop before the intervention if the same runtime cannot reproduce the historical endpoint.
    with TemporaryDirectory(prefix='auliya-shape-gain-audit-') as temp:
        active, state_active = evaluate(False, Path(temp) / 'active')
        errors = {}
        for section in ('box', 'mask'):
            ap = f'{section}_ap_per_class'
            now, ref = active[section][ap], historical[section][ap]
            require(now.keys() == ref.keys(), 'Kelas pada laporan ACTIVE berubah')
            errors[section] = max(abs(now[k] - ref[k]) for k in now)
        require(max(errors.values()) <= 1e-6 and active['focus_at_conf025_iou050'] == historical['focus_at_conf025_iou050'],
                f'ACTIVE tidak mereproduksi endpoint asli: AP error={errors}, counts={active["focus_at_conf025_iou050"]}')
        zero, state_zero = evaluate(True, Path(temp) / 'zero')

    keys = ('target_matched', 'target_correct', 'target_fp', 'all_fp')
    changes = {k: zero['focus_at_conf025_iou050'][k] - active['focus_at_conf025_iou050'][k] for k in keys}
    for m in ('box', 'mask'):
        changes[f'{m}_ap50_95_target'] = zero[m][f'{m}_ap_per_class'][TARGET] - active[m][f'{m}_ap_per_class'][TARGET]
        changes[f'{m}_map50_95_18'] = zero[m][f'{m}_map50_95_18'] - active[m][f'{m}_map50_95_18']
    require(sha(checkpoint) == CHECKPOINT_SHA, 'Checkpoint sumber berubah')
    result = {'checkpoint_sha256': CHECKPOINT_SHA, 'run_contract': historical['run_contract'],
              'validation_images': len(expected), 'split': 'val', 'training_executed': False, 'test_images_accessed': False,
              'active_endpoint_max_ap_error': errors, 'native_raw_tensors_exact': same, 'active_effective_gains': gains,
              'max_absolute_target_logit_delta_on_probe': focus_delta,
              'active': active, 'zero_gain': zero, 'zero_minus_active': changes,
              'active_to_zero_transitions': transitions(state_active, state_zero)}
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, result)
    for name, row in (('ACTIVE', active), ('ZERO_GAIN', zero)):
        print(name, 'target AP:', row['box']['box_ap_per_class'][TARGET],
              'counts:', row['focus_at_conf025_iou050'], 'salah ke kelas:', row['wrong_destinations'])
    print('ZERO_MINUS_ACTIVE:', changes, '| TRANSITIONS:', result['active_to_zero_transitions'])
    print('SUMMARY:', output, '| TRAINING: False | TEST A: False')
    return result


if __name__ == '__main__':
    require(all(k in globals() for k in ('ENV', 'DATA', 'WEIGHTS', 'INPUT', 'OUT')),
            'Jalankan hanya sel setup notebook Kaggle asli sebelum sel audit ini.')
    import os
    source = Path(ENV['PYTHONPATH']).resolve()
    sys.path.insert(0, str(source))
    os.environ['AULIYA_KAGGLE_BUNDLE_SHA256'] = ENV['AULIYA_KAGGLE_BUNDLE_SHA256']
    os.environ['YOLO_CONFIG_DIR'] = ENV['YOLO_CONFIG_DIR']
    import coffee_detector
    require(Path(coffee_detector.__file__).resolve().is_relative_to(source), 'Restart kernel; package lama masih dimuat')
    checkpoint = find_checkpoint(INPUT, OUT, CHECKPOINT_OVERRIDE)
    AUDIT_RESULT = run_gain_audit(DATA, WEIGHTS, checkpoint, OUT / 'shape_gain_audit.json')
