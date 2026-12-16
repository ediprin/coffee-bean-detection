"""Recover direct Hitam/Hitam Pecah FP source overlap from frozen C outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import box_iou, mask_iou

from auliya_bc_hole_fp_audit import stage_c
from auliya_bc_hole_fp_sources import SparseLoader
from auliya_bc_local_fusion_pretopk import C_HASH, NATIVE_FLOOR
from auliya_bc_local_fusion_score_overlap import fp_type
from auliya_bc_paired_holes import ARM_HASHES, METADATA_SHA256, PILOT_SHA256, _sha256, _write_json, require


PROTOCOL = 'auliya-bc-black-pair-source-replay-v1'
PAIR = (5, 6)
CACHES = {
    'RGB': 'a0b8622f70f3b06aceb86630e22061922c455a29df119af8016fbc86560c62f8',
    'AF2': 'eacc5b1e9ce1ba6b36ef799c79d4b5c9bf6bd12c991aa5f924f40ebbb3891eaa',
    'HAAR': '655a1c87d3a587b7922057d380c941c8a15b31ece64f1a5663d28ee3aae1c8c4',
}


def raw_refs(a):
    result = {}
    for arm, digest in CACHES.items():
        f = a.cache_dir / f'c_predictions_{arm}.json'
        require(_sha256(f) == digest, f'Unpinned native {arm} cache')
        obj = json.loads(f.read_text(encoding='utf-8'))
        require(obj['arm'] == arm and obj['checkpoint_sha256'] == ARM_HASHES[arm] and len(obj['records']) == 420,
                'Wrong native C cache')
        result[arm] = obj
    return result


def wanted(s):
    cls = np.asarray(s['pred_cls'], dtype=int)
    mask = np.asarray(s['tp_mask'], dtype=bool).reshape(-1, 10)
    return np.flatnonzero(np.isin(cls, PAIR) & ~mask[:, 0])


def source_rows(scene, box, mask):
    y = np.asarray(scene['target_cls'], dtype=int)
    hits = []
    for j in wanted(scene):
        c = scene['pred_cls'][j]
        kind, source = fp_type(c, y, box[:, j], mask[:, j])
        if kind == 'other_class_box_overlap' and source == str(PAIR[0] if c == PAIR[1] else PAIR[1]):
            hits.append(int(j))
    return hits


def rgb_sources(ref, geometry_path):
    require(_sha256(geometry_path) == C_HASH, 'Unpinned RGB geometry cache')
    g = json.loads(geometry_path.read_text(encoding='utf-8'))
    require(g['role'] == 'C' and g['test_images_accessed'] is False and set(g['rows']) == set(ref),
            'Wrong C geometry source')
    results = {}
    for name, s in ref.items():
        r = g['rows'][name]
        require(s['pred_cls'] == r['cls'] and s['target_cls'] == r['target'] and
                np.allclose(s['conf'], r['conf'], atol=1e-6, rtol=0), 'RGB cache alignment drift')
        shape = (len(r['target']), len(r['cls']))
        results[name] = source_rows(s, np.asarray(r['box_iou']).reshape(shape), np.asarray(r['mask_iou']).reshape(shape))
    return results


def validator_for(ref, selected, results):
    class Capture(SegmentationValidator):
        def get_dataloader(self, path, batch_size):
            return SparseLoader(super().get_dataloader(path, batch_size), selected, full_batches=True)

        def update_metrics(self, preds, batch):
            for i, pred in enumerate(preds):
                name = Path(batch['im_file'][i]).name
                if name not in selected:
                    continue
                require(name not in results, f'Duplicate replay: {name}')
                s = ref[name]
                gt = self._prepare_batch(i, batch)
                conf = pred['conf'].cpu().numpy()
                old = np.asarray(s['conf'])
                require(np.array_equal(pred['cls'].cpu().numpy(), s['pred_cls']) and
                        np.array_equal(gt['cls'].cpu().numpy(), s['target_cls']) and
                        np.allclose(conf, old, atol=1e-6, rtol=0) and
                        all(np.array_equal(conf >= t, old >= t) for t in (.05, .25)),
                        f'Native prediction drift: {name}')
                box = box_iou(gt['bboxes'], pred['bboxes'])
                mask = (mask_iou(gt['masks'].flatten(1), pred['masks'].flatten(1).float()) if
                        len(gt['cls']) and len(pred['cls']) else box.new_zeros(box.shape))
                tp = self.match_predictions(pred['cls'], gt['cls'], mask).cpu().numpy()
                require(np.array_equal(tp, np.asarray(s['tp_mask'], dtype=bool).reshape(-1, 10)),
                        f'Native mask TP drift: {name}')
                results[name] = source_rows(s, box.cpu().numpy(), mask.cpu().numpy())
            if len(results) % 80 < len(preds):
                print(f'RIVAL SOURCE REPLAY: {len(results)}/{len(selected)}', flush=True)

        def get_stats(self):
            return {}

        def print_results(self):
            pass

    return Capture


def run(a):
    require(not a.output.exists() and ultralytics.__version__ == '8.4.96', 'Wrong runtime or existing result')
    for p, digest in ((a.metadata, METADATA_SHA256), (a.bundle, PILOT_SHA256)):
        require(_sha256(p) == digest, f'Wrong archive: {p.name}')
    native = raw_refs(a)
    data = {'RGB': rgb_sources(native['RGB']['records'], a.geometry)}
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    with TemporaryDirectory(prefix='auliya-black-pair-c-') as t:
        root = Path(t)
        yaml, _, inventory = stage_c(a.metadata, a.bundle, root)
        for arm in ('AF2', 'HAAR'):
            cache = native[arm]['records']
            require(set(cache) == inventory, 'Wrong replay inventory')
            checkpoint = getattr(a, arm.lower())
            require(_sha256(checkpoint) == ARM_HASHES[arm], f'Wrong {arm} checkpoint')
            model = YOLO(str(checkpoint), task='segment')
            require(model.model.frequency_arm == arm, f'Wrong {arm} runtime')
            selected = {name for name, s in cache.items() if len(wanted(s))}
            result = {}
            print(f'{arm}: replay {len(selected)} C images with target FP', flush=True)
            model.val(data=str(yaml), validator=validator_for(cache, selected, result), split='val',
                      imgsz=640, batch=8, conf=NATIVE_FLOOR, device='cpu', workers=0, plots=False,
                      save_json=False, save_txt=False, project=str(root), name=arm, verbose=False)
            require(set(result) == selected, 'Source replay has missing images')
            data[arm] = {name: result.get(name, []) for name in cache}
    require(all(set(v) == inventory for v in data.values()), 'Wrong merged C census')
    report = dict(protocol=PROTOCOL, scope='C only', native_caches_sha256=CACHES, rgb_geometry_sha256=C_HASH,
                  training_executed=False, test_images_accessed=False, threshold_changed=False, source_rows=data)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print({arm: sum(map(len, v.values())) for arm, v in data.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('metadata', 'bundle', 'cache-dir', 'geometry', 'af2', 'haar', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    run(parser.parse_args())
