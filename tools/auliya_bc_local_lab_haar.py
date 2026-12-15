"""Capture frozen B/C candidates, then compare matched local residual readers."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import ap_per_class, box_iou, mask_iou

from auliya_bc_defect_visibility import EXPECTED_COUNTS, inventory
from auliya_bc_fracture_region_labels import bc
from auliya_bc_haar_hole_visual import original_box
from auliya_bc_hole_fp_audit import ARM_HASHES, HISTORICAL, METADATA_SHA256, PILOT_SHA256
from auliya_bc_paired_holes import _archive_paths, _sha256, _write_json, match, require
from coffee_detector.analysis.auliya_local_lab_haar import MAX_RESIDUAL, TARGET, fit_reader, local_features, relabel


PROTOCOL = 'auliya-bc-local-lab-haar-v1'
NATIVE_FLOOR = .001


def stage(a, root):
    role = a.role
    family = bc(a.families, 'auliya-bc-defect-visibility-v1')
    indexed = defaultdict(dict)
    for f, members in family['families'].items():
        for row in members:
            if row['group'] == role and row['cls'] in TARGET:
                require(row['polygon'] not in indexed[row['source']], 'Duplicate family annotation')
                indexed[row['source']][row['polygon']] = (row['cls'], f)
    with ZipFile(a.metadata) as meta, ZipFile(a.bundle) as bundle:
        names = json.loads(bundle.read('development/development_contract.json'))['names']
        require([names[i] for i in TARGET] == ['biji_hitam', 'biji_hitam_pecah', 'biji_pecah'], 'Wrong class order')
        sources = [p for p, g in inventory(meta) if g == role]
        require(len(sources) == EXPECTED_COUNTS[role] and set(indexed) <= set(sources), 'Wrong B/C inventory')
        if a.command == 'preflight':
            # Fixed B-only sample containing each route class, chosen before inference.
            selected = {p for c in TARGET for p in [q for q in sources if any(
                i == c for i, _ in indexed.get(q, {}).values())][:3]}
            require(len(selected) >= 3, 'Preflight lacks B route classes')
            sources = sorted(selected)
        pictures = {}
        for src in sources:
            for member in _archive_paths(src, role):
                dest = root / Path(member).parent.name / Path(member).name
                dest.parent.mkdir(exist_ok=True)
                with bundle.open(member) as f, dest.open('xb') as g:
                    shutil.copyfileobj(f, g)
                if dest.suffix == '.jpg':
                    pictures[dest.name] = indexed.get(src, {})
    yaml = root / 'data.yaml'
    yaml.write_text(f'path: {json.dumps(root.as_posix())}\ntrain: images\nval: images\nnames: {json.dumps(names)}\n',
                    encoding='utf-8')
    return yaml, pictures


def crop_from_prediction(frame, box, mask, gt):
    h, w = frame.shape[:2]
    l, t, r, b = original_box(box, gt['ratio_pad'])
    x0, y0, x1, y1 = np.clip(np.r_[np.floor([l, t]), np.ceil([r, b])].astype(int), 0, [w, h, w, h])
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    (ry, rx), (px, py) = gt['ratio_pad']
    mh, mw = mask.shape
    ih, iw = gt['imgsz']
    yy = np.clip((((np.arange(y0, y1) + .5) * ry + py) * mh / ih).astype(int), 0, mh - 1)
    xx = np.clip((((np.arange(x0, x1) + .5) * rx + px) * mw / iw).astype(int), 0, mw - 1)
    support = mask[np.ix_(yy, xx)] > 0
    return local_features(frame[y0:y1, x0:x1], support)


def family_labels(gt, raw, map_by_poly):
    box = original_box(gt['bboxes'].cpu().numpy(), gt['ratio_pad'])
    classes = gt['cls'].cpu().numpy().astype(int)
    h, w = gt['ori_shape']
    found = [None] * len(classes)
    require(sum(i in TARGET for i in classes) == len(map_by_poly), 'Missing target family annotations')
    for j, (cls, family) in map_by_poly.items():
        p = raw[j].split()
        require(int(p[0]) == cls, 'Family and raw class disagree')
        xy = np.asarray(p[1:], float).reshape(-1, 2) * [w, h]
        ref = torch.tensor(np.r_[xy.min(0), xy.max(0)][None], dtype=torch.float32)
        iou = box_iou(ref, torch.tensor(box, dtype=torch.float32))[0].numpy()
        hits = np.flatnonzero((classes == cls) & (iou >= .97))
        require(len(hits) == 1 and found[hits[0]] is None, 'Ambiguous family-to-validator geometry')
        found[hits[0]] = family
    return found


def capture_validator(pictures, head, output):
    class Capture(SegmentationValidator):
        def postprocess(self, preds):
            native, _ = preds[0]
            branch = preds[1]['one2one']
            dense = head._inference(branch).transpose(1, 2).float()
            require(torch.equal(head.postprocess(dense), native), 'Raw replay differs from native model')
            _, _, ids = head.get_topk_index(dense[:, :, 4:4 + head.nc], head.max_det)
            ids = ids.squeeze(-1)
            raw = branch['scores'].transpose(1, 2)
            self.route_offsets = raw.gather(1, ids[..., None].expand(-1, -1, head.nc))[:, :, list(TARGET)].cpu()
            self.expected_native = native.cpu()
            return super().postprocess(preds)

        def update_metrics(self, preds, batch):
            for i, pred in enumerate(preds):
                name = Path(batch['im_file'][i]).name
                require(name in pictures and name not in output, 'Unexpected or repeated validation scene')
                gt = self._prepare_batch(i, batch)
                c = pred['cls'].cpu().numpy().astype(int)
                s = pred['conf'].cpu().numpy()
                b = pred['bboxes'].cpu().numpy()
                masks = pred['masks'].cpu().numpy()
                y = gt['cls'].cpu().numpy().astype(int)
                keep = (self.expected_native[i, :, 4] > self.args.conf).nonzero().flatten()[:self.args.max_det]
                expected = self.expected_native[i, keep]
                require(np.array_equal(c, expected[:, 5].numpy()) and np.array_equal(s, expected[:, 4].numpy()) and
                        np.array_equal(b, expected[:, :4].numpy()), 'Native candidate ordering changed')
                offset = self.route_offsets[i, keep].numpy()
                ib = box_iou(gt['bboxes'], pred['bboxes']).cpu().numpy()
                im = (mask_iou(gt['masks'].flatten(1), pred['masks'].flatten(1).float()).cpu().numpy()
                      if len(y) and len(c) else np.zeros((len(y), len(c))))
                grouped = defaultdict(list)
                for j, box in enumerate(b):
                    grouped[tuple(box)].append(j)
                primaries = [v[0] for v in grouped.values()]
                assigned = {primaries[p]: t for t, p in match(ib[:, primaries]).items()}
                path = Path(batch['im_file'][i])
                raw = (path.parent.parent / 'labels' / path.with_suffix('.txt').name).read_text().splitlines()
                families = family_labels(gt, raw, pictures[name])
                groups = []
                frame = None
                for ids in grouped.values():
                    j = ids[0]
                    if c[j] not in TARGET:
                        continue
                    require(offset[j, TARGET.index(c[j])] >= offset[j].max() - 1e-7, 'Native class/offset incoherence')
                    if frame is None:
                        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
                        require(frame is not None and frame.shape[:2] == tuple(gt['ori_shape']), 'Bad native frame')
                    k = assigned.get(j)
                    features = crop_from_prediction(frame, b[j], masks[j], gt)
                    record = dict(rows=ids, usable=features is not None, offset=offset[j].tolist(),
                                  target=int(y[k]) if k is not None else None,
                                  family=families[k] if k is not None else None)
                    if features is not None:
                        record.update(rgb=features[0].tolist(), fusion=features[1].tolist())
                    groups.append(record)
                matched = [dict(row=j, target=int(y[k]), family=families[k]) for j, k in assigned.items()
                           if y[k] in TARGET]
                output[name] = dict(cls=c.tolist(), conf=s.tolist(), target=y.tolist(), box_iou=ib.tolist(),
                                    mask_iou=im.tolist(), groups=groups, matched_targets=matched)
            if len(output) % 80 < len(preds):
                print(f'CAPTURE: {len(output)}/{len(pictures)}', flush=True)
            super().update_metrics(preds, batch)
    return Capture


def capture(a):
    for path, expected in ((a.metadata, METADATA_SHA256), (a.bundle, PILOT_SHA256), (a.checkpoint, ARM_HASHES['RGB'])):
        require(_sha256(path) == expected, f'Unpinned input: {path.name}')
    require(ultralytics.__version__ == '8.4.96', 'Ultralytics 8.4.96 required')
    require(not a.output.exists(), 'Refusing to overwrite an experiment artifact')
    cv2.setNumThreads(1)
    if a.device == 'cpu':
        torch.set_num_threads(4)
    with TemporaryDirectory(prefix='auliya-one-group-') as tmp:
        root = Path(tmp)
        yaml, pictures = stage(a, root)
        model = YOLO(str(a.checkpoint), task='segment')
        require(model.model.frequency_arm == 'RGB', 'Not the pinned RGB runtime')
        output = {}
        result = model.val(data=str(yaml), validator=capture_validator(pictures, model.model.model[-1], output),
                           split='val', imgsz=640, batch=8, conf=NATIVE_FLOOR, device=a.device, workers=0,
                           plots=False, save_json=False, save_txt=False, project=str(root), name='frozen-val', verbose=False)
        require(set(output) == set(pictures), 'Capture census mismatch')
        native = {kind: {str(i): float(ap.mean()) for i, ap in zip(m.ap_class_index, m.all_ap, strict=True)}
                  for kind, m in (('box', result.box), ('mask', result.seg))}
    report = dict(protocol=PROTOCOL, role=a.role, full=a.command == 'capture', scope='B/C only',
                  test_images_accessed=False, training_executed=False, checkpoint=ARM_HASHES['RGB'],
                  metadata=METADATA_SHA256, bundle=PILOT_SHA256, family_key_sha256=_sha256(a.families),
                  runtime=a.device, native=native, rows=output)
    # Recompute native AP from cached IoUs before using them for a treatment.
    cal = evaluate(output)
    errors = [abs(v - cal[k]['class_ap'][i]) for k, vals in native.items() for i, v in vals.items()]
    require(errors and max(errors) < 1e-8, 'Offline native AP does not reproduce validator')
    report['offline_native_ap_max_error'] = max(errors)
    if a.command == 'preflight':
        require(any(g['usable'] for row in output.values() for g in row['groups']), 'Smoke sample has no routed feature')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(f'{a.role}: {len(output)} scenes, AP replay max diff={max(errors):.3g}; {a.output}')


def evaluate(rows, reader=None, mode='rgb'):
    scorer = SimpleNamespace(iouv=torch.linspace(.5, .95, 10))
    stats = defaultdict(list)
    families = defaultdict(list)
    for r in rows.values():
        labels = relabel(r['cls'], r['groups'], reader, mode)
        gt, s = np.asarray(r['target'], int), np.asarray(r['conf'], float)
        for name in ('box', 'mask'):
            iou = np.asarray(r[name + '_iou'], dtype=np.float32).reshape(len(gt), len(s))
            valid = BaseValidator.match_predictions(scorer, torch.from_numpy(labels), torch.from_numpy(gt),
                                                     torch.from_numpy(iou)).numpy()
            stats[name].append(valid)
        stats['cls'].append(labels)
        stats['conf'].append(s)
        stats['gt'].append(gt)
        for match_ in r['matched_targets']:
            families[match_['family']].append(int(labels[match_['row']] == match_['target']))
    out = dict(family_accuracy=float(np.mean([np.mean(v) for v in families.values()])) if families else None,
               matched_families=len(families), family_correct=families)
    cls, conf, gt = [np.concatenate(stats[k]) for k in ('cls', 'conf', 'gt')]
    for name in ('box', 'mask'):
        ok = np.concatenate(stats[name])
        _, _, _, _, _, ap, ids, *_ = ap_per_class(ok, conf, cls, gt)
        classes = {str(i): float(v.mean()) for i, v in zip(ids, ap, strict=True)}
        diagnostic = {}
        for i in TARGET:
            keep = (cls == i) & (conf >= .25)
            diagnostic[str(i)] = dict(tp50=int((keep & ok[:, 0]).sum()), fp50=int((keep & ~ok[:, 0]).sum()))
        primary = [v for i, v in classes.items() if int(i) < 18]
        target = [classes[str(i)] for i in TARGET if str(i) in classes]
        out[name] = dict(class_ap=classes, diagnostic=diagnostic,
                         map18=float(np.mean(primary)) if primary else None,
                         target_mean=float(np.mean(target)) if target else None,
                         target_fp50=sum(v['fp50'] for v in diagnostic.values()))
    return out


def opportunity(rows):
    counts = Counter()
    for r in rows.values():
        counts['target_ground_truth'] += sum(c in TARGET for c in r['target'])
        routed = {g['rows'][0]: g for g in r['groups'] if g['usable']}
        for m in r['matched_targets']:
            j, y = m['row'], m['target']
            counts['matched'] += 1
            if r['cls'][j] == y:
                counts['native_correct_matched'] += 1
                continue
            counts['native_wrong_matched'] += 1
            g = routed.get(j)
            if g is None:
                counts['wrong_outside_usable_route'] += 1
                continue
            scores = np.asarray(g['offset'])
            name = 'wrong_flippable_by_bound' if scores.max() - scores[TARGET.index(y)] < 2 * MAX_RESIDUAL else 'wrong_blocked_by_bound'
            counts[name] += 1
    return dict(counts)


def screen(a):
    b, c = [bc(p, PROTOCOL) for p in (a.B, a.C)]
    for role, cache in [('B', b), ('C', c)]:
        require(cache['role'] == role and cache['full'] and len(cache['rows']) == EXPECTED_COUNTS[role] and
                cache['checkpoint'] == ARM_HASHES['RGB'] and cache['metadata'] == METADATA_SHA256 and
                cache['bundle'] == PILOT_SHA256 and cache['offline_native_ap_max_error'] < 1e-8,
                f'Incomplete or mismatched {role} cache')
    require(b['family_key_sha256'] == c['family_key_sha256'] and b['runtime'] == c['runtime'],
            'Capture environment mismatch')
    families = [{m['family'] for row in cache['rows'].values() for m in row['matched_targets']}
                for cache in (b, c)]
    require(all(None not in f for f in families) and not families[0] & families[1],
            'Matched target family crosses B/C or has no provenance')
    require(not a.output.exists(), 'Refusing to overwrite result')
    train = [v for row in b['rows'].values() for v in row['groups'] if v['usable'] and v['target'] in TARGET]
    counts = Counter(v['family'] for v in train)
    require(counts and None not in counts, 'Family-balanced B fit requires a family for each row')
    native = evaluate(c['rows'])
    # Calibrate historical endpoints for the pinned original run, distinct from offline exact replay.
    mask = native['mask']['class_ap']
    require(all(abs(mask[str(i)] - old) <= 5e-5 for i, old in enumerate(HISTORICAL['RGB'])),
            'C native AP drift versus frozen historical endpoint')
    models = {mode: fit_reader([v[mode] for v in train], [v['offset'] for v in train],
                               [v['target'] for v in train], [1 / counts[v['family']] for v in train])
              for mode in ('rgb', 'fusion')}
    require(models['rgb']['parameters'] == models['fusion']['parameters'], 'Capacity mismatch')
    rgb, fusion = [evaluate(c['rows'], models[m], m) for m in ('rgb', 'fusion')]
    gates = dict(target_ap_improves_over_both=fusion['mask']['target_mean'] > max(
                     rgb['mask']['target_mean'], native['mask']['target_mean']),
                 family_accuracy_improves=fusion['family_accuracy'] > rgb['family_accuracy'],
                 macro_not_lower=fusion['mask']['map18'] >= max(rgb['mask']['map18'], native['mask']['map18']),
                 target_fp_not_higher=fusion['mask']['target_fp50'] <= rgb['mask']['target_fp50'])
    labels = rgb['family_correct']
    alt = fusion['family_correct']
    require(labels.keys() == alt.keys() and all(len(labels[f]) == len(alt[f]) for f in labels),
            'Paired matched-instance geometry drift')
    transitions = Counter('rescue' if z and not y else 'regression' if y and not z else 'unchanged'
                          for f in labels for y, z in zip(labels[f], alt[f], strict=True))
    family_transitions = Counter('improved' if np.mean(alt[f]) > np.mean(labels[f])
                                 else 'regressed' if np.mean(alt[f]) < np.mean(labels[f]) else 'unchanged'
                                 for f in labels)
    report = dict(protocol=PROTOCOL, test_images_accessed=False, detector_training=False, reader_training=True,
                  B_sha256=_sha256(a.B), C_sha256=_sha256(a.C), B_rows=len(train), B_families=len(counts),
                  B_class_counts=Counter(v['target'] for v in train), models=models, native=native, rgb=rgb,
                  fusion=fusion, gates=gates, transitions=transitions, family_transitions=family_transitions,
                  C_opportunity=opportunity(c['rows']),
                  decision='PROMISING_DEVELOPMENT_SCREEN' if all(gates.values()) else 'STOP_LOCAL_FUSION')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(json.dumps(dict(gates=gates, transitions=transitions, decision=report['decision']), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'capture'):
        p = sub.add_parser(name)
        for flag in ('metadata', 'bundle', 'checkpoint', 'families', 'output'):
            p.add_argument('--' + flag, type=Path, required=True)
        p.add_argument('--device', default='cpu')
        p.add_argument('--role', choices=('B',) if name == 'preflight' else ('B', 'C'), default='B')
    p = sub.add_parser('screen')
    for flag in ('B', 'C', 'output'):
        p.add_argument('--' + flag, type=Path, required=True)
    p.add_argument('--authorize-head-fit', action='store_true')
    args = parser.parse_args()
    if args.command == 'screen':
        require(args.authorize_head_fit, 'Fit the two small B-only readers only when explicitly authorized')
        screen(args)
    else:
        capture(args)


if __name__ == '__main__':
    main()
