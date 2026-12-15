"""Attribute native TP credit for the 113 frozen Auliya C cases."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import ultralytics
from ultralytics.engine.validator import BaseValidator

from auliya_bc_local_fusion_pretopk import AUDIT, C_HASH, RESULT_HASH, cohort
from auliya_bc_paired_holes import _sha256, _write_json, require


PROTOCOL = 'auliya-bc-local-fusion-one-to-one-v1'
PRETOPK_HASH = '6a52cbac0897c2e29a55f531a141588e62636bfd49bd27727612fcc56d47fc89'
CONF = (.05, .25)
IOU_LEVELS = torch.linspace(.50, .95, 10)
KINDS = ('box', 'mask')


def assignment(iou, pred_cls, gt_cls, cutoff):
    """Expose GT identity while preserving the native IoU match ordering."""
    allowed = iou * (gt_cls[:, None] == pred_cls)
    matches = np.asarray(np.nonzero(allowed >= cutoff)).T
    if len(matches) > 1:
        matches = matches[allowed[matches[:, 0], matches[:, 1]].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
    first = {int(p): int(g) for g, p in matches}
    if len(matches) > 1:
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
    return {int(g): int(p) for g, p in matches}, first


def verified_matches(iou, pred_cls, gt_cls):
    computed = [assignment(iou, pred_cls, gt_cls, t) for t in IOU_LEVELS.tolist()]
    expected = BaseValidator.match_predictions(
        SimpleNamespace(iouv=IOU_LEVELS), torch.from_numpy(pred_cls), torch.from_numpy(gt_cls),
        torch.from_numpy(iou)).numpy()
    actual = np.zeros_like(expected)
    for i, (pairs, _) in enumerate(computed):
        actual[list(pairs.values()), i] = True
    require(np.array_equal(actual, expected), 'Per-prediction native TP credit differs')
    return computed


def mask_failure(eligible, credited, owners, target):
    if not eligible.any():
        return 'no_eligible_correct_class_mask'
    if credited is not None:
        return 'credited'
    require(all(j in owners and owners[j] != target for j in np.flatnonzero(eligible)),
            'Uncredited masks do not reproduce native prediction-uniqueness ownership')
    return 'candidate_prefers_other_same_class_gt'


def summarize(rows):
    out = dict(cases=len(rows), families=len({r['family'] for r in rows}),
               mask_disposition_50=Counter(r['mask_disposition_50'] for r in rows))
    for key in ('box50', 'box75', 'mask50', 'mask75'):
        s = [r['credit'][key]['score'] for r in rows if r['credit'][key] is not None]
        out[key] = dict(credited=len(s), median_score=float(np.median(s)) if s else None,
                        **{f'at_{t}': sum(x >= t for x in s) for t in CONF})
    out['eligible_both50'] = sum(r['eligible_both50'] for r in rows)
    out['eligible_both50_at_0.25'] = sum(r['best_both50_score'] >= .25 for r in rows)
    return out


def replay_scene(name, scene, refs, frozen):
    cls, y = np.asarray(scene['cls'], dtype=np.int64), np.asarray(scene['target'], dtype=np.int64)
    scores = np.asarray(scene['conf'])
    geo = {kind: np.asarray(scene[kind + '_iou'], dtype=np.float32).reshape(len(y), len(cls)) for kind in KINDS}
    maps = {k: verified_matches(v, cls, y) for k, v in geo.items()}
    seen = set()
    out = []
    for row in refs:
        j, true = row['native_row'], row['true_class']
        source = frozen[j]
        require(source['target'] == true and source['family'] == row['family'] and
                cls[j] == row['native_class'] and scores[j] == row['assigned_wrong_score'],
                f'Frozen row identity drift: {name}')
        hit = np.flatnonzero((y == true) & (geo['box'][:, j] == row['assigned_box_iou']))
        require(len(hit) == 1 and int(hit[0]) not in seen, f'Ambiguous frozen GT association: {name}')
        t = int(hit[0])
        seen.add(t)
        correct_boxes = (cls == true) & (geo['box'][t] >= .50)
        both = correct_boxes & (geo['mask'][t] >= .50)
        require(float(geo['mask'][t][correct_boxes].max(initial=0.)) == row['best_emitted_mask_iou'] and
                float(scores[correct_boxes].max(initial=0.)) == row['alternatives']['0.50']['max_emitted'],
                f'Frozen candidate availability drift: {name}')
        record = dict(image=name, target_index=t, native_row=j, true_class=true, family=row['family'],
                      native_wrong_class=int(cls[j]), eligible_both50=bool(both.any()),
                      best_both50_score=float(scores[both].max(initial=0.)), credit={})
        for kind in KINDS:
            for i, text in ((0, '50'), (5, '75')):
                q = maps[kind][i][0].get(t)
                record['credit'][kind + text] = (None if q is None else dict(
                    row=q, score=float(scores[q]), box_iou=float(geo['box'][t, q]),
                    mask_iou=float(geo['mask'][t, q])))
        mask50 = record['credit']['mask50']
        record['mask_disposition_50'] = mask_failure(
            (cls == true) & (geo['mask'][t] >= .50), mask50, maps['mask'][0][1], t)
        out.append(record)
    return out


def run(a):
    require(_sha256(a.cache) == C_HASH and _sha256(a.pretopk) == PRETOPK_HASH, 'Unpinned input')
    require(ultralytics.__version__ == '8.4.96' and not a.output.exists(), 'Wrong runtime or output exists')
    cached = json.loads(a.cache.read_text(encoding='utf-8'))
    prior = json.loads(a.pretopk.read_text(encoding='utf-8'))
    require(cached['role'] == 'C' and cached['full'] and prior['protocol'] == AUDIT and
            prior['cache_sha256'] == C_HASH and prior['screen_sha256'] == RESULT_HASH and
            cached['test_images_accessed'] is False and prior['test_images_accessed'] is False, 'Wrong C lineage')
    pool = cohort(cached['rows'])
    by_scene = defaultdict(list)
    for r in prior['rows']:
        by_scene[r['image']].append(r)
    require(set(by_scene) == set(pool) and all(
        {r['native_row'] for r in v} == set(pool[k]) and len(v) == len(pool[k])
        for k, v in by_scene.items()), 'Prior audit cohort differs')
    rows = [r for name, refs in sorted(by_scene.items()) for r in replay_scene(name, cached['rows'][name],
                                                                              refs, pool[name])]
    require(len(rows) == 113, 'Frozen case census drift')
    report = dict(protocol=PROTOCOL, scope='C only from B→C', training_executed=False,
                  detector_inference=False, test_images_accessed=False, policy_changed=False,
                  native_per_prediction_tp_exact=True, cache_sha256=C_HASH, pretopk_sha256=PRETOPK_HASH,
                  scenes=len(by_scene), pooled=summarize(rows),
                  per_class={str(c): summarize([r for r in rows if r['true_class'] == c])
                             for c in sorted({r['true_class'] for r in rows})}, rows=rows)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'pretopk', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())
