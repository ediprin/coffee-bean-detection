"""Split mask AP gains into TP and paired-rival/other FP score and count effects."""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics.utils.metrics import ap_per_class

from auliya_bc_black_pair_source_replay import CACHES, PAIR, PROTOCOL as SOURCE_PROTOCOL, raw_refs, wanted
from auliya_bc_hole_fp_audit import CONF_LEVELS, ap_stream, flatten, resample_scores
from auliya_bc_local_fusion_pretopk import C_HASH
from auliya_bc_paired_holes import _sha256, _write_json, require


PROTOCOL = 'auliya-bc-black-pair-attribution-v1'
GROUPS = ('tp', 'rival_fp', 'other_fp')
FACTORS = tuple(f'{g}_{k}' for g in GROUPS for k in ('count', 'scores'))


def shapley(grid, keys):
    n = len(keys)
    result = dict.fromkeys(keys, 0.)
    for bits, v in grid.items():
        k = sum(bits)
        for i, name in enumerate(keys):
            if not bits[i]:
                after = bits[:i] + (1,) + bits[i + 1:]
                weight = math.factorial(k) * math.factorial(n - 1 - k) / math.factorial(n)
                result[name] += 100. * weight * (grid[after] - v)
    return result


def attribute(base, alt, reference, observed, n_gt):
    values, empty, drift = {}, [], []
    for bits in product((0, 1), repeat=len(FACTORS)):
        aps = []
        for q, (b, a) in enumerate(zip(base, alt, strict=True)):
            donors = (b, a)
            streams = []
            for i, group in enumerate(GROUPS):
                count = len(donors[bits[2 * i]][i])
                scores = donors[bits[2 * i + 1]][i]
                if count and len(scores) == 0:
                    empty.append((bits, q, group))
                    scores = donors[bits[2 * i]][i]
                streams.append(resample_scores(scores, count))
            aps.append(ap_stream(streams[0], np.concatenate(streams[1:]), n_gt))
        if not any(bits) or all(bits):
            exact = np.asarray(observed if all(bits) else reference)
            drift.append(float(np.max(np.abs(exact - aps))))
            aps = exact
        values[bits] = float(np.mean(aps))
    change = 100. * (values[(1,) * len(FACTORS)] - values[(0,) * len(FACTORS)])
    factors = shapley(values, FACTORS)
    grouped = {bits: values[tuple(b for v in bits for b in (v, v))] for bits in product((0, 1), repeat=len(GROUPS))}
    sensitivity = shapley(grouped, GROUPS)
    require(max(drift) < .0005 and abs(sum(factors.values()) - change) < 1e-8 and
            abs(sum(sensitivity.values()) - change) < 1e-8, 'AP attribution failed endpoint check')
    return dict(ap_delta_pp=change, components_pp=factors, whole_stream_sensitivity_pp=sensitivity,
                max_endpoint_tie_drift_pp=100 * max(drift), empty_distribution_fallbacks=len(empty),
                fallback_stream_iou=sorted({(g, q) for _, q, g in empty}))


def arm_metrics(model, provenance):
    ref = model['records']
    require(set(provenance) == set(ref), 'FP source census mismatch')
    flat = flatten(ref)
    ap = ap_per_class(flat['tp_mask'], flat['conf'], flat['pred_cls'], flat['target_cls'])
    ids = list(ap[6])
    require(len(ids) == 21 and len(flat['target_cls']) == 1265, 'C class/target census mismatch')
    flags = []
    for name, row in ref.items():
        selected = provenance[name]
        require(len(set(selected)) == len(selected) and set(selected) <= set(wanted(row)),
                'Rival source is not a frozen target-class mask-50 FP')
        ink = np.zeros(len(row['conf']), dtype=bool)
        ink[selected] = True
        flags.append(ink)
    flags = np.concatenate(flags)
    stats, streams = {}, {}
    for c in PAIR:
        sel = flat['pred_cls'] == c
        t, s, r = flat['tp_mask'][sel], flat['conf'][sel], flags[sel]
        n = int((flat['target_cls'] == c).sum())
        require(n == 60 and not t[r].any(), 'Rival FP attribution or class support changed across IoUs')
        native = np.asarray(model['native_ap']['mask'][str(c)])
        require(np.allclose(native, ap[5][ids.index(c)], rtol=0, atol=1e-8), 'Native mask AP endpoint drift')
        s50, cuts = t[:, 0], {}
        for x in CONF_LEVELS:
            take = s > x if x == .001 else s >= x
            cuts[str(x)] = dict(tp=int((take & s50).sum()), fp=int((take & ~s50).sum()),
                                rival_fp=int((take & r).sum()), other_fp=int((take & ~s50 & ~r).sum()))
        stats[c] = dict(n_gt=n, ap50=float(native[0]), ap50_95=float(native.mean()), ap_curve=native.tolist(),
                        median_tp50_score=float(np.median(s[s50])) if s50.any() else None,
                        median_rival_fp50_score=float(np.median(s[r])) if r.any() else None, cuts=cuts)
        streams[c] = [(s[t[:, i]], s[r], s[~t[:, i] & ~r]) for i in range(10)]
    return stats, streams


def run(a):
    require(not a.output.exists() and ultralytics.__version__ == '8.4.96', 'Wrong runtime or existing output')
    source = json.loads(a.sources.read_text(encoding='utf-8'))
    require(source['protocol'] == SOURCE_PROTOCOL and source['scope'] == 'C only' and
            source['native_caches_sha256'] == CACHES and source['rgb_geometry_sha256'] == C_HASH and
            all(source[k] is False for k in ('training_executed', 'test_images_accessed', 'threshold_changed')),
            'Wrong replay source provenance')
    data = raw_refs(a)
    all_stats, all_streams = {}, {}
    for arm in data:
        all_stats[arm], all_streams[arm] = arm_metrics(data[arm], source['source_rows'][arm])
    classes = {}
    for c, label in ((5, 'Biji Hitam'), (6, 'Biji Hitam Pecah')):
        stats = {arm: values[c] for arm, values in all_stats.items()}
        effects = {arm: attribute(all_streams['RGB'][c], all_streams[arm][c], stats['RGB']['ap_curve'],
                                  stats[arm]['ap_curve'], stats[arm]['n_gt']) for arm in ('AF2', 'HAAR')}
        classes[label] = dict(arms=stats, vs_rgb=effects)
    report = dict(protocol=PROTOCOL, scope='C only', images=420, training_executed=False,
                  test_images_accessed=False, threshold_changed=False, native_mask_ap_exact=True,
                  cache_sha256=CACHES, source_report_sha256=_sha256(a.sources), classes=classes)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(a.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('cache-dir', 'sources', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    run(parser.parse_args())
