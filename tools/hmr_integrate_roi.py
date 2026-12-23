"""Post hoc benchmark. Evaluate trained ROI v2 on the same HAAR_MASK2 proposals."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_convnext_eval import replace_labels
from hmr_integrate_contrasts import reweight, tag
from hmr_integrate_eval import get_rows, outcomes
from hmr_integrate_fit import members
from hmr_replay import OLD, _sha256, v2
from hmr_score import cached, fuse, infer, scores

from coffee_detector.auliya_roi_classifier import ROIFineGrainedClassifier


def model_hash(seed):
    return json.loads(
        (
            OLD / f"seed_{seed}" / v2.ROI_V2_ARM / "evaluation_grid2/summary.json"
        ).read_text()
    )["roi_v2_ckpt_sha256"]


def extract(base, targets):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    _, paths, rows = cached(base / "cache/haar_mask2")
    _, reference = get_rows(base / "inputs", "haar_mask2")
    for r, a in zip(rows, reference, strict=True):
        for key in a:
            np.testing.assert_array_equal(a[key], r[key])
    for view in ["orig", "raw"]:
        for seed in targets:
            ck = base / f"roi{seed}.pt"
            assert _sha256(ck) == model_hash(seed)
            model = ROIFineGrainedClassifier(pretrained=False).eval()
            state = torch.load(ck, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
            probs, ms = infer(paths, model, view, "relative", "cpu")
            result = np.concatenate(probs)
            np.savez_compressed(
                base / "inputs" / f"roi_{view}_s{seed}.npz",
                probs=result,
                checkpoint=model_hash(seed),
                keys=np.array([str(r["key"]) for r in rows]),
                lengths=np.array([len(r["s1"]) for r in rows]),
            )
            print(view, seed, result.shape, round(ms, 2), flush=True)


def replay(d, out):
    k = "haar_mask2"
    _, rows = get_rows(d, k)
    _, val = members(d)
    order = [str(r["key"]) for r in rows]
    positions = val.groupby("image").indices
    y = val.class_id.to_numpy()
    inds = [r["conf"] >= 0.05 for r in rows]
    lengths = np.array([v.sum() for v in inds])
    assert lengths.sum() == 382
    candidates = {}
    ph = pd.read_csv(out / "photos.csv")
    assert sorted(order) == ph.image.to_list()
    blk, units = pd.factorize(ph.block, sort=True)
    w = np.random.default_rng(261223).exponential(size=(5000, len(units)))[:, blk]
    lab = pd.read_csv(out / "objects.csv.gz")
    np.testing.assert_array_equal(lab.image, val.image)
    np.testing.assert_array_equal(lab["order"], val.order)
    df = []
    refs = []
    arrays = {}
    headline = pd.read_csv(out / "metrics.csv").set_index("tag")
    with np.load(out / "statistics.npz", allow_pickle=False) as st:
        for rule in ["fixed", "lin55"]:
            for view in ["raw", "masked"]:
                key = tag(k, "SCL", rule, view)
                candidates[key] = (
                    reweight(st[key + "_stats"], w),
                    headline.loc[key].macro_f1,
                )
        key = tag(k)
        candidates[key] = reweight(st[key + "_stats"], w), headline.loc[key].macro_f1
    for view, mode in [("masked", "orig"), ("raw", "raw")]:
        for seed in range(3):
            with np.load(d / f"roi_{mode}_s{seed}.npz", allow_pickle=False) as z:
                assert str(z["checkpoint"]) == model_hash(seed)
                np.testing.assert_array_equal(z["keys"], order)
                np.testing.assert_array_equal(z["lengths"], lengths)
                p = z["probs"]
                assert p.shape == (382, 21) and (p >= 0).all()
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            for rule in ["fixed", "lin55"]:
                key = f"roi_{view}_{rule}_{seed}"
                pred = (
                    replace_labels(rows, inds, p.argmax(1))
                    if rule == "fixed"
                    else list(fuse(rows, np.split(p, lengths.cumsum()[:-1]), 0.55))
                )
                m, cm, im, ap = scores(pred)
                m["correct_holes"] = cm.diagonal()[:2].sum()
                m["macro21"] = np.mean(
                    2 * cm.diagonal()[:21] / (cm[:21].sum(1) + cm[:, :21].sum(0))
                )
                lab[key] = outcomes(pred, positions)
                u = lab[key].to_numpy() == y
                m["correct_shared"] = sum(u & val.shared.to_numpy() & (y < 18))
                m["correct_unique"] = sum(u & ~val.shared.to_numpy() & (y < 18))
                assert m["correct_shared"] + m["correct_unique"] == m["correct"]
                df.append(dict(key=key, view=view, seed=seed, rule=rule, **m))
                arrays[key + "_stats"] = im[np.argsort(order)]
                arrays[key + "_cm"] = cm
                arrays[key + "_ap"] = ap
                candidates[key] = reweight(arrays[key + "_stats"], w), m["macro_f1"]
    table = pd.DataFrame(df)
    means = table.groupby(["view", "rule"]).mean(numeric_only=True).drop(columns="seed")
    old = (
        pd.read_csv(d / "provenance/fold_a_reference.csv")
        .set_index(["detector", "tag"])
        .loc["hm", "orig_55"]
    )
    for col in ["macro_f1", "mask18", "correct", "correct_local", "unmatched", "found"]:
        assert abs(means.loc[("masked", "lin55"), col] - float(old[col])) < 0.0001
    for rule in ["fixed", "lin55"]:

        def compare(labels, targets, refs_for_seed, rule=rule):
            diffs = []
            flips = []
            vals = []
            for x, b in zip(targets, refs_for_seed, strict=True):
                diffs.append(candidates[x][0][:, 0] - candidates[b][0][:, 0])
                vals.append(candidates[x][1] - candidates[b][1])
                ok = lab[x].to_numpy() == y
                base = lab[b].to_numpy() == y
                flips.append(
                    [np.count_nonzero(f & (y < 18)) for f in [ok & ~base, base & ~ok]]
                )
            q = np.quantile(100 * np.mean(diffs, axis=0), [0.025, 0.975])
            win, loss = np.mean(flips, axis=0)
            refs.append(
                {
                    "rule": rule,
                    "comparison": labels,
                    "pp": 100 * np.mean(vals),
                    "lo": q[0],
                    "hi": q[1],
                    "mean_gained": win,
                    "mean_lost": loss,
                }
            )

        a = [f"roi_masked_{rule}_{j}" for j in range(3)]
        compare(
            "ROI masked minus unmasked", a, [f"roi_raw_{rule}_{j}" for j in range(3)]
        )
        compare("ROI masked minus native", a, [tag(k)] * 3)
        for view in ["raw", "masked"]:
            compare("ROI masked minus SCL " + view, a, [tag(k, "SCL", rule, view)] * 3)
    table.to_csv(out / "roi_seeds.csv", index=False)
    means.to_csv(out / "roi_mean.csv")
    pd.DataFrame(refs).to_csv(out / "roi_contrasts.csv", index=False)
    lab[["image", "gt", "order", "class_id"] + table.key.tolist()].to_csv(
        out / "roi_predictions.csv", index=False
    )
    np.savez_compressed(out / "roi_statistics.npz", **arrays)
    print(
        means[
            ["macro_f1", "correct", "correct_local", "correct_holes", "mask18"]
        ].round(5)
    )


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(Path(sys.argv[2]), [int(s) for s in sys.argv[3:]])
    else:
        replay(*map(Path, sys.argv[1:]))
