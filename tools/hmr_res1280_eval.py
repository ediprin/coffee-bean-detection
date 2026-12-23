"""Reproduce the 640/1280 comparison from image-free detector and ROI outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_cross_group_eval import decisions
from hmr_geom_eval import load_split, read_roi
from hmr_integrate_contrasts import reweight
from hmr_replay import _sha256
from hmr_res1280_order import match_boxes, project
from hmr_score import fuse, match, scores


def pair_inputs(folder, reference, name, base):
    hi = folder / name
    spec = json.loads((hi / "meta.json").read_text())
    old = json.loads((reference / name / "meta.json").read_text())["index"]
    for k in (
        "detector",
        "names",
        "count",
        "batch",
        "mask_ratio",
        "policy",
        "agnostic_nms",
        "nms",
        "params",
    ):
        if spec[k] != old[k]:
            raise ValueError(f"Protocol differs on {k}")
    assert spec["size"] == 1280 and old["size"] == 640 and not spec["with_roi"]
    assert spec["manifest"] == _sha256(reference / "split.csv")
    tab = pd.read_csv(folder / f"order_{name}.csv")
    assert tab.max_iou_error640.max() < 0.001
    assert not tab.duplicated(["image", "gt_index"]).any()
    assert not tab.duplicated(["image", "order640"]).any()
    groups = tab.groupby("image", sort=False)
    assert len(groups) == len(base["rows"]) == spec["count"]
    rows = []
    aligned = []
    with np.load(hi / "rows.npz", allow_pickle=False) as z:
        for i, low in enumerate(base["rows"]):
            r = {
                k: z[f"{i}_{k}"]
                for k in ("key", "gt", "conf", "cls", "box", "mask", "gt_boxes")
            }
            key = str(r["key"])
            if key != str(low["key"]):
                raise ValueError(f"Different validation order at {i}: {key}")
            m = groups.get_group(key).sort_values("order640").copy()
            np.testing.assert_array_equal(m.order640, np.arange(len(m)))
            np.testing.assert_array_equal(m.class_id, low["gt"])
            xy = project(
                m[["x1", "y1", "x2", "y2"]].to_numpy(),
                m.width.iloc[0],
                m.height.iloc[0],
                spec["shapes"][i],
                1280,
            )
            ix, err = match_boxes(xy, low["gt"], r["gt_boxes"], r["gt"])
            m["order1280"] = ix
            m["distance1280"] = err
            for k in ("mask", "box", "gt"):
                r[k] = r[k][ix]
            np.testing.assert_array_equal(r["gt"], low["gt"])
            assert len(r["cls"]) == len(r["conf"]) and np.all(
                (r["cls"] >= 0) & (r["cls"] < 21)
            )
            for k in ("box", "mask"):
                assert r[k].shape == (len(m), len(r["cls"]))
                assert np.isfinite(r[k]).all() and np.all(
                    (0 <= r[k]) & (r[k] <= 1.00001)
                )
            rows.append(r)
            aligned.append(m)
    return rows, pd.concat(aligned, ignore_index=True), spec


def metrics(rows):
    m, c, stats, aps = scores(rows)
    m.update(scores(rows, agnostic=True))
    n = c[:21].sum(1)
    tp = np.diag(c)[:21]
    pos = c[:, :21].sum(0)
    f = 2 * tp / (pos + n)
    m.update(
        missed=n[:18].sum() - m["found"],
        wrong=m["found"] - m["correct"],
        macro_local=f[:3].mean(),
        macro_holes=f[:2].mean(),
        f1_single=f[1],
        f1_multiple=f[0],
        correct_single=tp[1],
        correct_multiple=tp[0],
        single_to_multi=c[1, 0],
        multi_to_single=c[0, 1],
        f1_normal=f[10],
        normal_correct=tp[10],
        normal_false_accept=c[:12, 10].sum() - tp[10],
    )
    assert np.isclose(m["macro_f1"], f[:18].mean())
    return (
        m,
        c,
        stats,
        pd.DataFrame(
            {
                "id": range(21),
                "gt": n,
                "tp": tp,
                "fp": pos - tp,
                "missed": c[:21, 21],
                "wrong": n - c[:21, 21] - tp,
                "f1": f,
                "mask_ap": aps,
            }
        ),
    )


def diagnostics(rows):
    out = []
    for r in rows:
        y = r["gt"]
        pairs = match(r["box"], r["conf"], 0.25, 0.50)
        weak = match(r["box"], r["conf"], 0.001, 0.50)
        for j in range(len(y)):
            pick = pairs.get(j)
            out.append(
                [
                    r["conf"][pick] if pick is not None else np.nan,
                    r["box"][j, pick] if pick is not None else np.nan,
                    j in weak,
                ]
            )
    return np.array(out, dtype=float)


def comparisons(stat, base, seed=241226):
    labels, ids = np.unique(base["blocks"], return_inverse=True)
    assert len(labels) == (71 if base["name"] == "bc_iso" else 1351)
    rng = np.random.default_rng(seed)
    # Aggregate statistical counts within a block before applying paired weights.
    compressed = {}
    for tag, arrs in stat.items():
        compressed[tag] = []
        for z in arrs:
            a = np.zeros((len(labels), 3, 18))
            np.add.at(a, ids, z)
            compressed[tag].append(a)
    values = {k: [] for k in stat}
    for _ in range(10):
        weights = rng.exponential(size=(500, len(labels)))
        for tag, arrs in compressed.items():
            values[tag].append(np.mean([reweight(v, weights) for v in arrs], axis=0))
    return {k: np.vstack(v) for k, v in values.items()}


def compare(ref, high, table, stat, seed_metrics, base):
    y = table.class_id.to_numpy()
    active = y < 18
    new = table[high].to_numpy()
    rows = []
    for tag in ref:
        p = table[tag].to_numpy()
        common = (new < 21) & (p < 21) & active
        rows.append(
            {
                "ref": tag,
                "common": common.sum(),
                "ref_correct_common": (common & (p == y)).sum(),
                "high_correct_common": (common & (new == y)).sum(),
                "gained": (active & (new == y) & (p != y)).sum(),
                "lost": (active & (new != y) & (p == y)).sum(),
                "became_missed": (active & (p < 21) & (new == 21)).sum(),
                "became_found": (active & (p == 21) & (new < 21)).sum(),
                "correct_to_wrong": (common & (p == y) & (new != y)).sum(),
                "correct_to_miss": (active & (p == y) & (new == 21)).sum(),
                "wrong_to_correct": (common & (p != y) & (new == y)).sum(),
                "miss_to_correct": (active & (p == 21) & (new == y)).sum(),
            }
        )
    draws = comparisons(stat, base)
    diffs = []
    means = seed_metrics.groupby("mode").mean(numeric_only=True)
    for mode in ("YOLO640", "MIX640", "ROI640"):
        delta = means.loc[high] - means.loc[mode]
        sample = 100 * (draws[high] - draws[mode])
        one = {
            "ref": mode,
            "new": high,
            "correct_delta": delta.correct,
            "mask18_pp": 100 * delta.mask18,
        }
        for j, col in enumerate(("macro_f1", "macro_local", "macro_holes")):
            one[col + "_pp"] = 100 * delta[col]
            one[col + "_lo"], one[col + "_hi"] = np.quantile(
                sample[:, j], [0.025, 0.975]
            )
        diffs.append(one)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def run(reference, src, name, output):
    if not __debug__:
        raise RuntimeError("Assertions are required")
    b = load_split(reference, name)
    low = b["rows"]
    high, tab, spec = pair_inputs(src, reference, name, b)
    meta = b["df"]
    np.testing.assert_array_equal(tab.image, meta.image)
    np.testing.assert_array_equal(tab.class_id, meta.class_id)
    np.testing.assert_array_equal(
        tab.order640, meta["order" if name == "bc_iso" else "gt_index"]
    )
    tab["group"] = meta["group" if name == "bc_iso" else "variation"]
    tab["block"] = np.repeat(b["blocks"], [len(r["gt"]) for r in low])
    variants = [("YOLO640", -1, low), ("YOLO1280", -1, high)]
    for seed in range(3):
        p, _ = read_roi(reference / name, low, seed)
        for mode, w in [("MIX640", 0.55), ("ROI640", 1.0)]:
            variants.append((mode, seed, list(fuse(low, np.split(p, b["ids"]), w))))
    series = []
    raw = {}
    stat = {}
    byclass = []
    bygroup = []
    keys = []
    y = tab.class_id.to_numpy()
    for mode, seed, r in variants:
        key = mode if seed == -1 else f"{mode}_s{seed}"
        tag = {"mode": mode, "seed": seed}
        m, c, counts, classes = metrics(r)
        if mode == "YOLO1280":
            assert abs(m["mask18"] - spec["metrics"]["mask_map50_95_18"]) < 0.001
        if mode == "YOLO640":
            np.testing.assert_array_equal(decisions(r), meta.native)
        if mode == "MIX640":
            np.testing.assert_array_equal(decisions(r), meta[f"lin55_s{seed}"])
        pred = decisions(r)
        assert (pred[y < 18] == y[y < 18]).sum() == m["correct"]
        tab[key] = pred
        if mode != "YOLO1280":
            keys.append(key)
        if seed == -1:
            aux = diagnostics(r)
            tab[key + "_confidence"] = aux[:, 0]
            tab[key + "_iou"] = aux[:, 1]
            tab[key + "_found001"] = aux[:, 2].astype(bool)
            m["found001"] = int(aux[y < 18, 2].sum())
        stat.setdefault(mode, []).append(counts)
        raw[key + "_cm"] = c
        raw[key + "_stats"] = counts
        series.append({**tag, **m})
        classes["class_name"] = classes.id.map(lambda j: b["names"][str(j)])
        byclass.append(classes.assign(**tag))
        for group, ii in [
            ("beans", y < 12),
            ("husks", (y >= 12) & (y < 18)),
            ("holes", y < 2),
            ("local", y < 3),
            ("normal", y == 10),
        ] + [
            (k, (tab.group == k).to_numpy() & (y < 18))
            for k in sorted(tab.group.unique())
        ]:
            bygroup.append(
                {
                    **tag,
                    "group": group,
                    "n": ii.sum(),
                    "correct": (pred[ii] == y[ii]).sum(),
                    "missed": (pred[ii] == 21).sum(),
                    "wrong": ((pred[ii] != y[ii]) & (pred[ii] < 21)).sum(),
                }
            )
    frame = pd.DataFrame(series)
    mean = (
        frame.drop(columns="seed").groupby("mode", sort=False).mean(numeric_only=True)
    )
    changes, delta = compare(keys, "YOLO1280", tab, stat, frame, b)
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "seeds.csv", index=False)
    mean.to_csv(output / "means.csv")
    pd.concat(byclass).to_csv(output / "classes.csv", index=False)
    pd.DataFrame(bygroup).to_csv(output / "groups.csv", index=False)
    tab.to_csv(output / "objects.csv", index=False)
    changes.to_csv(output / "paired.csv", index=False)
    delta.to_csv(output / "contrasts.csv", index=False)
    np.savez_compressed(output / "stats.npz", **raw)
    print(
        mean[
            ["correct", "macro_f1", "mask18", "agn_mask", "found", "missed", "wrong"]
        ].round(5)
    )
    print(delta[["ref", "macro_f1_pp", "macro_f1_lo", "macro_f1_hi"]].round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("split", choices=["bc_iso", "group_a"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.reference, args.inputs, args.split, args.output)
