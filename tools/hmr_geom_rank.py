"""Evaluate the rank of the correct class on the same detector matches, accounting for unpaired GT."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_geom_eval import SPLITS, load_split, read_roi
from hmr_score import match


def truth_ranks(p, y):
    if (
        p.shape != (len(y), 21)
        or not np.isfinite(p).all()
        or not ((y >= 0) & (y < 21)).all()
    ):
        raise ValueError("Score/label mismatch")
    order = np.argsort(-p, kind="stable", axis=1)
    return order[:, 0], (order == y[:, None]).argmax(1) + 1


def selected(rows):
    idx = []
    offset = 0
    for r in rows:
        ids = np.flatnonzero(r["conf"] >= 0.05)
        lut = {old: offset + j for j, old in enumerate(ids)}
        pairs = match(r["box"], r["conf"], 0.25, 0.5)
        idx.extend(lut[pairs[j]] if j in pairs else -1 for j in range(len(r["gt"])))
        offset += len(ids)
    return np.array(idx, dtype=int)


def run(d, out):
    rec = []
    flips = []
    detail = []
    for name in SPLITS:
        split = load_split(d, name)
        rows = split["rows"]
        t = split["df"]
        idx = selected(rows)
        paired = idx >= 0
        np.testing.assert_array_equal(paired, t.native != 21)
        sel = t[paired]
        det = np.concatenate([r["s1"] for r in rows])[idx[paired]]
        y = sel.class_id.to_numpy()
        np.testing.assert_array_equal(det.argmax(1), sel.native)
        variant = t.variation if name == "group_a" else t.group
        masks = {
            "main": t.class_id < 18,
            "normal": t.class_id == 10,
            "local": t.class_id < 3,
            "holes": t.class_id < 2,
            "beans": t.class_id < 12,
            "husk": t.class_id.between(12, 17),
        }
        masks.update(
            {
                str(v): (variant == v) & (t.class_id < 18)
                for v in sorted(variant.unique())
            }
        )
        for seed in range(3):
            p, _ = read_roi(d / name, rows, seed)
            roi = p[idx[paired]]
            fused = 0.45 * det + 0.55 * roi
            z = sel[["image", "class_id"]].copy()
            z["gt"] = sel["gt_index"] if name == "group_a" else sel["order"]
            z["split"] = name
            z["seed"] = seed
            predictions = {}
            for method, v in [("YOLO", det), ("ROI", roi), ("FUSION", fused)]:
                guess, rank = truth_ranks(v, y)
                z[method] = guess
                z[method + "_rank"] = rank
                predictions[method] = guess
                if method == "FUSION" and name == "group_a":
                    np.testing.assert_array_equal(
                        guess, sel[f"fused_label_only_s{seed}"]
                    )
                for group, mask in masks.items():
                    k = mask.to_numpy()[paired]
                    rec.append(
                        dict(
                            split=name,
                            seed=seed,
                            group=group,
                            method=method,
                            n=mask.sum(),
                            matched=k.sum(),
                            **{
                                f"top{l}": int(sum(k & (rank <= l)))
                                for l in [1, 2, 3, 5]
                            },
                            mean_rank=rank[k].mean(),
                            mean_score=v.max(1)[k].mean(),
                            wrong_ge90=int(sum(k & (rank > 1) & (v.max(1) >= 0.9))),
                        )
                    )
            detail.append(z)
            a = predictions["YOLO"] == y
            b = predictions["ROI"] == y
            c = predictions["FUSION"] == y
            for group, mask in masks.items():
                k = mask.to_numpy()[paired]
                flips.append(
                    {
                        "split": name,
                        "group": group,
                        "seed": seed,
                        "n": k.sum(),
                        "yolo_only": sum(k & a & ~b),
                        "roi_only": sum(k & ~a & b),
                        "both": sum(k & a & b),
                        "neither": sum(k & ~a & ~b),
                        "same_wrong": sum(
                            k & ~a & ~b & (predictions["YOLO"] == predictions["ROI"])
                        ),
                        "fusion_correct": sum(k & c),
                        "fusion_unique": sum(k & c & ~a & ~b),
                        "gain_vs_roi": sum(k & ~b & c),
                        "lost_vs_roi": sum(k & b & ~c),
                    }
                )
    pd.DataFrame(rec).to_csv(out / "rank.csv", index=False)
    pd.DataFrame(flips).to_csv(out / "rank_changes.csv", index=False)
    pd.concat(detail).to_csv(out / "rank_objects.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
