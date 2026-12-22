"""Sensitivity by local class and image-level overlap flags. No threshold tuning."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def holes(d):
    records = []
    for src in ["roi", "detector"]:
        tags = pd.read_csv(d / (src + "_mean.csv")).tag
        for tag in tags:
            keys = (
                [tag]
                if tag in ("top1", "standard", "end2end")
                else [f"{tag}_s{i}" for i in range(3)]
            )
            cm = np.mean([np.load(d / (k + ".npz"))["confusion"] for k in keys], 0)
            for label, idx in [
                ("one_or_more", [0, 1]),
                ("more_than_one", [0]),
                ("one", [1]),
                ("spotted", [2]),
            ]:
                a = cm[idx]
                records.append(
                    [
                        tag,
                        label,
                        a.sum(),
                        cm.diagonal()[idx].sum(),
                        a[:, 21].sum(),
                        a[:, 11].sum(),
                        a[:, 9].sum(),
                        a[:, 0:2].sum(),
                    ]
                )
    pd.DataFrame(
        records,
        columns=[
            "tag",
            "group",
            "gt",
            "correct",
            "missed",
            "pred_broken",
            "pred_immature",
            "pred_any_hole",
        ],
    ).to_csv(d / "holes.csv", index=False)


def subset(d):
    s = pd.read_csv(d / "similarities.csv")
    q = pd.read_csv(d / "roi_inventory.csv")
    q = q[q.fold_a_role == "val"]
    rows = []
    for corr in [0.80, 0.85, 0.9, 0.95]:
        near = set(
            q[q.id.isin(s[(s.texture_corr >= corr) & (s.mae <= 10)]["query"])].image
        )
        if corr == 0.9:
            pd.DataFrame(
                [(n, n in near) for n in sorted(set(q.image))],
                columns=["image", "flag"],
            ).to_csv(d / "flagged_images.csv", index=False)
        for f in sorted((d / "fold_a").glob("*.npz")):
            with np.load(f) as z:
                mask = ~np.isin(z["images"], list(near))
                tp, pred, gt = z["stats"][mask].sum(0)
                f1 = (2 * tp / (pred + gt)).mean() if all(gt > 0) else np.nan
                rows.append(
                    [
                        corr,
                        f.stem,
                        mask.sum(),
                        tp.sum(),
                        gt.sum(),
                        int((gt > 0).sum()),
                        f1,
                    ]
                )
    a = pd.DataFrame(
        rows,
        columns=[
            "corr",
            "tag",
            "photos",
            "correct",
            "total",
            "represented",
            "macro_f1",
        ],
    )
    a.to_csv(d / "whole_image_subset.csv", index=False)
    a["tag"] = a.tag.str.replace("_s[012]$", "", regex=True)
    print(a[a["corr"] == 0.9].groupby("tag").mean().round(4).to_string())


if __name__ == "__main__":
    d = Path(sys.argv[1])
    holes(d)
    subset(d)
