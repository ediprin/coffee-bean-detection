"""Reconcile annotation order with recorded YOLO box IoUs before assigning appearance flags."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from auliya_roi_v2_train_and_eval import _label_for_image
from PIL import Image
from scipy.optimize import linear_sum_assignment

from coffee_detector.auliya_roi_classifier import extract_gt_instances_from_label


def locate(root, d, folder="cache/hm_iso"):
    matched = []
    for file in sorted((root / folder).glob("*.npz")):
        with np.load(file) as z:
            image = str(z["key"])
            f = root / "dev" / image
            with Image.open(f) as rgb:
                w, h = rgb.size
            ih, iw = z["input_hw"]
            gt = extract_gt_instances_from_label(_label_for_image(f), w, h)
            a = np.array([v[1] for v in gt])
            ids = np.array([v[0] for v in gt])
            target = z["gt"]
            assert len(a) == len(target)
            gain = 640 / max(h, w)
            a = a * gain + np.tile(
                [(iw - round(w * gain)) // 2, (ih - round(h * gain)) // 2], 2
            )
            b = z["boxes"].astype(float)
            inter = np.maximum(
                np.minimum(a[:, None, 2:], b[None, :, 2:])
                - np.maximum(a[:, None, :2], b[None, :, :2]),
                0.0,
            ).prod(-1)
            area1 = (a[:, 2:] - a[:, :2]).prod(-1)
            area2 = (b[:, 2:] - b[:, :2]).prod(-1)
            overlap = inter / (area1[:, None] + area2[None, :] - inter + 1e-7)
            amount = np.abs(overlap[:, None, :] - z["box"][None, :, :]).max(2)
            cost = np.where(ids[:, None] == target[None, :], amount, 10.0)
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj, strict=True):
                other = np.min(np.delete(cost[i], j), initial=10.0)
                matched.append([image, i, ids[i], j, cost[i, j], other])
    frame = pd.DataFrame(
        matched, columns=["image", "gt", "class_id", "order", "max_error", "next_error"]
    )
    frame.to_csv(d / "assignment.csv", index=False)
    print("GT error", frame.max_error.max(), "min second", frame.next_error.min())
    if frame.max_error.max() > 0.001 or frame.next_error.min() < 0.01:
        raise ValueError("Unresolved order")
    return frame


def report(d, frame):
    meta = pd.read_csv(d / "roi_inventory.csv")
    q = meta[(meta.fold_a_role == "val") & (meta.class_id < 18)]
    q = q.merge(frame, on=["image", "gt", "class_id"], validate="1:1")
    assert len(q) == 302
    s = pd.read_csv(d / "similarities.csv")
    pred = pd.read_csv(d / "fold_a/pairs.csv").rename(
        columns={"gt": "order", "cls": "class_id"}
    )
    tab = q.merge(pred, on=["image", "order", "class_id"], validate="1:1")
    assert len(tab) == 302
    comparisons = []
    for bound in [0.80, 0.85, 0.9, 0.95]:
        subset = s[(s.texture_corr >= bound) & (s.mae <= 10)]
        tab["similar"] = tab.id.isin(subset["query"])
        for method in ["top1", "orig", "fixed_orig", "raw", "fixed_raw"]:
            keys = (
                ["top1"] if method == "top1" else [f"{method}_s{i}" for i in range(3)]
            )
            tab[method + "_correct"] = tab[keys].eq(tab.class_id, axis=0).mean(axis=1)
            for group in ["all", "B", "C"]:
                tr = tab if group == "all" else tab[tab.group == group]
                for sim, sub in tr.groupby("similar"):
                    correct = sub[method + "_correct"]
                    comparisons.append(
                        [
                            bound,
                            method,
                            group,
                            sim,
                            len(sub),
                            correct.sum(),
                            correct.mean(),
                        ]
                    )
        if bound == 0.9:
            tab.to_csv(d / "matched_appearance.csv", index=False)
    c = pd.DataFrame(
        comparisons,
        columns=[
            "min_correlation",
            "method",
            "group",
            "similar",
            "n",
            "correct",
            "correct_rate",
        ],
    )
    c.to_csv(d / "appearance_strata.csv", index=False)
    print(
        c[(c.min_correlation == 0.9) & (c.group == "all")]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    d = root / "bc/results"
    frame = locate(root, d)
    if (d / "fold_a/pairs.csv").exists():
        report(d, frame)
