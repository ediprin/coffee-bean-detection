"""Make the polygon order verifiable without distributing photographs or full masks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from auliya_roi_v2_train_and_eval import _label_for_image
from scipy.optimize import linear_sum_assignment

from coffee_detector.auliya_roi_classifier import extract_gt_instances_from_label


def project(xyxy, w, h, hw, side):
    gain = side / max(w, h)
    pad = np.tile([(hw[1] - round(w * gain)) // 2, (hw[0] - round(h * gain)) // 2], 2)
    return np.asarray(xyxy) * gain + pad


def match_boxes(expected, labels, boxes, target):
    distance = np.max(abs(expected[:, None, :] - boxes[None, :, :]), axis=-1)
    cost = np.where(labels[:, None] == target[None, :], distance, 1e6)
    i, j = linear_sum_assignment(cost)
    if len(i) != len(target) or len(i) != len(labels) or np.max(cost[i, j]) > 0.05:
        raise ValueError(f"Unresolved polygon: {cost[i, j]}")
    cost[i, j] = 1e6
    if np.min(cost) < 1:
        raise ValueError("Ambiguous assignment")
    return j, distance[i, j]


def overlap(a, b):
    inter = np.maximum(
        np.minimum(a[:, None, 2:], b[None, :, 2:])
        - np.maximum(a[:, None, :2], b[None, :, :2]),
        0,
    ).prod(-1)
    area1 = (a[:, 2:] - a[:, :2]).prod(-1)
    area2 = (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-7)


def compute(folder, cache, old, name, dest):
    tab = pd.read_csv(old / "split.csv")
    tab = tab[tab.split == ("test" if name == "group_a" else "val")]
    obs = tab.groupby("image", sort=False)
    result = []
    base = pd.read_csv(old / "order.csv").groupby("image") if name == "bc_iso" else None
    for n in range(tab.image.nunique()):
        with np.load(cache / f"{n:05}.npz", allow_pickle=False) as z:
            key = str(z["key"])
            t = obs.get_group(key).sort_values("gt_index")
            w, h = t.width.iloc[0], t.height.iloc[0]
            gt = extract_gt_instances_from_label(_label_for_image(folder / key), w, h)
            ids = np.asarray([x[0] for x in gt])
            np.testing.assert_array_equal(ids, t.class_id)
            xy = np.array([x[1] for x in gt])
            projected = project(xy, w, h, z["input_hw"], 640)
            order = (
                base.get_group(key).sort_values("gt").order.to_numpy()
                if base is not None
                else np.arange(len(ids))
            )
            np.testing.assert_array_equal(ids, z["gt"][order])
            calc = overlap(projected, z["boxes"].astype(float))
            diff = np.max(abs(calc - z["box"][order]), 1, initial=0)
            if np.max(diff) > 0.001:
                raise ValueError(f"640 ordering or projection failed {key} {diff}")
            for i, row in enumerate(t.itertuples()):
                result.append(
                    [key, row.gt_index, ids[i], order[i], *xy[i], w, h, diff[i]]
                )
    df = pd.DataFrame(
        result,
        columns=[
            "image",
            "gt_index",
            "class_id",
            "order640",
            "x1",
            "y1",
            "x2",
            "y2",
            "width",
            "height",
            "max_iou_error640",
        ],
    )
    assert len(df) == len(tab) and not df.duplicated(["image", "gt_index"]).any()
    df.to_csv(dest, index=False)
    print(name, len(df), df.max_iou_error640.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("photos", "cache", "reference"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=["bc_iso", "group_a"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    compute(a.photos, a.cache, a.reference, a.split, a.out)
