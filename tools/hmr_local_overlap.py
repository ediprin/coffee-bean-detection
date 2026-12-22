"""All pairs within each photograph. Compare polygons in original pixels."""

import itertools
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from coffee_detector.auliya_roi_classifier import extract_gt_instances_from_label


def polygon_iou(a, b):
    xy = np.concatenate([a, b])
    origin = xy.min(axis=0).astype(int) - 2
    w, h = np.ceil(xy.max(axis=0) - origin + 3).astype(int)

    def mask(pts):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.rint(pts - origin).astype(np.int32)], 1)
        return m

    f, g = mask(a), mask(b)
    return np.count_nonzero(f & g) / max(np.count_nonzero(f | g), 1)


def run(b, d):
    q = pd.read_csv(d / "patterns.csv")
    out = []
    for (group, image), t in q.groupby(["group", "image"]):
        path = b / "dev" / image
        with Image.open(path) as im:
            w, h = im.size
        labels = path.parent.parent / "labels" / path.with_suffix(".txt").name
        z = extract_gt_instances_from_label(labels, w, h)
        assert [x[0] for x in z] == t.class_id.to_list()
        for i, j in itertools.combinations(range(len(z)), 2):
            c, boxa, aa = z[i]
            v, boxb, bb = z[j]
            x, y = np.array(boxa), np.array(boxb)
            inter = np.maximum(
                0, np.minimum(x[2:], y[2:]) - np.maximum(x[:2], y[:2])
            ).prod()
            iou = inter / ((x[2:] - x[:2]).prod() + (y[2:] - y[:2]).prod() - inter)
            assert aa is not None and bb is not None
            poly = polygon_iou(aa, bb) if inter > 0 else 0.0
            out.append(
                [
                    group,
                    image,
                    int(t.iloc[i].id),
                    int(t.iloc[j].id),
                    i,
                    j,
                    c,
                    v,
                    iou,
                    poly,
                    c != v,
                ]
            )
    f = pd.DataFrame(
        out,
        columns=[
            "group",
            "image",
            "id_a",
            "id_b",
            "gt_a",
            "gt_b",
            "class_a",
            "class_b",
            "box_iou",
            "mask_iou",
            "conflict",
        ],
    )
    print(len(f), len(f[f.mask_iou >= 0.8]), len(f[f.mask_iou >= 0.5]))
    print(f.nlargest(10, "mask_iou").drop(columns="image").to_string(index=False))
    f.to_csv(d / "overlap.csv.gz", index=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
