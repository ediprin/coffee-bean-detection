"""Describe stable error directions on previously inspected predictions without fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_abc_audit import required


def directions(label, fold, t, cols, names):
    y = t.y.to_numpy()
    pred = t[cols].to_numpy()
    required(
        pred.shape == (len(y), 3) and np.isin(pred, range(22)).all(),
        "Missing predictions",
    )
    records = []
    for i in sorted(set(y)):
        name = names[i]
        p = pred[y == i]
        voted = np.stack([np.bincount(r, minlength=22) for r in p])
        required(voted.sum() == 3 * len(p), "Incorrect vote count")
        for k in np.flatnonzero(voted.sum(0)):
            records.append(
                {
                    "system": label,
                    "fold": fold,
                    "truth": i,
                    "true_name": name,
                    "assigned": k,
                    "predicted_name": names[k],
                    "support": len(p),
                    "s0": sum(p[:, 0] == k),
                    "s1": sum(p[:, 1] == k),
                    "s2": sum(p[:, 2] == k),
                    "mean": voted[:, k].sum() / 3,
                    "majority_count": sum(voted[:, k] >= 2),
                    "unanimous_count": sum(voted[:, k] == 3),
                }
            )
    return records


def analyze(abc, out):
    names = json.loads((abc / "audit/contract.json").read_text())["names"] + ["missed"]
    gt = pd.read_csv(abc / "results/predictions.csv.gz").query(
        "role=='test' and set=='official' and view=='NATIVE'"
    )
    actual = pd.read_csv(abc / "detection/predictions.csv.gz")
    results = []
    for f in "ABC":
        results.extend(
            directions(
                "GT_NATIVE",
                f,
                gt[gt.fold == f],
                [f"NATIVE_s{s}" for s in range(3)],
                names,
            )
        )
    for policy in ["LABEL", "ROI", "MIX"]:
        results.extend(
            directions(
                "YOLO_ROI_V2_" + policy,
                "A",
                actual,
                [f"ROI_V2_{policy}_s{s}" for s in range(3)],
                names,
            )
        )
    df = pd.DataFrame(results)
    group = df.groupby(["system", "fold", "truth"])
    np.testing.assert_allclose(
        group["mean"].sum(), group.support.first(), rtol=0, atol=1e-10
    )
    required(
        (group.majority_count.sum() <= group.support.first()).all(),
        "Overlapping majorities",
    )
    # These priorities were chosen after looking at the error tables.
    pred = actual[[f"ROI_V2_ROI_s{s}" for s in range(3)]].to_numpy()
    cases = actual[["object_id", "image", "index_in_detector_gt", "y", "YOLO"]].copy()
    cases["assigned"] = pred[:, 0]
    cases["stable"] = (pred == pred[:, :1]).all(axis=1)
    table = pd.read_csv(abc / "audit/objects.csv.gz")
    np.testing.assert_array_equal(table.loc[cases.object_id, "image"], cases.image)
    cases["variation"] = table.loc[cases.object_id, "variation"].to_numpy()
    inspect = cases[
        cases.stable
        & (
            ((cases.y == 1) & (cases.assigned == 0))
            | ((cases.y == 10) & cases.assigned.isin([9, 1]))
        )
    ]
    required(
        len(inspect)
        == df.loc[
            (df.system == "YOLO_ROI_V2_ROI")
            & (
                ((df.truth == 1) & (df.assigned == 0))
                | ((df.truth == 10) & df.assigned.isin([9, 1]))
            ),
            "unanimous_count",
        ].sum(),
        "Case mismatch",
    )
    inspect.to_csv(out.with_name(out.stem + "_inspect.csv"), index=False, mode="x")
    df.to_csv(out, index=False, float_format="%.12g", mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("abc", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyze(a.abc, a.out)
