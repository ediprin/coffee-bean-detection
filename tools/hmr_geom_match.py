"""Post-hoc matching on the annotated class and box length only, never on outputs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def match_size(df, cap):
    if cap < 1 or not (df.longside640 > 0).all() or not df.index.is_unique:
        raise ValueError("Invalid caliper, sizes or indices")
    n = len(df) + 1
    ids = []
    for c in range(18):
        a, b = [df[(df.class_id == c) & (df.variation == v)] for v in ("V1", "V2")]
        dist = np.abs(
            np.log(
                a.longside640.to_numpy()[:, None] / b.longside640.to_numpy()[None, :]
            )
        )
        limit = np.log(cap) + 1e-12
        valid = dist <= limit
        r, s = linear_sum_assignment(np.where(valid, dist, n * (1 + limit)))
        for i, j in zip(r, s, strict=True):
            if valid[i, j]:
                ids.append((a.index[i], b.index[j]))
    return np.asarray(ids, dtype=int).reshape(-1, 2)


def run(d, out):
    a = pd.read_csv(d / "reference/group_a_objects.csv")
    split = pd.read_csv(d / "split.csv")
    keyed = (
        split[split.split == "test"]
        .set_index(["image", "gt_index"])
        .loc[pd.MultiIndex.from_frame(a[["image", "gt_index"]])]
    )
    for k in ["variation", "class_id"]:
        np.testing.assert_array_equal(a[k], keyed[k])
    np.testing.assert_allclose(a.longside640, keyed.longside640)
    x = a[a.class_id < 18].copy()
    assert len(x) == 1160 and x.image.nunique() == 1159

    def okay(df, cols):
        return (df[cols].to_numpy() == df.class_id.to_numpy()[:, None]).mean(1)

    configs = {"native": ["native"], "fused": [f"lin55_s{s}" for s in range(3)]}
    matched = []
    summary = []
    for cap in [1.05, 1.10, 1.20]:
        ia, ib = match_size(x[["class_id", "variation", "longside640"]], cap).T
        u, v = x.loc[ia], x.loc[ib]
        assert u.index.is_unique and v.index.is_unique and len(ia)
        np.testing.assert_array_equal(u.class_id, v.class_id)
        pairs = pd.DataFrame(
            {
                "ratio_limit": cap,
                "id1": ia,
                "id2": ib,
                "class_id": u.class_id.to_numpy(),
            }
        )
        for i, row in enumerate([u, v], 1):
            for field in ["image", "gt_index", "longside640"]:
                pairs[field + str(i)] = row[field].to_numpy()
            for k, cols in configs.items():
                pairs[k + str(i)] = okay(row, cols)
        ratio = pairs.longside6401 / pairs.longside6402
        assert np.maximum(ratio, 1 / ratio).max() <= cap + 1e-9
        for k in configs:
            a1, a2 = pairs[k + "1"], pairs[k + "2"]
            summary.append(
                {
                    "ratio_limit": cap,
                    "method": k,
                    "n": len(pairs),
                    "nclass": u.class_id.nunique(),
                    "median1": u.longside640.median(),
                    "median2": v.longside640.median(),
                    "median_ratio": ratio.median(),
                    "share_larger": (ratio > 1).mean(),
                    "acc1": a1.mean(),
                    "acc2": a2.mean(),
                    "delta_pp": (a1 - a2).mean() * 100,
                    "mean_abs_log_gap": np.abs(np.log(ratio)).mean(),
                }
            )
        matched.append(pairs)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(matched).to_csv(out / "size_pairs.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "size_contrasts.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
