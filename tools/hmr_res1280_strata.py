"""Post-hoc size strata for observed decisions. Ground truth is required, so this is diagnostic only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_res1280_scale import typical


def nearest(r):
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0) or not np.isfinite(r).all():
        raise ValueError("Expected valid ratios")
    gap = np.abs(np.log2(r)) - np.abs(np.log2(2 * r))
    return np.select([gap > 1e-10, gap < -1e-10], ["near1280", "near640"], "tie")


def paired(g):
    y = g.class_id
    a, b = g.YOLO640 == y, g.YOLO1280 == y
    out = {
        "n": len(g),
        "n_classes": y.nunique(),
        "median_length640": g.longside640.median(),
        "median_ratio": g.ratio.median(),
        "correct640": a.sum(),
        "correct1280": b.sum(),
        "gain": (~a & b).sum(),
        "loss": (a & ~b).sum(),
        "net": b.sum() - a.sum(),
        "delta_correct_pp": 100 * (b.sum() - a.sum()) / len(g),
    }
    for side in [640, 1280]:
        found = g[f"YOLO{side}"] != 21
        weak = g[f"YOLO{side}_found001"]
        if weak.dtype != bool:
            raise ValueError("Expected boolean candidate flags")
        out[f"miss{side}"] = (~found).sum()
        out[f"weak_match{side}"] = weak.sum()
        out[f"weak_only{side}"] = (weak & ~found).sum()
        out[f"operating_only{side}"] = (~weak & found).sum()
    for key in ["MIX640", "ROI640"]:
        out[key + "_correct"] = np.mean(
            [(g[f"{key}_s{k}"] == y).sum() for k in range(3)]
        )
    return out


def common_classes(table):
    piv = table.pivot(index="class_id", columns="closer", values="delta_correct_pp")
    z = piv.reindex(columns=["near640", "near1280"]).dropna()
    diff = z.near1280 - z.near640
    return {
        "n_shared": len(z),
        "mean_pp_near640": z.near640.mean(),
        "mean_pp_near1280": z.near1280.mean(),
        "gap_pp": diff.mean(),
        "positive": (diff > 0).sum(),
        "negative": (diff < 0).sum(),
        "equal": (diff == 0).sum(),
    }


def annotate(t, src, med):
    keys = ["image", "gt_index", "class_id", "height", "width"]
    u = t.merge(
        src[keys + ["longside640", "variation"]], on=keys, validate="one_to_one"
    )
    if len(u) != len(t) or len(u) != len(src):
        raise ValueError("Manifest agreement")
    actual = 640 * np.maximum(u.x2 - u.x1, u.y2 - u.y1) / np.maximum(u.height, u.width)
    np.testing.assert_allclose(actual, u.longside640, atol=1e-4, rtol=0)
    u = u[u.class_id < 18].copy()
    u["median_train"] = u.class_id.map(med)
    u["ratio"] = u.longside640 / u.median_train
    u["closer"] = nearest(u.ratio)
    return u


def run(ref, results, out):
    train = pd.read_csv(ref / "train.csv")
    sizes = typical(train)
    split = pd.read_csv(ref / "split.csv")
    source = split[split.split == "train"]
    if sizes.n.sum() != 2130 or len(sizes) != 21 or len(source) != len(train):
        raise ValueError("Train split")
    np.testing.assert_allclose(
        sizes["median"], source.groupby("class_id").longside640.median(), atol=1e-5
    )
    tables = []
    details = []
    summary = []
    compared = []
    for part, scope, name, n in [
        ("bc_iso", "BC", "val", 302),
        ("group_a", "A", "test", 1160),
    ]:
        t = pd.read_csv(results / part / "objects.csv")
        u = annotate(t, split[split.split == name], sizes["median"])
        if len(u) != n:
            raise ValueError("Wrong primary object count")
        if part == "group_a" and not u.variation.equals(u.group):
            raise ValueError("Variation mapping")
        tables.append(
            u[
                [
                    "image",
                    "gt_index",
                    "group",
                    "variation",
                    "class_id",
                    "longside640",
                    "median_train",
                    "ratio",
                    "closer",
                    "YOLO640",
                    "YOLO1280",
                ]
            ]
        )
        for section, g in [(scope, u), *u.groupby("group")]:
            current = []
            for flag, v in [("all", g), *g.groupby("closer")]:
                summary.append({"subset": section, "closer": flag, **paired(v)})
                if flag == "all":
                    continue
                for idx, c in v.groupby("class_id"):
                    current.append(
                        {
                            "subset": section,
                            "closer": flag,
                            "class_id": idx,
                            **paired(c),
                        }
                    )
            details.extend(current)
            compared.append(
                {"subset": section, **common_classes(pd.DataFrame(current))}
            )
    frame = pd.DataFrame(summary)
    out.mkdir(exist_ok=False, parents=True)
    frame.to_csv(out / "summary.csv", index=False)
    pd.concat(tables).to_csv(out / "ratios.csv", index=False)
    pd.DataFrame(details).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(compared).to_csv(out / "shared_classes.csv", index=False)
    print(
        frame[
            [
                "subset",
                "closer",
                "n",
                "correct640",
                "correct1280",
                "net",
                "delta_correct_pp",
                "ROI640_correct",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(pd.DataFrame(compared).round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("ref", "results", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    run(args.ref, args.results, args.out)
