"""Post-hoc shift in the typical training length of the label predicted at two resolutions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def typical(t):
    if (
        set(t.fold_a_role) != {"train"}
        or set(t.group) != {"B", "C"}
        or t.duplicated(["image", "gt"]).any()
    ):
        raise ValueError("Expected unique B+C training annotations")
    if not (t.long_640 > 0).all() or not np.isfinite(t.long_640).all():
        raise ValueError("Invalid sizes")
    return t.groupby("class_id").long_640.agg(
        n="size",
        median="median",
        q1=lambda v: v.quantile(0.25),
        q3=lambda v: v.quantile(0.75),
    )


def direction(a, b, medians):
    if np.any((a < 0) | (b < 0) | (a >= len(medians)) | (b >= len(medians))):
        raise ValueError("Unpaired class")
    change = medians[b] - medians[a]
    return np.sign(np.where(abs(change) < 1e-6, 0, change)).astype(int)


def family(g, classes):
    a = g.YOLO640.to_numpy()
    b = g.YOLO1280.to_numpy()
    r = np.full(22, -1)
    r[classes] = [0, 1, 2]
    stay = (r[a] >= 0) & (r[b] >= 0)
    shift = r[b] - r[a]
    return {
        "total": len(g),
        "both_in_family": stay.sum(),
        "higher": (stay & (shift > 0)).sum(),
        "lower": (stay & (shift < 0)).sum(),
        "same": (stay & (shift == 0)).sum(),
        "outside640": (r[a] < 0).sum(),
        "outside1280": (r[b] < 0).sum(),
        "left_family": ((r[b] < 0) & (r[a] >= 0)).sum(),
        "entered_family": ((r[a] < 0) & (r[b] >= 0)).sum(),
    }


def breakdown(g, weights, index):
    n = len(g)
    if n == 0:
        return {"n": 0}
    x = g.direction.to_numpy()
    larger = np.sum(x > 0)
    nblocks = weights.shape[1]
    ix = index[g.index]
    den = weights @ np.bincount(ix, minlength=nblocks)
    num = weights @ np.bincount(ix[x > 0], minlength=nblocks)
    lo, hi = np.quantile(num / den, [0.025, 0.975])
    return {
        "n": n,
        "larger": larger,
        "equal": np.sum(x == 0),
        "smaller": np.sum(x < 0),
        "p_larger": larger / n,
        "lo": lo,
        "hi": hi,
    }


def run(train, table, out):
    if not __debug__:
        raise ValueError("Require checks")
    t = pd.read_csv(train)
    g = pd.read_csv(table)
    assert (
        len(t) == 2130 and t.image.nunique() == 676 and not set(g.image) & set(t.image)
    )
    assert not g.duplicated(["image", "gt_index"]).any()
    med = typical(t)
    assert med.index.tolist() == list(range(21))
    ref = med["median"].to_numpy()
    g = g[g.class_id < 18].reset_index(drop=True).copy()
    units, ix = np.unique(g.block, return_inverse=True)
    labels = set(g.group)
    assert labels in ({"B", "C"}, {"V1", "V2"}) and len(g) == (
        302 if "B" in labels else 1160
    )
    rng = np.random.default_rng(241224)
    weights = rng.exponential(size=(5000, len(units)))
    c = g[(g.YOLO640 < 21) & (g.YOLO1280 < 21)].copy()
    c["direction"] = direction(c.YOLO640.to_numpy(), c.YOLO1280.to_numpy(), ref)
    c["shift"] = np.where(
        c.YOLO640 == c.YOLO1280,
        "same",
        np.where(
            c.YOLO640 == c.class_id,
            "correct_to_wrong",
            np.where(c.YOLO1280 == c.class_id, "wrong_to_correct", "wrong_to_other"),
        ),
    )
    c["typical640"] = ref[c.YOLO640.to_numpy()]
    c["typical1280"] = ref[c.YOLO1280.to_numpy()]
    tab = []
    husks = []
    for label in ["all", *sorted(labels)]:
        common = c if label == "all" else c[c.group == label]
        for case in [
            "all_changes",
            "correct_to_wrong",
            "wrong_to_correct",
            "wrong_to_other",
        ]:
            data = (
                common[common["shift"] != "same"]
                if case == "all_changes"
                else common[common["shift"] == case]
            )
            tab.append(
                dict(
                    group=label,
                    case=case,
                    common=len(common),
                    **breakdown(data, weights, ix),
                )
            )
        for k, cls in [("coffee_husk", [13, 14, 12]), ("parchment", [16, 17, 15])]:
            husks.append(
                dict(
                    group=label,
                    family=k,
                    **family(common[common.class_id.isin(cls)], cls),
                )
            )
    output = pd.DataFrame(tab)
    assert output.iloc[0].n == output.iloc[1:4].n.sum()
    out.mkdir(parents=True, exist_ok=False)
    output.to_csv(out / "directions.csv", index=False)
    pd.DataFrame(husks).to_csv(out / "husk_sizes.csv", index=False)
    med.to_csv(out / "train_sizes.csv")
    c[
        [
            "image",
            "gt_index",
            "class_id",
            "group",
            "block",
            "YOLO640",
            "YOLO1280",
            "shift",
            "typical640",
            "typical1280",
            "direction",
        ]
    ].to_csv(out / "object_shifts.csv", index=False)
    pd.crosstab(c.YOLO640, c.YOLO1280).reindex(
        index=range(21), columns=range(21), fill_value=0
    ).to_csv(out / "label_matrix.csv")
    print(output[output["case"] == "all_changes"].round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["train", "table", "out"]:
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    run(args.train, args.table, args.out)
