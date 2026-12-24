"""How many matched labels can be recovered by picking either direct top-1?
This is an annotation-dependent reference, never an inference algorithm.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODES = ("MIX_FIX", "MIX", "ROI_FIX", "ROI")
SEEDS = (0, 1, 2)


def join_tables(t, f, order):
    keys = ["image", "order640"]
    old = f.rename(
        columns={
            order: "order640",
            "class_id": "prior_class",
            "variation": "prior_group",
        }
    )
    if len(t) != len(old):
        raise ValueError("Unequal cohort sizes")
    u = t.merge(old, on=keys, how="left", validate="one_to_one", indicator=True)
    if not u["_merge"].eq("both").all() or u.duplicated(["image", "gt_index"]).any():
        raise ValueError("Unmatched object identity")
    for a, b in [
        ("class_id", "prior_class"),
        ("group", "prior_group"),
        ("YOLO640", "YOLO"),
    ]:
        np.testing.assert_array_equal(u[a], u[b])
    for mode in ("MIX", "ROI"):
        for seed in SEEDS:
            np.testing.assert_array_equal(u[f"{mode}640_s{seed}"], u[f"{mode}_s{seed}"])
            np.testing.assert_array_equal(u[f"{mode}_FIX_s{seed}"] == 21, u.YOLO == 21)
    labels = ["YOLO640", "YOLO1280", *[f"{m}_s{k}" for m in MODES for k in SEEDS]]
    if (
        not u[labels].isin(range(22)).all().all()
        or not u.class_id.isin(range(21)).all()
    ):
        raise ValueError("Invalid class id")
    u = u.loc[
        u.class_id < 18,
        ["image", "gt_index", "order640", "group", "block", "class_id", *labels],
    ].copy()
    a = u.YOLO640.eq(u.class_id)
    b = u.YOLO1280.eq(u.class_id)
    u["either"] = a | b
    u["both_found"] = (u.YOLO640 != 21) & (u.YOLO1280 != 21)
    u["both_correct"] = a & b
    u["only640"] = a & ~b
    u["only1280"] = ~a & b
    return u.reset_index(drop=True)


def counts(t, mode):
    hit = (
        t[[f"{mode}_s{k}" for k in SEEDS]].to_numpy() == t.class_id.to_numpy()[:, None]
    )
    ideal = t.either.to_numpy()[:, None]
    added = hit & ~ideal
    lost = ~hit & ideal
    change = hit.astype(float) - ideal
    ref = int(ideal.sum())
    out = {
        "n": len(t),
        "both_correct": int(t.both_correct.sum()),
        "only640": int(t.only640.sum()),
        "only1280": int(t.only1280.sum()),
        "either": ref,
        "neither": len(t) - ref,
        "mean_correct": hit.sum(0).mean(),
        "mean_added": added.sum(0).mean(),
        "mean_lost": lost.sum(0).mean(),
        "mean_delta": change.sum(0).mean(),
        "added_all_seeds": int(added.all(1).sum()),
        "lost_all_seeds": int(lost.all(1).sum()),
        "delta_pp": 100 * change.mean(),
    }
    for k in SEEDS:
        out[f"correct_s{k}"] = int(hit[:, k].sum())
        out[f"added_s{k}"] = int(added[:, k].sum())
        out[f"lost_s{k}"] = int(lost[:, k].sum())
    if out["both_correct"] + out["only640"] + out["only1280"] != ref:
        raise ValueError("Inconsistent direct label accounting")
    return out, change.mean(1)


def intervals(t, expected, universe, seed=241224):
    # One set of paired block weights per split. Excluded objects contribute zero mass.
    unique = np.unique(universe)
    ids = pd.Index(unique).get_indexer(t.block)
    if (ids < 0).any():
        raise ValueError("Unknown source block")
    if len(unique) != expected or t.groupby("image").block.nunique().max() != 1:
        raise ValueError("Inconsistent blocks")
    keys = []
    values = []
    for scope, mask in [
        ("all", np.ones(len(t), dtype=bool)),
        ("common", t.both_found.to_numpy()),
    ]:
        for mode in MODES:
            keys.append((scope, mode))
            _, delta = counts(t, mode)
            values.extend(
                (
                    np.bincount(ids, mask * delta, minlength=expected),
                    np.bincount(ids, mask.astype(float), minlength=expected),
                )
            )
    matrix = np.stack(values, axis=1)
    samples = []
    rng = np.random.default_rng(seed)
    for _ in range(10):
        x = rng.exponential(size=(500, len(unique))) @ matrix
        if not (x[:, 1::2] > 0).all():
            raise ValueError("Empty cohort")
        samples.append(100 * x[:, ::2] / x[:, 1::2])
    q = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return {k: {"lo": lo, "hi": hi} for k, (lo, hi) in zip(keys, q.T, strict=True)}


def run(archive, results, out):
    frames = []
    summary = []
    detail = []
    for name, split, order, n, blocks in [
        ("bc_iso", "BC", "order", 302, 71),
        ("group_a", "A", "gt_index", 1160, 1351),
    ]:
        a = pd.read_csv(results / name / "objects.csv")
        b = pd.read_csv(archive / "results" / f"fusion_{name}_objects.csv")
        full = join_tables(a, b, order)
        if len(full) != n:
            raise ValueError("Main class support")
        # Weighting is defined over all source photos, including photos without primary GT.
        frames.append(full.assign(split=split))
        ci = intervals_from_all_photos(full, a, blocks)
        for scope, t in [("all", full), ("common", full[full.both_found])]:
            for mode in MODES:
                tags = {"split": split, "scope": scope, "mode": mode}
                row, _ = counts(t, mode)
                summary.append({**tags, **row, **ci[(scope, mode)]})
                for group, v in [
                    *t.groupby("group"),
                    ("holes", t[t.class_id < 2]),
                    ("local", t[t.class_id < 3]),
                    ("normal", t[t.class_id == 10]),
                    *[(f"class_{k}", c) for k, c in t.groupby("class_id")],
                ]:
                    if len(v):
                        item, _ = counts(v, mode)
                        detail.append({**tags, "group": group, **item})
    out.mkdir(exist_ok=False, parents=True)
    df = pd.DataFrame(summary)
    df.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "detail.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(out / "objects.csv", index=False)
    print(
        df[
            [
                "split",
                "scope",
                "mode",
                "n",
                "either",
                "mean_correct",
                "mean_added",
                "mean_lost",
                "mean_delta",
                "delta_pp",
                "lo",
                "hi",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


def intervals_from_all_photos(t, source, expected):
    if (
        source.block.nunique() != expected
        or source.groupby("image").block.nunique().max() != 1
    ):
        raise ValueError("Unexpected source block count")
    return intervals(t, expected, universe=source.block.unique())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "results", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    run(args.archive, args.results, args.out)
