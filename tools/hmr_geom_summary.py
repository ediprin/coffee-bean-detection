"""Estimate paired differences with the same photo weights and paired head seeds."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_geom_eval import SPLITS
from hmr_integrate_contrasts import reweight


def load_table(out, suffix, full):
    frames = []
    for split in SPLITS:
        for study in ["frozen", "refit"] if full else ["frozen"]:
            for s in range(3):
                df = pd.read_csv(out / f"{split}_{study}_s{s}_{suffix}.csv")
                assert (
                    set(df.seed) == {s}
                    and set(df.split) == {split}
                    and set(df.study) == {study}
                )
                frames.append(df)
    return pd.concat(frames, ignore_index=True)


def pack(out, split, study):
    by = {}
    if study == "fusion":
        df = pd.read_csv(out / "fusion.csv").rename(columns={"mode": "arm"})
        with np.load(out / "fusion_stats.npz") as z:
            blocks = z[split + "_blocks"]
            for tag in ["ROI", "MIX", "ROI_FIX", "MIX_FIX"]:
                by[tag] = [z[f"{split}_{tag}_s{i}_stats"] for i in range(3)]
        specs = [
            ("ROI", "MIX"),
            ("ROI_FIX", "MIX_FIX"),
            ("ROI", "ROI_FIX"),
            ("MIX", "MIX_FIX"),
            ("ROI_FIX", "MIX"),
        ]
    else:
        df = pd.read_csv(out / "metrics.csv").query("study==@study")
        baseline = "BASE" if study == "frozen" else "REL"
        comps = sorted(set(df.arm) - {baseline})
        for seed in range(3):
            with np.load(out / f"{split}_{study}_s{seed}.npz") as z:
                if seed == 0:
                    blocks = z["blocks"]
                np.testing.assert_array_equal(blocks, z["blocks"])
                for tag in comps + [baseline]:
                    by.setdefault(tag, []).append(z[tag + "_stats"])
        specs = [(k, baseline) for k in comps]
    return df[df.split == split], by, blocks, specs


def weighted_f1(stats, w):
    m = stats[0].shape
    assert len(stats) == 3 and m[1:] == (3, 18) and all(v.shape == m for v in stats)
    return np.mean([reweight(v, w)[:, 0] for v in stats], axis=0)


def run(out, full=True):
    metrics = load_table(out, "metrics", full)
    assert len(metrics) == (60 if full else 30)
    metrics.to_csv(out / "metrics.csv", index=False)
    means = metrics.drop(columns=["seed"]).groupby(["split", "study", "arm"]).mean()
    means.to_csv(out / "means.csv")
    for key, fields in [("groups", ["group"]), ("classes", ["id", "class_name"])]:
        x = load_table(out, key, full).drop(columns=["seed"])
        x.groupby(["split", "study", "arm", *fields]).mean().to_csv(
            out / f"{key}_mean.csv"
        )
    effects = []
    for name in SPLITS:
        for study in ["fusion", "frozen"] + (["refit"] if full else []):
            df, by, blocks, specs = pack(out, name, study)
            units, ix = np.unique(blocks, return_inverse=True)
            assert len(units) == (71 if name == "bc_iso" else 1351)
            rng = np.random.default_rng(231225)
            draws = {tag: [] for tag in by}
            for _ in range(10):
                w = np.ascontiguousarray(rng.exponential(size=(500, len(units)))[:, ix])
                for tag, stats in by.items():
                    draws[tag].append(weighted_f1(stats, w))
            for tag, stats in by.items():
                draws[tag] = np.concatenate(draws[tag])
                np.testing.assert_allclose(
                    weighted_f1(stats, np.ones((1, len(ix))))[0],
                    df.loc[df.arm == tag, "macro_f1"].mean(),
                    atol=1e-9,
                )
            for arm, ref in specs:
                u, v = [
                    df.loc[df.arm == z].sort_values("seed").set_index("seed")
                    for z in [arm, ref]
                ]
                assert list(u.index) == list(v.index) == [0, 1, 2]
                lo, hi = np.quantile(100 * (draws[arm] - draws[ref]), [0.025, 0.975])
                e = {
                    "split": name,
                    "study": study,
                    "arm": arm,
                    "ref": ref,
                    "n_blocks": len(units),
                    "f1_lo": lo,
                    "f1_hi": hi,
                }
                for col in [
                    "macro_f1",
                    "mask18",
                    "correct",
                    "normal_tp",
                    "correct_local",
                    "correct_holes",
                    "unmatched",
                    "found",
                ]:
                    change = (u[col] - v[col]) * (
                        100 if col in ("macro_f1", "mask18") else 1
                    )
                    for suffix in ["mean", "min", "max"]:
                        e[col + "_" + suffix] = getattr(change, suffix)()
                effects.append(e)
    pd.DataFrame(effects).to_csv(out / "contrasts.csv", index=False)
    cross = metrics.groupby(["split", "study", "arm"], as_index=False)[
        ["roi_candidates", "roi_flips", "decision_flips", "fixed_flips"]
    ].sum()
    cross.to_csv(out / "total_flips.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--frozen-only" not in sys.argv)
