"""Exploratory 2 × 2 separation of class decision and confidence, on identical proposals."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_cross_group_eval import decisions, given_original_scores
from hmr_geom_eval import SPLITS, load_split, read_roi
from hmr_score import fuse, scores


def options(rows, p, ends):
    yield "YOLO", rows
    for label, w in [("MIX", 0.55), ("ROI", 1.0)]:
        new = list(fuse(rows, np.split(p, ends), w))
        yield label + "_FIX", given_original_scores(rows, new)
        yield label, new


def run(d, out):
    metrics = []
    bygroup = []
    changes = []
    classes = []
    raw = {}
    ranks = pd.read_csv(out / "rank.csv")
    for name in SPLITS:
        data = load_split(d, name)
        rows = data["rows"]
        df = data["df"]
        y = df.class_id.to_numpy()
        main = y < 18
        region = df.variation.to_numpy() if name == "group_a" else df.group.to_numpy()
        tab = df[
            ["image", "class_id", "gt_index" if name == "group_a" else "order"]
        ].copy()
        tab["variation"] = region
        groups = {
            "main": main,
            "beans": y < 12,
            "husk": (y >= 12) & main,
            "normal": y == 10,
            "holes": y < 2,
            "local": y < 3,
        }
        groups.update({str(r): main & (region == r) for r in np.unique(region)})
        raw[name + "_blocks"] = data["blocks"]
        for seed in range(3):
            p, _ = read_roi(d / name, rows, seed)
            refs = pd.read_csv(d / "reference" / f"{name}.csv")
            ref = refs[refs.seed == seed]
            if name == "group_a":
                ref = ref[ref.arm == "lin55"]
            paired = {}
            for mode, new in options(rows, p, data["ids"]):
                tag = f"{name}_{mode}_s{seed}"
                if mode == "YOLO" and seed > 0:
                    continue
                pr = decisions(new)
                m, cm, im, ap = scores(new)
                paired[mode] = pr
                np.testing.assert_array_equal(
                    [len(r["conf"]) for r in new], [len(r["conf"]) for r in rows]
                )
                if mode == "YOLO":
                    np.testing.assert_array_equal(pr, df.native)
                    initial = cm
                if mode.endswith("_FIX"):
                    np.testing.assert_array_equal(pr == 21, df.native.to_numpy() == 21)
                    np.testing.assert_array_equal(cm[:, 21], initial[:, 21])
                    assert cm[21].sum() == initial[21].sum()
                    assert all(
                        a["conf"] is b["conf"] for a, b in zip(new, rows, strict=True)
                    )
                    k = ranks[
                        (ranks.split == name)
                        & (ranks.seed == seed)
                        & (ranks.group == "main")
                        & (ranks.method == ("ROI" if mode == "ROI_FIX" else "FUSION"))
                    ]
                    assert len(k) == 1 and k.top1.iloc[0] == m["correct"]
                if mode == "MIX":
                    np.testing.assert_array_equal(pr, df[f"lin55_s{seed}"])
                    for col in [
                        "macro_f1",
                        "correct",
                        "mask18",
                        "found",
                        "unmatched",
                        "correct_local",
                    ]:
                        np.testing.assert_allclose(m[col], ref.iloc[0][col], atol=1e-7)
                if mode == "ROI" and name == "bc_iso":
                    with np.load(d / f"resolution/orig_100_s{seed}.npz") as z:
                        np.testing.assert_array_equal(
                            z["images"], [str(r["key"]) for r in rows]
                        )
                        np.testing.assert_array_equal(z["confusion"], cm)
                        np.testing.assert_array_equal(z["stats"], im)
                        np.testing.assert_allclose(z["mask_ap"], ap, atol=1e-6)
                sig = {
                    "split": name,
                    "mode": mode,
                    "seed": seed if mode != "YOLO" else -1,
                }
                f1 = 2 * cm.diagonal()[:21] / (cm.sum(0)[:21] + cm.sum(1)[:21])
                assert m["correct"] == sum(main & (y == pr))
                m.update(
                    correct_holes=sum((y < 2) & (y == pr)),
                    misses=sum(main & (pr == 21)),
                    wrong=sum(main & (pr < 21) & (pr != y)),
                    accuracy=m["correct"] / sum(main),
                    macro21=f1.mean(),
                    normal_tp=cm[10, 10],
                    normal_f1=f1[10],
                    normal_wrong=sum((y == 10) & (pr != 10) & (pr < 21)),
                    normal_misses=cm[10, 21],
                    macro_local=f1[:3].mean(),
                )
                metrics.append(dict(**sig, **m))
                tab[mode if mode == "YOLO" else f"{mode}_s{seed}"] = pr
                raw[tag + "_stats"] = im
                raw[tag + "_cm"] = cm
                for j in range(21):
                    classes.append(
                        dict(
                            **sig,
                            id=j,
                            class_name=data["names"][str(j)],
                            gt=cm[j].sum(),
                            tp=cm[j, j],
                            fp=cm[:, j].sum() - cm[j, j],
                            misses=cm[j, 21],
                            f1=f1[j],
                            mask_ap=ap[j],
                        )
                    )
                for k, idx in groups.items():
                    bygroup.append(
                        dict(
                            **sig,
                            group=k,
                            total=sum(idx),
                            correct=sum(idx & (y == pr)),
                            accuracy=(y == pr)[idx].mean(),
                            missed=sum(idx & (pr == 21)),
                        )
                    )
            for a, b in [
                ("ROI", "MIX"),
                ("ROI_FIX", "MIX_FIX"),
                ("ROI", "ROI_FIX"),
                ("MIX", "MIX_FIX"),
                ("ROI_FIX", "MIX"),
            ]:
                for k, idx in groups.items():
                    x = paired[a] == y
                    r = paired[b] == y
                    changes.append(
                        {
                            "split": name,
                            "seed": seed,
                            "group": k,
                            "arm": a,
                            "ref": b,
                            "corrected": sum(idx & x & ~r),
                            "damaged": sum(idx & ~x & r),
                            "delta": sum(idx & x) - sum(idx & r),
                            "changed": sum(idx & (paired[a] != paired[b])),
                        }
                    )
        tab.to_csv(out / f"fusion_{name}_objects.csv", index=False)
    results = pd.DataFrame(metrics)
    results.to_csv(out / "fusion.csv", index=False)
    means = results.drop(columns=["seed"]).groupby(["split", "mode"]).mean()
    means.to_csv(out / "fusion_means.csv")
    pd.DataFrame(classes).to_csv(out / "fusion_classes.csv", index=False)
    pd.DataFrame(bygroup).to_csv(out / "fusion_groups.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "fusion_changes.csv", index=False)
    np.savez_compressed(out / "fusion_stats.npz", **raw)
    print(
        means[
            ["correct", "macro_f1", "mask18", "normal_tp", "correct_local", "unmatched"]
        ].round(4)
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]), Path(sys.argv[2]))
