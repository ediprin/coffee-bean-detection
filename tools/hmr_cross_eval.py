"""Compare all trained ROI v2 heads on the same four locked Fold A detectors."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_convnext_eval import replace_labels
from hmr_integrate_align import verify
from hmr_integrate_capture import HASHES
from hmr_integrate_eval import get_rows, outcomes
from hmr_integrate_fit import members
from hmr_integrate_roi import model_hash
from hmr_score import fuse, scores


def tag(k, view="masked", rule="lin55"):
    return k + "__" + view + "__" + rule


def native(k):
    return tag(k, "none", "native")


def read_probs(d, k, name, seed, rows):
    with np.load(d / f"{k}_{name}_s{seed}.npz", allow_pickle=False) as a:
        assert str(a["checkpoint"]) == model_hash(seed)
        np.testing.assert_array_equal(a["keys"], [str(z["key"]) for z in rows])
        counts = np.array([(z["conf"] >= 0.05).sum() for z in rows])
        np.testing.assert_array_equal(a["lengths"], counts)
        p = a["probs"]
        assert p.shape == (counts.sum(), 21) and (p >= 0).all() and np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        return p, counts, str(a["crop_sha256"])


def variants(d, k, rows, full):
    yield "none", "native", -1, rows
    valid = [r["conf"] >= 0.05 for r in rows]
    for view, name in [("masked", "orig"), ("raw", "raw")]:
        if not full and name == "raw":
            continue
        digests = set()
        for seed in range(3):
            p, counts, digest = read_probs(d, k, name, seed, rows)
            digests.add(digest)
            fixed = replace_labels(rows, valid, p.argmax(1))
            yield view, "fixed", seed, fixed
            mix = list(fuse(rows, np.split(p, counts.cumsum()[:-1]), 0.55))
            yield view, "lin55", seed, mix
        assert len(digests) == 1


def run(d, out, full=True):
    verify(d / "provenance")
    _, v = members(d)
    out.mkdir(exist_ok=True, parents=True)
    pos = v.groupby("image").indices
    keys = sorted(pos)
    y = v.class_id.to_numpy()
    assert len(keys) == 119 and [int((y < j).sum()) for j in [2, 3, 12, 18, 21]] == [
        43,
        70,
        int((y < 12).sum()),
        302,
        376,
    ]
    known = pd.read_csv(d / "provenance/previous_roi.csv").set_index(
        ["view", "rule", "seed"]
    )
    q = v[["image", "gt", "order", "class_id", "block", "shared", "group"]].copy()
    shared = q.shared.to_numpy()
    assert sum((y < 18) & ~shared) == 185
    photos = q.drop_duplicates("image")[["image", "block", "group"]]
    assert photos.image.tolist() == keys
    photos.to_csv(out / "photos.csv", index=False)
    rows = []
    classes = []
    z = {}
    for k in HASHES:
        ix, original = get_rows(d, k)
        order = [str(r["key"]) for r in original]
        assert sorted(order) == keys
        for r in original:
            np.testing.assert_array_equal(r["gt"], y[pos[str(r["key"])]])
        for view, rule, seed, new in variants(d, k, original, full):
            label = tag(k, view, rule)
            key = label + "__" + str(seed)
            m, cm, im, ap = scores(new)
            if seed == -1:
                assert abs(m["mask18"] - ix["metrics"]["mask_map50_95_18"]) < 0.001
                origin = cm
            else:
                for a, b in zip(original, new, strict=True):
                    assert a["box"] is b["box"] and a["mask"] is b["mask"]
                    if rule == "fixed":
                        assert a["conf"] is b["conf"]
                if rule == "fixed":
                    np.testing.assert_array_equal(cm[:, 21], origin[:, 21])
                    assert cm[21, :].sum() == origin[21, :].sum()
            z[key + "_stats"] = im[np.argsort(order)]
            z[key + "_cm"] = cm
            pred = outcomes(new, pos)
            q[key] = pred
            good = y == pred
            assert (
                sum(good & (y < 18)) == m["correct"]
                and sum(good & (y < 3)) == m["correct_local"]
            )
            assert cm[:21, :].sum() == 376 and cm[:18, :].sum() == 302
            denom = cm[:21].sum(1) + cm[:, :21].sum(0)
            f1 = 2 * cm.diagonal()[:21] / denom
            m.update(
                macro21=f1.mean(),
                macro_local=f1[:3].mean(),
                macro_holes=f1[:2].mean(),
                correct_holes=good[y < 2].sum(),
                correct21=good.sum(),
                correct_unshared=sum(good & (y < 18) & ~shared),
                correct_shared=sum(good & (y < 18) & shared),
                correct_B=sum(good & (y < 18) & (q.group == "B").to_numpy()),
                correct_C=sum(good & (y < 18) & (q.group == "C").to_numpy()),
                found21=sum(pred < 21),
                predicted21=int(cm[:, :21].sum()),
            )
            if k == "haar_mask2" and seed >= 0:
                ref = known.loc[view, rule, seed]
                for metric in [
                    "correct",
                    "correct_local",
                    "macro_f1",
                    "mask18",
                    "unmatched",
                    "found",
                    "correct_holes",
                ]:
                    assert abs(ref[metric] - m[metric]) < 1e-8
            rows.append(
                dict(
                    key=key,
                    model=label,
                    detector=k,
                    view=view,
                    rule=rule,
                    seed=seed,
                    **m,
                )
            )
            for j in range(21):
                classes.append(
                    {
                        "key": key,
                        "model": label,
                        "seed": seed,
                        "id": j,
                        "name": ix["names"][str(j)],
                        "gt": cm[j].sum(),
                        "pred": cm[:, j].sum(),
                        "tp": cm[j, j],
                        "fp": cm[:, j].sum() - cm[j, j],
                        "fn": cm[j].sum() - cm[j, j],
                        "missed": cm[j, 21],
                        "f1": f1[j],
                        "mask_ap": ap[j],
                    }
                )
        print(k, "scored", flush=True)
    scores_table = pd.DataFrame(rows)
    assert len(scores_table) == (52 if full else 28)
    means = (
        scores_table.drop(columns=["seed", "key"])
        .groupby(["model", "detector", "view", "rule"], sort=False)
        .mean(numeric_only=True)
    )
    for f in ("macro_f1", "correct", "correct_local", "mask18"):
        for op in ("min", "max"):
            means[f + "_" + op] = (
                scores_table.groupby("model", sort=False)[f]
                .agg(op)
                .reindex(means.index.get_level_values("model"))
                .to_numpy()
            )
    means.to_csv(out / "means.csv")
    scores_table.to_csv(out / "seeds.csv", index=False)
    pd.DataFrame(classes).to_csv(out / "classes.csv", index=False)
    q.to_csv(out / "objects.csv", index=False)
    np.savez_compressed(out / "statistics.npz", **z)
    print(
        means.reset_index()
        .query("rule=='native' or rule=='lin55'")[
            [
                "detector",
                "view",
                "macro_f1",
                "correct",
                "correct_local",
                "correct_holes",
                "mask18",
                "unmatched",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), "--masked-only" not in sys.argv)
