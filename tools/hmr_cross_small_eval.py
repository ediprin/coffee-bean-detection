"""Top prediction by photo on a separate, alternate 640-pixel export."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def top_labels(scores, lengths):
    if (
        scores.shape != (lengths.sum(), 21)
        or not np.isfinite(scores).all()
        or (lengths < 0).any()
    ):
        raise ValueError("Inconsistent image scores")
    labels = np.full(len(lengths), 21, dtype=int)
    for j, a in enumerate(np.split(scores, lengths.cumsum()[:-1])):
        if len(a) and a.max() >= 0.25:
            labels[j] = a.argmax() % 21
    return labels


def check_meta(d, manifest):
    old = pd.read_csv(d / "archive/group_a_top1.csv")
    ref = old[~old.image.duplicated(keep=False)].set_index("image")
    if (
        len(manifest) != 484
        or manifest.class_id.nunique() != 18
        or manifest.class_id.max() != 17
    ):
        raise ValueError("Invalid class coverage")
    for col in ["image", "file", "digest"]:
        if manifest[col].duplicated().any():
            raise ValueError("Duplicate key")
    if set(manifest.image) & set(pd.read_csv(d / "membership.csv").image):
        raise ValueError("Group overlap")
    for col in ["image", "file"]:
        st = manifest[col].str.split("/").str[-1].str.split(".rf.", regex=False).str[0]
        if col == "image":
            names = st
        if st.duplicated().any() or not names.equals(st):
            raise ValueError("Ambiguous alternate exports")
    np.testing.assert_array_equal(ref.loc[manifest.image].class_id, manifest.class_id)


def run(d, out):
    a = d / "archive"
    table = pd.read_csv(a / "small_manifest.csv")
    check_meta(d, table)
    pred = table[["image", "class_id"]].copy()
    y = pred.class_id.to_numpy()
    rows = []
    with np.load(a / "small_scores.npz") as z:
        np.testing.assert_array_equal(z["keys"], pred.image)
        det = z["detector"]
        counts = z["lengths"]
        assert len(counts) == len(pred) and (det.max(1) >= 0.05).all()
        assert z["boxes"].shape == (len(det), 4) and not np.allclose(det.sum(1), 1)
        for seed in [-1, 0, 1, 2]:
            if seed == -1:
                scores = det
            else:
                prob = z[f"s{seed}"]
                if prob.shape != det.shape or (prob < 0).any():
                    raise ValueError("Invalid ROI scores")
                np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
                scores = 0.45 * det + 0.55 * prob
            choice = top_labels(scores, counts)
            pred["native" if seed == -1 else f"roi{seed}"] = choice
            yes = choice == y
            if seed == -1:
                base = yes
            rows.append(
                {
                    "seed": seed,
                    "correct": sum(yes),
                    "total": len(y),
                    "macro_recall": (np.bincount(y, yes) / np.bincount(y)).mean(),
                    "local": sum(yes & (y < 3)),
                    "total_local": sum(y < 3),
                    "missed": sum(choice == 21),
                    "gained": sum(yes & ~base),
                    "lost": sum(~yes & base),
                }
            )
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(out / "alternate.csv", index=False)
    pred.to_csv(out / "alternate_predictions.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
