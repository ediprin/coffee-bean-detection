"""Class-specific failure modes and the agreement of three classifiers on the same objects."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def consensus(truth, native, post):
    if not (native.shape == truth.shape and post.shape == (3, len(truth))):
        raise ValueError("Want three paired predictions per annotation")
    before = native == truth
    after = post == truth[None, :]
    return {
        "n": len(truth),
        "before": int(before.sum()),
        "average_correct": after.sum(1).mean(),
        "all_correct": after.all(0).sum(),
        "never_correct": (~after).all(0).sum(),
        "all_rescued": (~before & after.all(0)).sum(),
        "all_damaged": (before & (~after).all(0)).sum(),
        "corrected_mean": (~before[None, :] & after).sum(1).mean(),
        "damaged_mean": (before[None, :] & ~after).sum(1).mean(),
        "predictions_agree": (post == post[:1]).all(0).sum(),
    }


def run(out):
    a = pd.read_csv(out / "group_a_objects.csv")
    y = a.class_id.to_numpy()
    primary = y < 18
    post = a[[f"lin55_s{s}" for s in range(3)]].to_numpy().T
    native = a.native.to_numpy()
    labels = a.groupby("class_id").class_name.first().to_dict()
    labels[21] = "missed"
    assert set(labels) == set(range(22))
    c = pd.read_csv(out / "group_a_classes.csv")
    initial = c[c.arm == "native"].set_index("id")
    after = c[c.arm == "lin55"].groupby("id").mean(numeric_only=True)
    with np.load(out / "group_a_confusion.npz") as z:
        mat = np.stack([z[f"lin55_s{s}"] for s in range(3)]).mean(0)
    groups = []
    counts = []
    for tag, ix in [
        ("main", primary),
        ("local", y < 3),
        ("holes", y < 2),
        ("V1", primary & (a.variation == "V1")),
        ("V2", primary & (a.variation == "V2")),
    ]:
        groups.append({"group": tag, **consensus(y[ix], native[ix], post[:, ix])})
    for j in range(21):
        use = y == j
        row = consensus(y[use], native[use], post[:, use])
        assert row["n"] == mat[j].sum().round() and row["average_correct"] == mat[j, j]
        np.testing.assert_allclose(
            mat[j], np.bincount(post[:, use].ravel(), minlength=22) / 3
        )
        wrong = mat[j, :21].copy()
        wrong[j] = 0
        r = wrong.argmax()
        counts.append(
            dict(
                id=j,
                name=labels[j],
                **row,
                initial_f1=initial.loc[j, "f1"],
                final_f1=after.loc[j, "f1"],
                most_frequent_wrong=labels[r] if wrong[r] > 0 else "",
                mean_wrong_count=wrong[r],
                misses=mat[j, 21],
            )
        )
    pd.DataFrame(counts).to_csv(out / "group_a_errors.csv", index=False)
    pd.DataFrame(groups).to_csv(out / "group_a_agreement.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
