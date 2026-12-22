"""Independent checks on held-out predictions, the data partition and the headline effect."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def verify(d):
    q = pd.read_csv(d / "patterns.csv")
    cv = pd.read_csv(d / "cv5_membership.csv.gz")
    fitted = pd.read_csv(d / "cv5_predictions.csv.gz")
    report = pd.read_csv(d / "cv5_scores.csv")
    assert q["id"].equals(cv["id"]) and cv["id"].equals(fitted["id"])
    assert q.image.equals(cv.image) and q.class_id.equals(cv.class_id)
    assert len(report) == 90
    y = q.class_id.to_numpy()
    for z in report.itertuples():
        f = f"{z.design}_{z.split_seed}"
        assert cv.groupby("image")[f].nunique().max() == 1 and cv[f].nunique() == 3
        assert cv.groupby(f)["class_id"].nunique().min() == 21
        overlap = cv.groupby("cluster90")[f].transform("nunique") > 1
        assert overlap.sum() == z.shared and (overlap & (y < 2)).sum() == z.shared_holes
        if z.design == "blocked":
            assert z.shared == 0 and cv.groupby("block")[f].nunique().max() == 1
        p = fitted[f"{f}_{z.arm}_{z.seed}"].to_numpy()
        assert np.all((p >= 0) & (p < 21))
        assert np.sum((p == y) & (y < 2)) == z.correct_holes
        np.testing.assert_allclose(
            [f1_score(y, p, average="macro", labels=np.arange(k)) for k in (18, 2)],
            [z.macro18, z.mean_f1_holes],
            atol=1e-10,
        )
    for task in ["gt_BC", "gt_CB", "det_BC", "fixed_BC"]:
        ref = pd.read_csv(d / "seeds.csv")
        predictions = pd.read_csv(d / f"{task}_pred.csv.gz")
        for row in ref[ref.task == task].itertuples():
            part = predictions[predictions.seed == row.seed]
            y = part.class_id.to_numpy()
            p = part[row.model].to_numpy()
            np.testing.assert_allclose(
                [f1_score(y, p, average="macro", labels=np.arange(k)) for k in (18, 2)],
                [row.macro18, row.mean_f1_holes],
                atol=1e-10,
            )
    frames = pd.read_csv(d / "det_BC_pred.csv.gz").merge(
        q[["id", "cluster90"]], on="id", how="left"
    )
    h = frames[frames.class_id < 2]
    delta = (h.all_GID == h.class_id).astype(int) - (h.all_GI == h.class_id).astype(int)
    ids = (
        q[(q.group == "C") & (q.class_id == 0)]
        .cluster90.value_counts()
        .nlargest(2)
        .index
    )
    assert delta.sum() == 98 and delta[h.cluster90.isin(ids)].sum() == 83
    assert h[h.cluster90.isin(ids)].image.nunique() == 20
    assert pd.read_csv(d / "checks.csv").label_disagreements.sum() == 0
    print(
        "Verified 90 CV configurations, zero shared pattern IDs for the grouped split, all main F1 values and the two-pattern contribution."
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
