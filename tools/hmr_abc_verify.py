"""Independent score checks for all rows and optional exact CPU refitting of all 54 heads."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from hmr_abc_audit import required
from hmr_abc_features import NAMES, VIEWS
from hmr_abc_fit import SEEDS, configure, dataset, train
from sklearn.metrics import f1_score


def recheck_scores(abc):
    t = dataset(abc / "audit")
    d = abc / "results"
    table = pd.read_csv(d / "predictions.csv.gz")
    detail = pd.read_csv(d / "metrics.csv")
    keys = ["fold", "set", "role", "view", "mode", "seed"]
    required(
        not detail.duplicated(keys).any() and len(detail) == 486, "Wrong number of rows"
    )
    expected = detail.set_index(keys)
    checked = 0
    largest = 0.0
    for (fold, category, role, view), df in table.groupby(
        ["fold", "set", "role", "view"]
    ):
        for which in (
            ["official", "restricted"] if category == "official" else [category]
        ):
            eligible = t[t["fold_" + fold] == role]
            if which != "official":
                eligible = eligible.loc[~eligible.flagged]
            frame = (
                df if which != "restricted" else df[df.object_id.isin(eligible.index)]
            )
            np.testing.assert_array_equal(frame.object_id, eligible.index)
            np.testing.assert_array_equal(frame.y, eligible.class_id)
            np.testing.assert_array_equal(frame.variation, eligible.variation)
            y = frame.y.to_numpy()
            for mode in VIEWS:
                for seed in SEEDS:
                    p = frame[f"{mode}_s{seed}"].to_numpy()
                    target = expected.loc[(fold, which, role, view, mode, seed)]
                    per = f1_score(y, p, labels=list(range(21)), average=None)
                    ref = np.array(
                        [
                            per[:18].mean(),
                            per.mean(),
                            per[:3].mean(),
                            per[:2].mean(),
                            per[10],
                        ]
                    )
                    a = target[
                        ["macro18", "macro21", "local", "holes", "normal"]
                    ].to_numpy(dtype=float)
                    required(
                        np.isfinite(a).all()
                        and sum((p == y) & (y < 18)) == target.correct18
                        and sum(p == y) == target.correct21,
                        "Incorrect counts",
                    )
                    largest = max(largest, float(np.abs(a - ref).max()))
                    checked += 1
    required(checked == 486 and largest < 1e-10, "Different F1 calculation")
    return {"crop_metric_rows": checked, "max_error_sklearn_f1": largest}


def recheck_detect(abc):
    t = dataset(abc / "audit")
    d = abc / "detection"
    p = pd.read_csv(d / "predictions.csv.gz")
    detail = pd.read_csv(d / "metrics.csv")
    per = pd.read_csv(d / "classes.csv.gz")
    required(len(detail) == 37 and len(per) == 37 * 21, "Incomplete detection table")
    np.testing.assert_array_equal(sorted(p.object_id), t.index[t.group == "A"])
    np.testing.assert_array_equal(t.loc[p.object_id, "class_id"], p.y)
    np.testing.assert_array_equal(t.loc[p.object_id, "image"], p.image)
    y = p.y.to_numpy()
    native = p.YOLO.to_numpy()
    for row in detail.itertuples():
        col = "YOLO" if row.policy == "YOLO" else f"{row.mode}_{row.policy}_s{row.seed}"
        labels = p[col].to_numpy()
        kept = y < 18
        if row.policy == "LABEL":
            np.testing.assert_array_equal(native == 21, labels == 21)
        primary = (labels == y) & kept
        required(
            row.correct == sum(primary)
            and row.missed == sum(kept & (labels == 21))
            and row.gain == sum(primary & (native != y))
            and row.damage == sum((y == native) & kept & ~primary),
            "Incorrect detection counts",
        )
        c = per[
            (per["mode"] == row.mode)
            & (per.seed == row.seed)
            & (per.policy == row.policy)
        ].sort_values("id")
        np.testing.assert_array_equal(c.id, range(21))
        np.testing.assert_array_equal(c.tp, np.bincount(y[y == labels], minlength=21))
        f = 2 * c.tp / (c["gt"] + c.tp + c.fp)
        np.testing.assert_allclose(
            [row.mask18, row.macro_f1, row.macro21],
            [c.mask_ap.iloc[:18].mean(), f.iloc[:18].mean(), f.mean()],
            atol=1e-10,
            rtol=0,
        )
    return {"detector_rows_checked": len(detail), "a_test_all": len(p)}


def refit(abc):
    with TemporaryDirectory() as tmp:
        for fold in NAMES:
            train(abc / "audit", abc / "features", Path(tmp), fold)
            original = abc / "fit" / fold
            repeat = Path(tmp) / fold
            with (
                np.load(original / "heads.npz") as a,
                np.load(repeat / "heads.npz") as b,
            ):
                required(set(a.files) == set(b.files), "Changed output")
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
            pd.testing.assert_frame_equal(
                pd.read_csv(original / "training.csv.gz"),
                pd.read_csv(repeat / "training.csv.gz"),
                check_exact=True,
            )
    return {"heads_exactly_refitted": 54, "epochs_per_head": 24}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("abc", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    configure()
    result = {**recheck_scores(a.abc), **recheck_detect(a.abc)}
    if a.refit:
        result.update(refit(a.abc))
    with a.report.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result)
