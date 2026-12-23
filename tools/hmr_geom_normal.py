"""Threshold-free normal-vs-defective ranking among beans matched by the original detector."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_geom_eval import SPLITS, load_split, read_roi
from hmr_geom_rank import selected
from sklearn.metrics import average_precision_score, roc_auc_score


def one_score(y, scores, negative):
    if scores.shape != (len(y), 21) or not np.isfinite(scores).all():
        raise ValueError("Invalid score matrix")
    if negative == 10 or negative not in range(-1, 12):
        raise ValueError("Not a defect")
    keep = (y < 12) if negative == -1 else ((y == 10) | (y == negative))
    target = y[keep] == 10
    if not target.any() or target.all():
        raise ValueError("No positive or negative")
    z = scores[keep, 10]
    guess = scores[keep].argmax(1)
    return {
        "normal": sum(target),
        "defect": sum(~target),
        "auc": roc_auc_score(target, z),
        "avg_precision": average_precision_score(target, z),
        "normal_pred_normal": sum(target & (guess == 10)),
        "defect_pred_normal": sum(~target & (guess == 10)),
        "median_normal": float(np.median(z[target])),
        "median_defect": float(np.median(z[~target])),
    }


def run(d, out):
    results = []
    for name in SPLITS:
        a = load_split(d, name)
        idx = selected(a["rows"])
        paired = idx >= 0
        y = a["df"].class_id.to_numpy()[paired]
        det = np.concatenate([r["s1"] for r in a["rows"]])[idx[paired]]
        for seed in range(3):
            roi = read_roi(d / name, a["rows"], seed)[0][idx[paired]]
            for method, z in [
                ("YOLO", det),
                ("ROI", roi),
                ("FUSION", 0.45 * det + 0.55 * roi),
            ]:
                for j in range(-1, 12):
                    if j == 10:
                        continue
                    info = one_score(y, z, j)
                    results.append(
                        dict(
                            split=name,
                            seed=seed,
                            method=method,
                            negative=j,
                            label="all_bean_defects" if j < 0 else a["names"][str(j)],
                            **info,
                        )
                    )
    df = pd.DataFrame(results)
    df.to_csv(out / "normal_by_seed.csv", index=False)
    df.drop(columns="seed").groupby(
        ["split", "method", "negative", "label"]
    ).mean().to_csv(out / "normal_summary.csv")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
