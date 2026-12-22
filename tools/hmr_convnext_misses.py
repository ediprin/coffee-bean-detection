"""Post-hoc threshold sensitivity. Retain all six settings, without selecting an optimum."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_convnext_eval import detection_rows, replace_labels
from hmr_local_stats import counts
from hmr_score import match


def run(d, o):
    rows, valid = detection_rows(d, "fixed", 0)
    base = np.load(o / "transfer_BC_0.npz")["ridge__S_GID"][1265:]
    rows = replace_labels(rows, valid, base)
    obj = pd.read_csv(d / "patterns.csv")
    batches = pd.read_csv(d / "assignment.csv")
    z = batches.merge(
        obj[["id", "image", "gt", "cluster90"]], on=["image", "gt"], validate="1:1"
    )
    ids = z.set_index(["image", "order"])
    keys = batches.image.drop_duplicates().tolist()
    threshold_records = []
    miss = []
    for th in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        cm = np.zeros((22, 22), int)
        for key, row in zip(keys, rows, strict=True):
            pair = match(row["box"], row["conf"], th, 0.50)
            for j, c in enumerate(row["gt"]):
                y = int(row["cls"][pair[j]]) if j in pair else 21
                cm[c, y] += 1
                if th != 0.25 or y != 21:
                    continue
                vec = row["box"][j]
                k = np.flatnonzero(vec >= 0.50)
                item = ids.loc[(key, j)]
                if not len(k):
                    apex = None
                    reason = "no_iou50"
                else:
                    apex = int(k[np.argmax(row["conf"][k])])
                    reason = (
                        "score_below_025"
                        if row["conf"][apex] < th
                        else "one_to_one_competition"
                    )
                miss.append(
                    {
                        "image": key,
                        "id": int(item.id),
                        "gt": int(item["gt"]),
                        "true": c,
                        "cluster": int(item.cluster90),
                        "reason": reason,
                        "best_iou": vec.max(initial=0),
                        "best_score": 0 if apex is None else row["conf"][apex],
                        "iou_for_best_score": 0 if apex is None else vec[apex],
                        "predicted_label": int(row["cls"][apex])
                        if apex is not None and row["conf"][apex] >= 0.05
                        else -1,
                    }
                )
            for k in set(np.flatnonzero(row["conf"] >= th)) - set(pair.values()):
                cm[21, int(row["cls"][k])] += 1
        if th == 0.25:
            np.testing.assert_array_equal(
                cm, np.load(o / "cm.npz")["fixed_ridge__S_GID_0"]
            )
        threshold_records.append(
            {
                "confidence": th,
                **counts(cm),
                "miss_multi": cm[0, 21],
                "miss_one": cm[1, 21],
            }
        )
    pd.DataFrame(threshold_records).to_csv(o / "thresholds.csv", index=False)
    pd.DataFrame(miss).to_csv(o / "unmatched_gt.csv", index=False)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
