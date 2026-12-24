"""Independently recompute matched labels from the stored class vectors and IoUs.

Do not read the earlier fusion tables or invoke the scoring/fusion routines.
For each photograph, determine its assignment at 640 once and leave it fixed
when changing labels, including when the new class score is very low.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def assign(iou, confidence):
    valid = np.flatnonzero(confidence >= 0.25)
    z = iou[:, valid].astype(float)
    # A valid extra pair outweighs the sum of all possible differences in IoU.
    reward = np.where(z >= 0.5, len(z) + 1 + z, 0.0)
    rows, cols = linear_sum_assignment(-reward)
    indices = np.full(len(z), -1, dtype=int)
    ok = z[rows, cols] >= 0.5
    indices[rows[ok]] = valid[cols[ok]]
    return indices


def select(labels, pick):
    result = np.full(len(pick), 21, dtype=int)
    hit = pick >= 0
    result[hit] = labels[pick[hit]]
    return result


def verify(d, study, split, short):
    # Import the measured box permutation only. Rebuild both sets of labels.
    metadata = pd.read_csv(study / "results" / split / "objects.csv")
    tab = pd.read_csv(study / "results/choice/objects.csv")
    tab = tab[tab.split == short].reset_index(drop=True)
    pieces = []
    offset = 0
    with ExitStack() as stack:

        def load(path):
            return stack.enter_context(np.load(path, allow_pickle=False))

        low = load(d / split / "rows.npz")
        high = load(study / "inputs" / split / "rows.npz")
        seeds = [load(d / split / f"roi{k}.npz") for k in range(3)]
        prob = [z["probs"] for z in seeds]
        keys = [z["keys"] for z in seeds]
        lengths = [z["lengths"] for z in seeds]
        for i, (key, t) in enumerate(metadata.groupby("image", sort=False)):
            t = t.sort_values("order640")
            base = f"{i}_"
            perm = t.order1280.to_numpy(int)
            y = t.class_id.to_numpy()
            np.testing.assert_array_equal(t.order640, np.arange(len(t)))
            np.testing.assert_array_equal(y, low[base + "gt"])
            np.testing.assert_array_equal(y, high[base + "gt"][perm])
            if not str(low[base + "key"]) == str(high[base + "key"]) == key:
                raise ValueError("Photo mismatch")
            out = t[["image", "gt_index", "order640", "class_id"]].copy()
            conf = low[base + "conf"]
            eligible = np.flatnonzero(conf >= 0.05)
            n = len(eligible)
            lo = assign(low[base + "box"], conf)
            hi = assign(high[base + "box"][perm], high[base + "conf"])
            out["YOLO640"] = select(low[base + "cls"], lo)
            out["YOLO1280"] = select(high[base + "cls"], hi)
            rank = np.searchsorted(eligible, lo)
            rank[lo < 0] = -1
            np.testing.assert_array_equal(eligible[rank[lo >= 0]], lo[lo >= 0])
            vectors = low[base + "s1"]
            if vectors.shape != (n, 21):
                raise ValueError("Wrong proposal count")
            for k in range(3):
                if keys[k][i] != key or lengths[k][i] != n:
                    raise ValueError("ROI order mismatch")
                p = prob[k][offset : offset + n]
                out[f"ROI_FIX_s{k}"] = select(p.argmax(1), rank)
                out[f"MIX_FIX_s{k}"] = select(
                    (0.45 * vectors + 0.55 * p).argmax(1), rank
                )
            offset += n
            pieces.append(out)
        if any(len(p) != offset for p in prob):
            raise ValueError("Unused candidates")
    rebuilt = pd.concat(pieces, ignore_index=True)
    rebuilt = rebuilt[rebuilt.class_id < 18].reset_index(drop=True)
    pd.testing.assert_frame_equal(rebuilt, tab[rebuilt.columns], check_dtype=False)
    y = rebuilt.class_id
    a = (y == rebuilt.YOLO640) | (y == rebuilt.YOLO1280)
    b = (rebuilt.YOLO640 < 21) & (rebuilt.YOLO1280 < 21)
    np.testing.assert_array_equal(a, tab.either)
    np.testing.assert_array_equal(b, tab.both_found)
    print(
        short,
        "checked",
        len(rebuilt),
        "GTs,",
        offset,
        "ROI candidates per seed, 2 direct and 6 fixed-score label columns",
    )
    for name, mask in [("all", y >= 0), ("common", b)]:
        counts = [int(((y == rebuilt[f"ROI_FIX_s{k}"]) & mask).sum()) for k in range(3)]
        print(
            short,
            name,
            "n",
            int(mask.sum()),
            "either",
            int((a & mask).sum()),
            "ROI_FIX",
            counts,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("study", type=Path)
    args = p.parse_args()
    for part, short in [("bc_iso", "BC"), ("group_a", "A")]:
        verify(args.archive / "inputs", args.study, part, short)
