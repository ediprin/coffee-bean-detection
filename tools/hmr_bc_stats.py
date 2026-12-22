"""Image-paired descriptive uncertainty. Training seeds are not extra images."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def metric(stats):
    tp, pred, gt = stats[:, 0], stats[:, 1], stats[:, 2]
    den = pred + gt
    f = np.divide(
        2 * tp, den, out=np.full_like(den, np.nan, dtype=float), where=den > 0
    )
    return np.stack(
        [
            np.nanmean(f, axis=1),
            np.nanmean(f[:, :3], axis=1),
            tp.sum(1) / gt.sum(1),
            tp[:, :3].sum(1) / gt[:, :3].sum(1),
        ],
        axis=1,
    )


def paired(d, comparisons, out, seed=261219, reps=5000):
    keys = list(dict.fromkeys(v for pair in comparisons for v in pair))
    scores = {}
    images = None
    for key in keys:
        filenames = (
            [d / (key + ".npz")]
            if key == "top1"
            else [d / f"{key}_s{i}.npz" for i in range(3)]
        )
        all_values = []
        for filename in filenames:
            with np.load(filename) as data:
                a = data["stats"]
                if images is None:
                    images = data["images"]
                    truth = a[:, 2]
                    size = len(images)
                    weights = np.random.default_rng(seed).multinomial(
                        size, np.full(size, 1 / size), size=reps
                    )
                    weights = np.vstack([np.ones(size), weights])
                if not (
                    np.array_equal(data["images"], images)
                    and np.array_equal(a[:, 2], truth)
                ):
                    raise ValueError("Unpaired images or labels")
                v = (weights @ a.reshape(size, -1).astype(float)).reshape(-1, 3, 18)
                all_values.append(metric(v))
        scores[key] = np.array(all_values)
    for left, right in comparisons:
        diff = 100 * (scores[left] - scores[right])
        for i, measure in enumerate(
            ["macro_f1", "local_f1", "correct_rate", "local_rate"]
        ):
            pct = diff[:, :, i].mean(axis=0)
            out.append(
                [
                    left,
                    right,
                    measure,
                    pct[0],
                    *np.percentile(pct[1:], [2.5, 97.5]),
                    *diff[:, 0, i],
                ]
            )


def main(d):
    out = []
    pairs = [
        ("orig", "top1"),
        ("raw", "top1"),
        ("low", "top1"),
        ("lowraw", "top1"),
        ("orig", "low"),
        ("raw", "lowraw"),
        ("orig", "raw"),
        ("orig", "visual"),
        ("orig", "intrinsic"),
        ("fixed_orig", "top1"),
        ("fixed_raw", "top1"),
        ("orig", "fixed_orig"),
        ("raw", "fixed_raw"),
    ]
    paired(d, pairs, out)
    for group in ["BC", "CB"]:
        pairs = [
            ("orig_orig", "low_low"),
            ("raw_raw", "lowraw_lowraw"),
            ("orig_orig", "raw_raw"),
            ("orig_orig", "visual_orig"),
            ("orig_orig", "intrinsic_orig"),
            ("orig_orig", "orig_low"),
            ("raw_raw", "raw_lowraw"),
        ]
        paired(d, [(group + "_" + l, group + "_" + r) for l, r in pairs], out)
    t = pd.DataFrame(
        out,
        columns=[
            "arm",
            "reference",
            "metric",
            "delta_pp",
            "lo_pp",
            "hi_pp",
            "seed0",
            "seed1",
            "seed2",
        ],
    )
    t.to_csv(d / "paired.csv", index=False)
    print(
        t[t.metric == "macro_f1"]
        .round(2)
        .drop(columns=["metric"])
        .to_string(index=False)
    )
    classes = []
    for src in ["detector", "roi"]:
        for key in pd.read_csv(d / f"{src}.csv").tag:
            with np.load(d / f"{key}.npz") as z:
                cm = z["confusion"]
                assert cm.shape == (22, 22)
                for i in range(21):
                    a = cm[i].sum()
                    b = cm[:, i].sum()
                    tp = cm[i, i]
                    classes.append([src, key, i, a, b, tp, cm[i, 21], 2 * tp / (a + b)])
    pd.DataFrame(
        classes, columns=["task", "tag", "id", "gt", "pred", "correct", "missed", "f1"]
    ).to_csv(d / "classes.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
