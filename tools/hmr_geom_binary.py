"""One exploratory normal-vs-all head, trained on B+C labels only. No target tuning."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_cross_group_eval import decisions
from hmr_geom_eval import SPLITS, check_train, features, load_split, read_roi
from hmr_score import scores
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize


def unit(x):
    v = np.asarray(x, dtype=np.float64)
    if (
        v.ndim != 2
        or not np.isfinite(v).all()
        or (np.linalg.norm(v, axis=1) < 1e-10).any()
    ):
        raise ValueError("Expected a finite nonzero feature per object")
    return normalize(v, norm="l2")


def fit(x, y):
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        fit_intercept=True,
        solver="lbfgs",
        tol=1e-7,
        max_iter=1000,
        random_state=0,
    )
    model.fit(unit(x), y == 10)
    if model.n_iter_[0] >= 1000:
        raise RuntimeError("Binary head did not converge")
    return model


def decide(p, q):
    if (
        p.shape != (len(q), 21)
        or q.ndim != 1
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("Bad probability or ordering")
    if np.any((q < 0) | (q > 1)):
        raise ValueError("Bad probability")
    a = p.copy()
    a[:, 10] = -np.inf
    return np.where(q >= 0.5, 10, a.argmax(1))


def apply(rows, labels):
    start = 0
    pred = []
    for r in rows:
        ind = r["conf"] >= 0.05
        n = ind.sum()
        cls = r["cls"].copy()
        cls[ind] = labels[start : start + n]
        start += n
        pred.append(dict(r, cls=cls))
    if start != len(labels):
        raise ValueError("Unused proposals")
    return pred


def run(d, out, seeds):
    y = check_train(d).numpy()
    assert sum(y == 10) == 101 and len(y) == 2130
    for seed in seeds:
        model = fit(features(d, "train", seed).numpy(), y)
        matrices = {
            "coeff": model.coef_,
            "intercept": model.intercept_,
            "n_iter": model.n_iter_,
        }
        report = []
        cases = []
        for name in SPLITS:
            data = load_split(d, name)
            rows = data["rows"]
            df = data["df"]
            p, _ = read_roi(d / name, rows, seed)
            prob = model.predict_proba(unit(features(d, name, seed).numpy()))[:, 1]
            matrices[name + "_prob"] = prob
            gt = df.class_id.to_numpy()
            main = gt < 18
            tab = df[["image", "class_id"]].copy()
            tab["index"] = df.gt_index if name == "group_a" else df.order
            tab["split"] = name
            for arm, labels in [("ROI_FIX", p.argmax(1)), ("BINARY", decide(p, prob))]:
                adj = apply(rows, labels)
                m, cm, _, _ = scores(adj)
                pred = decisions(adj)
                np.testing.assert_array_equal(pred == 21, df.native.to_numpy() == 21)
                if arm == "ROI_FIX":
                    before = pred
                    base = cm
                    with np.load(out / "fusion_stats.npz") as z:
                        np.testing.assert_array_equal(
                            cm, z[f"{name}_ROI_FIX_s{seed}_cm"]
                        )
                assert cm[21].sum() == base[21].sum()
                matrices[name + "_" + arm] = cm
                tp = cm[10, 10]
                fp = cm[:, 10].sum() - tp
                f1 = 2 * tp / (cm[:, 10].sum() + cm[10].sum())
                report.append(
                    dict(
                        seed=seed,
                        split=name,
                        arm=arm,
                        normal_tp=tp,
                        normal_fp=fp,
                        normal_fn=cm[10].sum() - tp,
                        normal_gt=cm[10].sum(),
                        normal_f1=f1,
                        normal_missed=cm[10, 21],
                        defective_pred_normal=cm[:12, 10].sum() - tp,
                        normal_pred_defective=cm[10, :12].sum() - tp,
                        added=sum(main & (gt == pred) & (gt != before)),
                        lost=sum(main & (gt != pred) & (gt == before)),
                        **m,
                    )
                )
                tab[arm] = pred
            cases.append(tab)
        pd.DataFrame(report).to_csv(out / f"binary_s{seed}.csv", index=False)
        pd.concat(cases).to_csv(out / f"binary_s{seed}_objects.csv", index=False)
        np.savez_compressed(out / f"binary_s{seed}.npz", **matrices)
        print(
            "binary",
            seed,
            [
                (i["split"], i["arm"], i["correct"], i["normal_tp"], i["normal_fp"])
                for i in report
            ],
            flush=True,
        )


def summary(out):
    records = pd.concat(
        [pd.read_csv(out / f"binary_s{seed}.csv") for seed in range(3)],
        ignore_index=True,
    )
    assert len(records) == 12
    records.drop(columns="seed").groupby(["split", "arm"]).mean().to_csv(
        out / "binary_summary.csv"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(
        Path(sys.argv[1]), Path(sys.argv[2]), [int(s) for s in sys.argv[3:]] or range(3)
    )
