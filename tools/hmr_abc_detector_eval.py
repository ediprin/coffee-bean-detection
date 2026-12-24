"""Hold YOLO candidates fixed when testing new classification heads on A."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_abc_audit import checked_file, required
from hmr_abc_eval import GZIP, heads_for
from hmr_abc_features import VIEWS
from hmr_abc_fit import SEEDS, configure, dataset, load_views
from hmr_abc_proposals import load, source
from hmr_cross_group_eval import decisions, given_original_scores, read_roi
from hmr_geom_eval import load_split
from hmr_res1280_eval import metrics
from hmr_score import fuse

HISTORICAL = [
    "4a792b6bc9f2a8ff33b1bbb3fe23279294c0637c022e0c71f89e4628d43e958f",
    "6aaf3bc8fb3db1fa3c0066d953d42491be468b55f4ae940c00d26af15f646ef7",
    "1534cf40d372236c2d1d55c25b7772cb168fd28b2e5e2a879d83b244c8193aed",
]


def policies(rows, p):
    n = [len(r["s1"]) for r in rows]
    required(
        p.shape == (sum(n), 21) and np.isfinite(p).all() and (p >= 0).all(),
        "Invalid probabilities",
    )
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    slices = np.split(p, np.cumsum(n)[:-1])
    roi = list(fuse(rows, slices, 1.0))
    yield "LABEL", given_original_scores(rows, roi)
    yield "ROI", roi
    yield "MIX", list(fuse(rows, slices, 0.55))


def measure(rows, outputs, fold, detector_seed, ids=None):
    baseline = decisions(rows)
    y = np.concatenate([r["gt"] for r in rows])
    keep = y < 18
    base_ok = (y == baseline) & keep
    detail = pd.DataFrame(
        {
            "image": np.repeat(
                [str(r["key"]) for r in rows], [len(r["gt"]) for r in rows]
            ),
            "index_in_detector_gt": np.concatenate(
                [np.arange(len(r["gt"])) for r in rows]
            ),
            "y": y,
            "YOLO": baseline,
        }
    )
    if ids is not None:
        detail["object_id"] = ids
    values, per = [], []

    def add(mode, seed, policy, current):
        key = {
            "fold": fold,
            "detector_seed": detector_seed,
            "mode": mode,
            "seed": seed,
            "policy": policy,
        }
        pred = decisions(current)
        m, c, _, by_cls = metrics(current)
        correct = (pred == y) & keep
        required(
            m["correct"] == sum(correct) and m["total"] == sum(keep), "Metric mismatch"
        )
        if policy == "LABEL":
            np.testing.assert_array_equal(pred == 21, baseline == 21)
            np.testing.assert_array_equal(
                [m["found"], m["unmatched"]],
                [values[0]["found"], values[0]["unmatched"]],
            )
        m["gain"] = sum(correct & ~base_ok)
        m["damage"] = sum(base_ok & ~correct)
        m["net"] = int(m["gain"] - m["damage"])
        m["additional18"] = int(c[21, :18].sum())
        m["macro21"] = by_cls.f1.mean()
        values.append({**key, **m})
        per.append(by_cls.assign(**key))
        if policy != "YOLO":
            detail[f"{mode}_{policy}_s{seed}"] = pred
        print(
            mode,
            seed,
            policy,
            m["correct"],
            round(m["macro_f1"], 6),
            round(m["mask18"], 6),
            flush=True,
        )

    add("YOLO", -1, "YOLO", rows)
    for (mode, seed), prob in outputs:
        for policy, current in policies(rows, prob):
            add(mode, seed, policy, current)
    return pd.DataFrame(values), pd.concat(per, ignore_index=True), detail


def write_tables(frames, folder, historical=False):
    values, per, detail = frames
    means = (
        values.groupby(["fold", "detector_seed", "mode", "policy"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["seed"])
    )
    if historical:
        for k, expected in {
            "YOLO": (381, 0.3006672278318836, 0.17952659268066057),
            "MIX": (660, 0.55762420632899, 0.4269773837674282),
            "ROI": (727, 0.6127195048229997, 0.46113267042130196),
        }.items():
            row = means[means.policy.eq(k) & means["mode"].isin(["YOLO", "ROI_V2"])]
            np.testing.assert_allclose(
                row[["correct", "macro_f1", "mask18"]].to_numpy().squeeze(),
                expected,
                atol=1e-9,
                rtol=0,
            )
    folder.mkdir(parents=True, exist_ok=False)
    for name, frame in [("metrics", values), ("means", means)]:
        frame.to_csv(folder / (name + ".csv"), index=False, float_format="%.12g")
    for name, frame in [("classes", per), ("predictions", detail)]:
        frame.to_csv(
            folder / (name + ".csv.gz"),
            index=False,
            compression=GZIP,
            float_format="%.12g",
        )


def infer_a(abc, d, out, reference_only):
    h = source(d)
    split = load_split(d, "group_a")
    rows = split["rows"]
    t = dataset(abc / "audit")
    a = t[t.group == "A"].reset_index(names="object_id")
    fields = ["image", "gt_index", "class_id", "variation"]
    linked = split["df"][fields].merge(
        a[fields + ["object_id"]], on=fields, validate="one_to_one", how="left"
    )
    required(
        len(linked) == len(a) == 1352 and not linked.object_id.isna().any(),
        "Wrong Fold A rows",
    )
    archived = {}
    for seed in SEEDS:
        checked_file(d / "group_a" / f"roi{seed}.npz", HISTORICAL[seed])
        p, sig = read_roi(d / "group_a", rows, seed)
        required(sig == h, "Inconsistent ROI source")
        archived["ROI_V2", seed] = p
    if not reference_only:
        x = load_views(abc / "audit", abc / "features", t, ["B", "C"])
        heads = heads_for(t, x, abc / "fit", "A")
        z = load(d, abc / "proposals")
        for mode in VIEWS:
            for seed in SEEDS:
                w, b = heads["official", mode, seed]
                archived[mode, seed] = torch.from_numpy(z @ w.T + b).softmax(1).numpy()
    frame = measure(rows, archived.items(), "A", 0, linked.object_id.to_numpy())
    write_tables(frame, out, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("abc", "reference_inputs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reference-only", action="store_true")
    a = p.parse_args()
    configure()
    infer_a(a.abc, a.reference_inputs, a.out, a.reference_only)
