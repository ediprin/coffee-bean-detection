"""Out-of-fold and matched proposal evaluation. All predictions kept for audit."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_convnext_models import ARMS, SEEDS, SPLITS
from hmr_local_stats import cm_for, counts, paired


def read_predictions(out, tag, seed):
    # Ridge is deterministic except for the independently shuffled angles.
    with np.load(out / f"{tag}_{seed}.npz") as rec:
        pred = dict(rec)
    if seed:
        with np.load(out / f"{tag}_0.npz") as z:
            for key in z.files:
                if key.startswith("ridge__") and key not in pred:
                    pred[key] = z[key]
    return pred


def metrics(y, p, ref):
    return {**counts(cm_for(y, p)), **paired(y, p, ref)}


def cv(d, o):
    tab = pd.read_csv(d / "patterns.csv")
    y = tab.class_id.to_numpy()
    out = []
    for mode in ["blocked", "photo"]:
        for s in SPLITS:
            for seed in SEEDS:
                data = read_predictions(o, f"cv_{mode}_{s}", seed)
                for head in ["mlp", "ridge"]:
                    ref = data[head + "__S_GI"]
                    for arm in ARMS:
                        p = data[head + "__" + arm]
                        assert p.shape == y.shape and p.min() >= 0 and p.max() < 21
                        for group in ["BC", "B", "C"]:
                            ix = tab.group.isin(list(group)).to_numpy()
                            out.append(
                                dict(
                                    design=mode,
                                    split=s,
                                    seed=seed,
                                    head=head,
                                    arm=arm,
                                    group=group,
                                    **metrics(y[ix], p[ix], ref[ix]),
                                )
                            )
    z = pd.DataFrame(out)
    z.to_csv(o / "cv_runs.csv", index=False)
    a = (
        z.drop(columns="seed")
        .groupby(["design", "split", "head", "arm", "group"])
        .mean()
        .reset_index()
    )
    a.to_csv(o / "cv_splits.csv", index=False)
    a.drop(columns="split").groupby(
        ["design", "head", "arm", "group"]
    ).mean().reset_index().to_csv(o / "cv_summary.csv", index=False)


def detection_rows(d, task, seed):
    from hmr_local_detector import load_frozen

    orig, inds = load_frozen(d, seed)
    if task == "fixed":
        with np.load(d / "frozen.npz") as z:
            pos = np.cumsum(z["conf_length"])[:-1]
            conf = np.split(z["conf"], pos)
        cls = np.split(np.load(d / "native_cls.npy"), pos)
        for r, c, s in zip(orig, cls, conf, strict=True):
            r.update(cls=c, conf=s)
    return orig, inds


def replace_labels(rows, inds, labels):
    out = []
    j = 0
    for row, idx in zip(rows, inds, strict=True):
        new = row["cls"].copy()
        n = int(idx.sum())
        new[idx] = labels[j : j + n]
        out.append(dict(row, cls=new))
        j += n
    assert j == len(labels)
    return out


def transfer(d, o):
    from hmr_local_study import aligned_new
    from hmr_score import scores

    tab = pd.read_csv(d / "patterns.csv")
    pairs = {
        t: pd.read_csv(d / f"{key}_BC_pred.csv.gz")
        for t, key in [("fixed", "fixed"), ("lin55", "det")]
    }
    order = pd.read_csv(d / "base_proposals.csv")
    keys = pd.read_csv(d / "assignment.csv").image.drop_duplicates().tolist()
    out = []
    ap_out = []
    confusions = {}
    all_paired = []
    for direction in ("BC", "CB"):
        idx = np.flatnonzero(tab.group == direction[1])
        gt = tab.iloc[idx][["id", "image", "class_id", "gt"]].copy()
        truth = gt.class_id.to_numpy()
        for seed in SEEDS:
            vectors = read_predictions(o, "transfer_" + direction, seed)
            np.testing.assert_array_equal(vectors["idx"][: len(idx)], idx)
            part = gt.copy()
            part["seed"] = seed
            part["task"] = "gt_" + direction
            part["roi"] = np.arange(len(idx))
            for head in ("mlp", "ridge"):
                ref = vectors[head + "__S_GI"][: len(idx)]
                for arm in ARMS:
                    tag = head + "__" + arm
                    p = vectors[tag][: len(idx)]
                    part[tag] = p
                    out.append(
                        dict(
                            task="gt_" + direction,
                            head=head,
                            arm=arm,
                            seed=seed,
                            **metrics(truth, p, ref),
                        )
                    )
                    confusions[f"gt_{direction}_{tag}_{seed}"] = cm_for(truth, p)
            all_paired.append(part)
            if direction != "BC":
                continue
            np.testing.assert_array_equal(
                vectors["idx"][len(idx) :], np.arange(len(tab), len(tab) + len(order))
            )
            for task, pair in pairs.items():
                orig, valid = detection_rows(d, task, seed)
                np.testing.assert_array_equal(
                    order.image, np.repeat(keys, [m.sum() for m in valid])
                )
                np.testing.assert_array_equal(
                    order.proposal, np.concatenate([np.flatnonzero(m) for m in valid])
                )
                part = pair[pair.seed == seed][
                    ["id", "image", "class_id", "gt", "seed", "roi"]
                ].copy()
                part["task"] = task
                y = part.class_id.to_numpy()
                roi = part.roi.to_numpy()
                assert np.all(roi < len(order))
                existing = roi >= 0
                assert np.unique(roi[existing]).size == existing.sum()
                np.testing.assert_array_equal(
                    part.image.to_numpy()[existing],
                    order.image.to_numpy()[roi[existing]],
                )
                for head in ["mlp", "ridge"]:
                    ref = aligned_new(
                        np.full(len(y), 21), roi, vectors[head + "__S_GI"][len(idx) :]
                    )
                    for arm in ARMS:
                        tag = head + "__" + arm
                        proposed = vectors[tag][len(idx) :]
                        p = aligned_new(np.full(len(y), 21), roi, proposed)
                        part[tag] = p
                        rows = replace_labels(orig, valid, proposed)
                        st, cm, _, ap = scores(rows)
                        np.testing.assert_array_equal(cm, cm_for(y, p))
                        summary = metrics(y, p, ref)
                        np.testing.assert_allclose(summary["macro18"], st["macro_f1"])
                        out.append(
                            dict(
                                task=task,
                                head=head,
                                arm=arm,
                                seed=seed,
                                mask18=st["mask18"],
                                mask21=st["mask21"],
                                **summary,
                            )
                        )
                        ap_out.append(
                            dict(
                                task=task,
                                head=head,
                                arm=arm,
                                seed=seed,
                                **{f"ap{i}": v for i, v in enumerate(ap)},
                            )
                        )
                        confusions[f"{task}_{tag}_{seed}"] = cm
                all_paired.append(part)
                print(direction, seed, task, flush=True)
    pd.concat(all_paired).to_csv(o / "object_predictions.csv.gz", index=False)
    pd.DataFrame(ap_out).to_csv(o / "ap.csv", index=False)
    z = pd.DataFrame(out)
    z.to_csv(o / "transfer_runs.csv", index=False)
    z.drop(columns="seed").groupby(["task", "head", "arm"]).mean().reset_index().to_csv(
        o / "transfer_summary.csv", index=False
    )
    np.savez_compressed(o / "cm.npz", **confusions)


if __name__ == "__main__":
    step = sys.argv[3]
    if step in ("cv", "all"):
        cv(Path(sys.argv[1]), Path(sys.argv[2]))
    if step in ("transfer", "all"):
        transfer(Path(sys.argv[1]), Path(sys.argv[2]))
