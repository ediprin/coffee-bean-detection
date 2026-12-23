"""Shared Fold A readouts, calibrated from grouped out-of-fold training logits."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_convnext_extract import EXPECTED
from hmr_convnext_models import fit_ridge, standard
from hmr_convnext_predict import predict_arrays
from hmr_integrate_capture import HASHES
from hmr_isolate_fit import feature_sets
from hmr_local_cv import shared_blocks, splits
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

ARMS = {"S": "S", "SC": "S_color", "SL": "SL", "SCL": "SL_color", "SGL": "SGL"}
VIEWS = {"raw": "raw", "masked": "orig"}


def members(d):
    frame = pd.read_csv(d / "membership.csv")
    assert not frame.duplicated(["image", "gt"]).any()
    assert np.array_equal(shared_blocks(frame), frame.block)
    train = frame[frame.fold_a_role == "train"].reset_index(drop=True)
    val = frame[frame.fold_a_role == "val"].merge(
        pd.read_csv(d / "order.csv"), on=["image", "class_id", "gt"], validate="1:1"
    )
    assert (
        len(train) == 2130 and len(val) == 376 and not set(train.image) & set(val.image)
    )
    assert (
        val.filter(like="error_").max().max() < 0.001
        and val.filter(like="next_").min().min() > 0.01
    )
    val["shared"] = val.cluster90.isin(train.cluster90)
    val = val.sort_values(["image", "order"]).reset_index(drop=True)
    assert (val.groupby("image").cumcount() == val.order).all()
    return train, val


def load(d, name):
    with np.load(d / (name + ".npz"), allow_pickle=False) as z:
        assert str(z["encoder"]) == EXPECTED
        s, a, c = z["sem"], z["aux"], z["cols"]
        assert (
            s.shape == (len(a), 768)
            and a.shape[1] == len(c) == 89
            and np.isfinite(s).all()
            and np.isfinite(a).all()
        )
        return s, a, pd.Index(c)


def loss(z, y, t):
    x = z / t
    return np.mean(logsumexp(x, axis=1) - x[np.arange(len(x)), y])


def temperature(z, y):
    assert np.isfinite(z).all()
    res = minimize_scalar(
        lambda q: loss(z, y, np.exp(q)), bounds=(-6, 3), method="bounded"
    )
    assert res.success
    return np.exp(res.x)


def ridge(x, y, src, dst, flag, export=None):
    assert not np.intersect1d(src, dst).size
    target = y[src]
    n = np.bincount(target, minlength=21)
    assert (n > 0).all()
    st = standard(x[0], src, dst)
    ax = standard(x[1], src, dst)
    aux = (ax[0] * flag, ax[1] * flag, *ax[2:])
    out = fit_ridge(st, aux, target, len(src) / (21 * n), "S_GID", export)
    if export is not None:
        with np.load(export, allow_pickle=False) as p:
            assert not np.any(p["beta"][768:][~flag])
            np.testing.assert_array_equal(
                predict_arrays(p, x[0][dst], x[1][dst]), out.argmax(1)
            )
    return out


def fit(d, out):
    dest = out / "heads"
    dest.mkdir(exist_ok=True, parents=True)
    tr, val = members(d)
    y = tr.class_id.to_numpy()
    report = []
    splits_used = []
    scores = {}
    for study, ids in [
        ("full", np.arange(len(y))),
        ("purged", np.flatnonzero(~tr.block.isin(val.block))),
    ]:
        if study == "purged":
            assert len(ids) == 1061 and not set(tr.block.iloc[ids]) & set(val.block)
        # Separate folds computed on training membership only, stratified by class and source.
        sub = tr.iloc[ids].reset_index(drop=True)
        fold = splits(sub, "block")
        assert sub.assign(fold=fold).groupby("block").fold.nunique().max() == 1
        splits_used.append(pd.DataFrame({"study": study, "row": ids, "fold": fold}))
        for view, key in VIEWS.items():
            s, a, col = load(d, "train_" + key)
            assert len(s) == len(y)
            masks = feature_sets(col)
            v = [load(d, k + "_" + key) for k in HASHES]
            assert all(c.equals(col) for _, _, c in v)
            x = (
                np.concatenate([s] + [item[0] for item in v]),
                np.concatenate([a] + [item[1] for item in v]),
            )
            offset = np.cumsum([len(q[0]) for q in v])[:-1]
            dst = np.arange(len(y), len(x[0]))
            for arm, tag in ARMS.items():
                if study == "purged" and arm not in ["S", "SC", "SCL"]:
                    continue
                flag = masks[tag]
                oof = np.full((len(ids), 21), np.nan)
                for f in range(3):
                    oof[fold == f] = ridge(x, y, ids[fold != f], ids[fold == f], flag)
                t = temperature(oof, y[ids])
                name = f"{study}_{view}_{arm}"
                path = (
                    dest / (name + ".npz") if arm == "SCL" and study == "full" else None
                )
                z = ridge(x, y, ids, dst, flag, path)
                if path is not None:
                    names = json.loads((d / "rgb.json").read_text())["names"]
                    meta = {
                        "classes": [names[str(j)] for j in range(21)],
                        "features": col.to_list(),
                        "active_aux": col[flag].to_list(),
                        "encoder_sha256": EXPECTED,
                        "temperature": t,
                        "train_n": len(ids),
                        "training_group": "Fold A train B+C",
                        "view": view,
                        "features_n": [768, 79],
                        "storage_n": [768, 89],
                        "output": "21 ridge scores. Fixed uses argmax. lin55 uses softmax(scores / temperature).",
                    }
                    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
                for k, subz in zip(HASHES, np.split(z, offset), strict=True):
                    scores[k + "_" + name] = subz
                report.append(
                    {
                        "study": study,
                        "view": view,
                        "arm": arm,
                        "n": len(ids),
                        "nphotos": sub.image.nunique(),
                        "nblocks": sub.block.nunique(),
                        "nfeatures": 768 + flag.sum(),
                        "temperature": t,
                        "oof_nll": loss(oof, y[ids], t),
                        "oof_correct": int((oof.argmax(1) == y[ids]).sum()),
                    }
                )
                print(name, round(t, 5), flush=True)
    pd.concat(splits_used).to_csv(out / "folds.csv", index=False)
    pd.DataFrame(report).to_csv(out / "calibration.csv", index=False)
    np.savez_compressed(out / "logits.npz", **scores)


if __name__ == "__main__":
    fit(*map(Path, sys.argv[1:]))
