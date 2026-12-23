"""Factorial controls for the previous frozen ConvNeXt study. Fixed ridge scaling."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_convnext_models import SEEDS, SPLITS, fit_mlp, fit_ridge, load_inputs, standard
from hmr_isolate_resolution import digest

CORE = (
    "S",
    "SG",
    "SL",
    "SGL",
    "G",
    "L",
    "GL",
    "SG37",
    "SGI",
    "SGU",
    "S_shape",
    "S_color",
    "SL_shape",
    "SL_color",
)
LOW = tuple(
    "res_" + "".join(x)
    for x in itertools.product("hl", repeat=3)
    if x != ("h", "h", "h")
) + ("S640",)
NEURAL = ("S", "SG", "SL", "SGL")
N_SHUFFLE = 30


def feature_sets(col):
    g = np.asarray(col.str.startswith("g_"))
    i = np.asarray(col.str.startswith("i_"))
    shape = np.asarray(
        col.str.startswith(
            (
                "g_rel",
                "g_area",
                "g_extent",
                "g_aspect",
                "g_solidity",
                "g_circ",
                "g_depth",
            )
        )
    )
    assert len(col) == 89 and g.sum() == 37 and shape.sum() == 10 and i.sum() == 17
    assert np.all(g | i | col.str.startswith("d_"))
    return {
        "S": np.zeros(89, bool),
        "SG": g,
        "SL": ~g,
        "SGL": np.ones(89, bool),
        "G": g,
        "L": ~g,
        "GL": np.ones(89, bool),
        "SG37": g,
        "SGI": g | i,
        "S_shape": shape,
        "S_color": g & ~shape,
        "SL_shape": shape | ~g,
        "SL_color": ~shape,
    }


def read_data(root, low, phase):
    d, o = root / "inputs", root / "results"
    data, tab, folds = load_inputs(d, o)
    col = pd.read_csv(d / "B.csv.gz", nrows=0).columns
    masks = feature_sets(col)
    if phase == "resolution":
        meta = json.loads((low / "resolution.json").read_text())
        sem = []
        hand = []
        for k in "BCP":
            z = np.load(low / f"{k}640.npy", allow_pickle=False)
            assert digest(z) == meta[k]["embedding"]
            df = pd.read_csv(low / f"{k}640.csv.gz")
            assert df.columns.equals(col) and z.shape == (len(df), 768)
            sem.append(z)
            hand.append(df.to_numpy(dtype=np.float32))
        data["sem640"] = np.concatenate(sem)
        data["hand640"] = np.concatenate(hand)
        np.testing.assert_allclose(
            data["S_GID"][:, :4], data["hand640"][:, :4], atol=1e-6
        )
    return data, tab, folds, masks


def fit(data, tab, masks, src, dst, phase, seed=0, shuffle_key=0):
    assert not np.intersect1d(src, dst).size
    y = tab.class_id.to_numpy()[src]
    count = np.bincount(y, minlength=21)
    assert np.all(count > 0)
    weight = len(src) / (21 * count)
    s = standard(data["sem"], src, dst)[:2]
    h = standard(data["S_GID"], src, dst)[:2]
    g = masks["SG"]
    result = {}

    def ridge(name, se, aux, arm="S_GID"):
        z = fit_ridge(se, aux, y, weight, arm)
        assert np.isfinite(z).all()
        result[name] = z.argmax(1).astype(np.int16)

    if phase == "resolution":
        ls = standard(data["sem640"], src, dst)[:2]
        lh = standard(data["hand640"], src, dst)[:2]
        for key in LOW:
            if key == "S640":
                ridge(key, ls, h, "S")
                continue
            a, b, c = key.split("_")[1]
            gh = h if b == "h" else lh
            ll = h if c == "h" else lh
            aux = tuple(np.where(g, u, v) for u, v in zip(gh, ll, strict=True))
            ridge(key, s if a == "h" else ls, aux)
    elif phase == "shuffle":
        for rep in range(N_SHUFFLE):
            rng = np.random.default_rng([261223, shuffle_key, rep])
            aux = []
            # Permute only within training or one held-out type. Never mix GT and proposals.
            for arr, idx in zip(h, [src, dst], strict=True):
                v = arr.copy()
                for flag in [False, True]:
                    j = np.flatnonzero((idx >= len(tab)) == flag)
                    if len(j):
                        v[np.ix_(j, ~g)] = arr[np.ix_(rng.permutation(j), ~g)]
                aux.append(v)
            ridge(f"perm{rep:02d}", s, aux)
    else:
        for k in CORE if phase == "core" else NEURAL:
            aux = (
                standard(data["S_U"], src, dst)[:2]
                if k == "SGU"
                else tuple(a * masks[k] for a in h)
            )
            if phase == "mlp":
                logits, _ = fit_mlp(s, aux, y, weight, seed)
                result[k] = logits.argmax(1).astype(np.int16)
            else:
                arm = (
                    "GID"
                    if k in ("G", "L", "GL")
                    else ("S_G" if k == "SG37" else "S_GID")
                )
                ridge(k, s, aux, arm)
    return result


def run(root, low, out, phase):
    assert phase in ["core", "resolution", "mlp", "shuffle"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, tab, folds, masks = read_data(root, low, phase)
    out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS if phase == "mlp" else (0,):
        predictions = {}
        for j, direction in enumerate(("BC", "CB")):
            src = np.flatnonzero(tab.group == direction[0])
            dst = np.flatnonzero(tab.group == direction[1])
            assert not set(tab.image[src]) & set(tab.image[dst])
            if direction == "BC":
                dst = np.r_[dst, np.arange(len(tab), len(data["sem"]))]
            result = fit(data, tab, masks, src, dst, phase, seed, j)
            with np.load(root / "results" / f"transfer_{direction}_{seed}.npz") as prev:
                np.testing.assert_array_equal(prev["idx"], dst)
                verify = {"S": "S", "SGL": "S_GID", "SG37": "S_G", "GL": "GID"}
                if phase == "mlp":
                    verify["SG"] = "S_G"
                for a, b in verify.items():
                    if a in result:
                        np.testing.assert_array_equal(
                            result[a],
                            prev[("mlp" if phase == "mlp" else "ridge") + "__" + b],
                        )
            for arm, p in result.items():
                predictions["gt_" + direction + "__" + arm] = p[dst < len(tab)]
                if direction == "BC":
                    predictions["det_BC__" + arm] = p[dst >= len(tab)]
            print(phase, seed, direction, flush=True)
        np.savez_compressed(out / f"{phase}_{seed}.npz", **predictions)
        if phase == "shuffle":
            continue
        for sid in SPLITS:
            cv = {}
            fold = folds[f"blocked_{sid}"].to_numpy()
            for k in range(3):
                src = np.flatnonzero(fold != k)
                dst = np.flatnonzero(fold == k)
                result = fit(data, tab, masks, src, dst, phase, seed)
                for arm, p in result.items():
                    cv.setdefault(arm, np.full(len(tab), -1, np.int16))[dst] = p
            with np.load(root / "results" / f"cv_blocked_{sid}_{seed}.npz") as prev:
                for a, b in verify.items():
                    if a in cv:
                        np.testing.assert_array_equal(
                            cv[a],
                            prev[("mlp" if phase == "mlp" else "ridge") + "__" + b],
                        )
            for arm, p in cv.items():
                assert np.all((p >= 0) & (p < 21))
                predictions[f"cv{sid}__" + arm] = p
            print(phase, seed, sid, flush=True)
        np.savez_compressed(out / f"{phase}_{seed}.npz", **predictions)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4])
