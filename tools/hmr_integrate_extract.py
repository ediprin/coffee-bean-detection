"""Make a compact, image-free replay of Fold A. No annotation used for test crops."""

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from hmr_convnext_extract import EXPECTED, initialize
from hmr_integrate_capture import HASHES
from hmr_score import cached


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def membership(bc, inp, dest):
    p = pd.read_csv(inp / "patterns.csv")
    f = pd.read_csv(inp / "cv5_membership.csv.gz")
    keys = ["id", "image", "class_id", "cluster90"]
    pd.testing.assert_frame_equal(p[keys], f[keys])
    df = pd.concat([pd.read_csv(bc / f"{g}.csv") for g in "BC"], ignore_index=True)
    keys = ["group", "image", "gt", "class_id"]
    pd.testing.assert_frame_equal(p[keys], df[keys])
    df["cluster90"] = p.cluster90
    df["block"] = f.block
    assert df.groupby("image").fold_a_role.nunique().max() == 1
    assert (
        df.groupby("image").block.nunique().max()
        == df.groupby("cluster90").block.nunique().max()
        == 1
    )
    tr = df.fold_a_role == "train"
    assert tr.sum() == 2130 and df[tr].image.nunique() == 676
    assert (~tr).sum() == 376 and df[~tr].image.nunique() == 119
    df[keys + ["fold_a_role", "cluster90", "block"]].to_csv(
        dest / "membership.csv", index=False
    )
    return df


@torch.inference_mode()
def run(root, targets):
    base = root / "integration"
    bc, inp, fus, dest = (
        root / "bc",
        root / "fusion_inputs",
        root / "fusion",
        base / "inputs",
    )
    dest.mkdir(parents=True, exist_ok=True)
    df = membership(bc, inp, dest)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model, w = initialize()
    from hmr_local_features import features

    mean = torch.tensor(w.transforms().mean).reshape(1, 3, 1, 1)
    std = torch.tensor(w.transforms().std).reshape(1, 3, 1, 1)

    def extract(name, crops, rel):
        start = time.monotonic()
        Z = []
        assert crops.shape == (len(rel), 224, 224, 3) and crops.dtype == np.uint8
        for i in range(0, len(crops), 16):
            x = (
                torch.from_numpy(crops[i : i + 16].copy()).permute(0, 3, 1, 2).float()
                / 255
            )
            Z.append(model((x - mean) / std).numpy())
            if i % 320 == 0:
                print(
                    name, i, len(crops), round(time.monotonic() - start, 1), flush=True
                )
        a = pd.DataFrame([features((v, g))[0] for v, g in zip(crops, rel, strict=True)])
        write(name, crops, np.concatenate(Z), a)

    def write(name, crops, z, a):
        assert z.shape == (len(crops), 768) and a.shape == (len(crops), 89)
        assert np.isfinite(z).all() and np.isfinite(a.values).all()
        np.savez_compressed(
            dest / f"{name}.npz",
            sem=z,
            aux=a.to_numpy("float32"),
            cols=np.array(a.columns, dtype=str),
            input_sha256=digest(crops),
            encoder=EXPECTED,
        )
        print("saved", name, len(z), flush=True)

    for k in targets:
        if k in ("train_raw", "train_orig", "reuse_raw"):
            rel = df.query('fold_a_role=="train"')[
                [f"rel_{j}" for j in range(4)]
            ].to_numpy("float32")
            raw = k != "train_orig"
            arrays = []
            emb = []
            aux = []
            for g in "BC":
                ix = np.flatnonzero(df.loc[df.group == g, "fold_a_role"] == "train")
                arr = np.load(bc / f"{g}.npy", mmap_mode="r")[:, 2 if raw else 0]
                arrays.append(arr[ix])
                if k == "reuse_raw":
                    meta = json.loads((fus / "encoder.json").read_text())
                    z = np.load(fus / f"{g}_embedding.npy")
                    assert (
                        meta["sha256"] == EXPECTED
                        and digest(arr) == meta[g]["input_sha256"]
                        and digest(z) == meta[g]["embedding_sha256"]
                    )
                    emb.append(z[ix])
                    aux.append(pd.read_csv(inp / f"{g}.csv.gz").iloc[ix])
            crops = np.concatenate(arrays)
            del arrays, arr
            if k == "reuse_raw":
                a = pd.concat(aux, ignore_index=True)
                for j in [0, 112, 1111, 2129]:
                    rebuilt = features((crops[j], rel[j]))[0]
                    np.testing.assert_allclose(
                        [rebuilt[q] for q in a.columns],
                        a.iloc[j].values,
                        atol=1e-5,
                        rtol=1e-5,
                    )
                write("train_raw", crops, np.concatenate(emb), a)
            else:
                extract(k, crops, rel)
            del crops
            continue
        index, paths, rows = cached(base / "cache" / k)
        assert (
            index["detector"] == HASHES[k]
            and index["policy"] == "NONE"
            and index["mask_ratio"] == 2
        )
        assert {str(r["key"]) for r in rows} == set(
            df[df.fold_a_role == "val"].image
        ) and len(rows) == 119
        for r in rows:
            valid = r["conf"] >= 0.05
            np.testing.assert_allclose(r["s1"].max(1), r["conf"][valid], atol=1e-5)
            np.testing.assert_array_equal(r["s1"].argmax(1), r["cls"][valid])
        (dest / f"{k}.json").write_text(json.dumps(index, indent=2))
        np.savez_compressed(
            dest / f"{k}_rows.npz",
            **{f"{i}_{f}": v for i, r in enumerate(rows) for f, v in r.items()},
        )
        for view in ["raw", "orig"]:
            x = []
            g = []
            for path in paths:
                with np.load(path, allow_pickle=False) as z:
                    x.append(z[view])
                    g.append(z["relative"])
            assert sum(map(len, x)) == sum(len(r["s1"]) for r in rows)
            extract(f"{k}_{view}", np.concatenate(x), np.concatenate(g))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:])
