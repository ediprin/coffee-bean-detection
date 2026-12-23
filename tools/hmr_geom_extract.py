"""Extract frozen coffee embeddings once per image, with exact source checks."""

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from auliya_group_a_oneshot_eval import ROI_V2_SHAS
from hmr_replay import _sha256

from coffee_detector.auliya_roi_classifier import (
    ROIFineGrainedClassifier,
    normalize_roi_batch,
)


def training(base, d):
    bc = base / "bc"
    full = pd.concat([pd.read_csv(bc / f"{g}.csv") for g in "BC"], ignore_index=True)
    member = pd.read_csv(d / "membership.csv")
    cols = ["group", "image", "gt", "class_id", "fold_a_role"]
    pd.testing.assert_frame_equal(member[cols], full[cols])
    df = full[full.fold_a_role == "train"].copy().reset_index(drop=True)
    assert len(df) == 2130 and df.image.nunique() == 676
    crops = []
    for g in "BC":
        ids = np.flatnonzero(full.loc[full.group == g, "fold_a_role"] == "train")
        crops.append(np.load(bc / f"{g}.npy", mmap_mode="r")[:, 0][ids])
    arr = np.concatenate(crops)
    with np.load(base / "integration/inputs/train_orig.npz") as f:
        digest = str(f["input_sha256"])
    assert hashlib.sha256(memoryview(arr)).hexdigest() == digest
    rel = df[[f"rel_{i}" for i in range(4)]].to_numpy("float32")
    df[cols + ["long_640"]].to_csv(d / "train.csv", index=False)
    return arr, rel, digest


def images(root, d, name):
    src = d / name
    with np.load(src / "roi0.npz") as z:
        keys = z["keys"]
        counts = z["lengths"]
        ref = str(z["crop_sha256"])
    crops = []
    geom = []
    sha = hashlib.sha256()
    with np.load(src / "rows.npz") as rows:
        for j, (k, n) in enumerate(zip(keys, counts, strict=True)):
            with np.load(root / f"cache_{name}" / f"{j:05}.npz") as f:
                assert str(f["key"]) == k == str(rows[f"{j}_key"])
                v = f["orig"]
                g = f["relative"]
                assert v.shape == (n, 224, 224, 3) and g.shape == (n, 4)
                np.testing.assert_array_equal(f["s1"], rows[f"{j}_s1"])
                sha.update(v.tobytes())
                sha.update(g.tobytes())
                crops.append(v)
                geom.append(g)
    assert sha.hexdigest() == ref
    return np.concatenate(crops), np.concatenate(geom), ref


@torch.inference_mode()
def run(root, d, order):
    torch.set_num_threads(int(os.getenv("FEATURE_THREADS", "4")))
    torch.set_num_interop_threads(1)
    for name in order:
        if name == "train":
            x, g, digest = training(root, d)
        else:
            x, g, digest = images(root / "cross", d, name)
        print(name, len(x), digest, flush=True)
        np.save(d / f"{name}_geom.npy", g)
        for seed, sha in ROI_V2_SHAS.items():
            ck = root / f"integration/roi{seed}.pt"
            if _sha256(ck) != sha:
                raise ValueError("checkpoint")
            s = torch.load(ck, map_location="cpu", weights_only=True)
            assert s["seed"] == seed and s["bg_alpha"] == 0.35
            model = ROIFineGrainedClassifier(pretrained=False).eval()
            model.load_state_dict(s["model"])
            state = {
                k: v.numpy()
                for k, v in s["model"].items()
                if not k.startswith("backbone.")
            }
            np.savez(d / f"readout_{seed}.npz", **state)
            path = d / f"{name}_s{seed}.npz"
            if path.exists():
                with np.load(path) as f:
                    assert str(f["ckpt"]) == sha and str(f["digest"]) == digest
                continue
            start = time.monotonic()
            vis = []
            det = []
            for j in range(0, len(x), 16):
                feat = model.backbone(normalize_roi_batch(x[j : j + 16], "cpu"))
                h = model.geom_mlp(torch.from_numpy(g[j : j + 16]))
                probs = model.head(torch.cat([feat, h], dim=1)).softmax(1)
                vis.append(feat.numpy())
                det.append(probs.numpy())
                if j % 256 == 0:
                    print(name, seed, j, round(time.monotonic() - start, 1), flush=True)
            a = np.concatenate(vis)
            raw = np.concatenate(det)
            assert a.shape == (len(x), 768) and np.isfinite(a).all()
            if name != "train":
                with np.load(d / name / f"roi{seed}.npz") as z:
                    assert (
                        str(z["checkpoint"]) == sha and str(z["crop_sha256"]) == digest
                    )
                    print("delta", np.max(abs(z["probs"] - raw)), flush=True)
                    np.testing.assert_allclose(raw, z["probs"], atol=3e-5, rtol=3e-5)
                    np.testing.assert_array_equal(raw.argmax(1), z["probs"].argmax(1))
            np.savez_compressed(path, vis=a, ckpt=sha, digest=digest)
            print(
                "saved",
                path.name,
                len(a),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        del x, g


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
