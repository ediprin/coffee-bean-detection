"""Extract 52 local contrasts from exactly the masked patches used for ROI v2."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
from hmr_geom_extract import images, training
from hmr_geom_model import TRAIN_HASH, check_train, geometry
from hmr_local_features import features

PARTS = ("train", "bc_iso", "group_a")


def get_images(root, d, name):
    if name != "train":
        return images(root / "cross", d, name)
    # training() reconstructs a train.csv. Compare it without editing the archive.
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copyfile(d / "membership.csv", tmp / "membership.csv")
        arr, g, digest = training(root, tmp)
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp / "train.csv"), pd.read_csv(d / "train.csv")
        )
        if digest != TRAIN_HASH:
            raise ValueError("Unexpected training crops")
        return arr, g, digest


def extract(root, d, name, out):
    dest = out / f"{name}.npz"
    if name not in PARTS or dest.exists():
        raise ValueError("Expected a fresh output and a known split")
    arr, g, digest = get_images(root, d, name)
    np.testing.assert_array_equal(g, geometry(d, name).numpy())
    if arr.shape != (len(g), 224, 224, 3) or arr.dtype != np.uint8:
        raise ValueError("Expected the exact uint8 RGB crops")
    vals = []
    for patch, rel in zip(arr, g, strict=True):
        v, _ = features((patch, rel))
        vals.append({k: q for k, q in v.items() if k.startswith(("i_", "d_"))})
    df = pd.DataFrame(vals)
    cols = sorted(df.columns, key=lambda k: (k.startswith("d_"), k))
    z = df[cols].to_numpy("float32")
    if (
        z.shape != (len(g), 52)
        or sum(c.startswith("i_") for c in cols) != 17
        or not np.isfinite(z).all()
    ):
        raise ValueError("Unexpected contrast features")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest, values=z, columns=np.asarray(cols), crop_sha256=digest, split=name
    )
    print(name, z.shape, digest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "reference", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    cv2.setNumThreads(1)
    check_train(a.reference)
    for split in PARTS:
        extract(a.cache, a.reference, split, a.out)
