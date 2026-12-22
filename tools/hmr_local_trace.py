"""Recover all 16 rays at the exact peaks used in the original models."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from hmr_local_features import foreground, peaks


def extract(im):
    gray, m, dist, _ = foreground(im)
    trace = []
    top, all_p = peaks(gray, m, dist, trace)
    idx = np.full(5, -1, dtype=int)
    for j, p in enumerate(top):
        if p[2] > 0:
            hits = np.flatnonzero((all_p[:, :3] == p[:3]).all(1))
            assert len(hits) == 1
            idx[j] = hits[0]
    v = np.concatenate(trace) if trace else np.empty((0, 16), dtype=np.float32)
    return top, idx, all_p[:, 2].astype("uint8"), v


def run(b, d):
    cv2.setNumThreads(1)
    for name in "BCP":
        if name == "P":
            raw = []
            for path in sorted((b / "proposals").glob("*.npz")):
                with np.load(path) as z:
                    raw.append(z["raw"])
            images = np.concatenate(raw)
        else:
            images = np.load(b / f"{name}.npy", mmap_mode="r")[:, 2]
        with ThreadPoolExecutor(max_workers=3) as pool:
            top, idx, rays, values = zip(*pool.map(extract, images))
        np.testing.assert_array_equal(
            np.asarray(top).astype("float32"), np.load(d / f"{name}_peaks.npy")
        )
        lengths = np.array([len(x) for x in rays])
        ii = np.array(idx)
        jj = np.where(
            ii >= 0,
            ii
            + np.r_[
                0,
                lengths.cumsum()[:-1],
            ][:, None],
            -1,
        )
        np.savez_compressed(
            d / f"spokes_{name}.npz",
            index=jj,
            radius=np.concatenate(rays),
            values=np.concatenate(values),
            owner=np.repeat(np.arange(len(ii)), lengths),
        )
        print(name, len(ii), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
