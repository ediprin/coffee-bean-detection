"""Reproduce frozen ConvNeXt inputs for the previously captured Fold A candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
from hmr_abc_audit import SPLIT_SHA, _sha256, checked_file, required
from hmr_abc_features import EXPECTED, digest, encode, start
from hmr_geom_extract import images

SOURCE = {
    "group_a/rows.npz": "ec7b2421219f1a7d6eafbfc58f6afd39eb99e9ebf12964e670adbfdf2d1130e7",
    "group_a/meta.json": "f6e973fd779b6c8db78de90a339130d236548976d6363b306a3de46ca32c0559",
    "group_a/roi0.npz": "4a792b6bc9f2a8ff33b1bbb3fe23279294c0637c022e0c71f89e4628d43e958f",
    "reference/group_a_objects.csv": "cd675fcca10cefc63e2dac9b8570a91dd8294b7d5f7ba97cd43fb91d4edfa2e4",
    "group_a_geom.npy": "6b4414e19750221a407079021d12a02b40dd9b521250c9fe3cb4603952cce473",
    "split.csv": SPLIT_SHA,
}
SIZE = 1386
STEP = 480


def source(d):
    required(__debug__, "Reproduction checks require Python without -O")
    for name, h in SOURCE.items():
        checked_file(d / name, h)
    with np.load(d / "group_a" / "roi0.npz", allow_pickle=False) as z:
        required(
            len(z["keys"]) == 1351 and z["lengths"].sum() == SIZE, "Candidate count"
        )
        return str(z["crop_sha256"])


def load(d, out):
    ref = source(d)
    index = json.loads((out / "index.json").read_text())
    required(
        index["encoder"] == EXPECTED
        and index["source"] == SOURCE
        and index["crop_sha256"] == ref,
        "Candidate origin",
    )
    loaded = []
    for left in range(0, SIZE, STEP):
        right = min(SIZE, left + STEP)
        name = f"part_{left // STEP:02}.npz"
        checked_file(out / name, index["files"][name])
        with np.load(out / name, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"], np.arange(left, right))
            loaded.append(z["x"])
    a = np.concatenate(loaded)
    required(
        a.shape == (SIZE, 768)
        and a.dtype == np.float32
        and np.isfinite(a).all()
        and digest(a) == index["features"],
        "Invalid candidates",
    )
    return a


def extract(d, cache, out, threads):
    ref = source(d)
    x, geom, h = images(cache, d, "group_a")
    np.testing.assert_array_equal(geom, np.load(d / "group_a_geom.npy"))
    required(ref == h and len(x) == SIZE, "Unexpected crop signature")
    print("verified", x.shape, h, flush=True)
    net = start(threads)
    out.mkdir(exist_ok=False, parents=True)
    index = {
        "encoder": EXPECTED,
        "source": SOURCE,
        "crop_sha256": ref,
        "files": {},
        "threads": threads,
    }
    parts = []
    for left in range(0, SIZE, STEP):
        right = min(SIZE, left + STEP)
        features = encode(net, x[left:right])
        parts.append(features)
        dest = out / f"part_{left // STEP:02}.npz"
        np.savez_compressed(dest, x=features, ids=np.arange(left, right))
        index["files"][dest.name] = _sha256(dest)
        print("encoded", right, flush=True)
    index["features"] = digest(np.concatenate(parts))
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    load(d, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reference_inputs", "cache_root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    extract(a.reference_inputs, a.cache_root, a.out, a.threads)
