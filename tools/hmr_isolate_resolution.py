"""Generate the low-resolution counterfactual using the same crops, detector, and encoder."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_bc_proposals import build
from hmr_convnext_extract import EXPECTED, crops, initialize


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view("uint8")).hexdigest()


@torch.inference_mode()
def run(bc, original, work, out):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(261223)
    d, previous = original / "inputs", original / "results"
    out.mkdir(parents=True, exist_ok=True)
    net, weights = initialize()
    tx = weights.transforms()
    mean, std = (torch.tensor(x)[None, :, None, None] for x in (tx.mean, tx.std))
    source = json.loads((previous / "encoder.json").read_text())
    log = {
        "encoder": EXPECTED,
        "interpolation": "linear, image long edge 640 and back before cropping, RGB 224",
        "torch": str(torch.__version__),
    }
    assert source["sha256"] == EXPECTED
    for k in "BCP":
        orig = crops(bc, d, k)
        assert digest(orig) == source[k]["input_sha256"]
        del orig
        x = (
            build(bc, full_size=True)
            if k == "P"
            else np.load(bc / f"{k}.npy", mmap_mode="r")[:, 3]
        )
        assert x.shape == (source[k]["n"], 224, 224, 3) and x.dtype == np.uint8
        f = pd.read_csv(work / f"{k}640.csv.gz")
        base = pd.read_csv(d / f"{k}.csv.gz")
        assert len(f) == len(x)
        cols = [f"g_rel{i}" for i in range(4)]
        np.testing.assert_allclose(f[cols], base[cols], atol=1e-6, rtol=0)
        assert f.columns.equals(base.columns)
        # Check branch alignment independently on a fixed subset of crops.
        from hmr_local_features import features

        for i in np.linspace(0, len(f) - 1, 32, dtype=int):
            test = features((x[i], f.iloc[i][cols].to_numpy()))[0]
            np.testing.assert_allclose(
                [test[c] for c in f.columns], f.iloc[i], rtol=1e-5, atol=1e-5
            )
        f.to_csv(out / f"{k}640.csv.gz", index=False)
        batch = []
        for a in range(0, len(x), 16):
            xx = (
                torch.from_numpy(x[a : a + 16].copy()).permute(0, 3, 1, 2).float() / 255
            )
            batch.append(net((xx - mean) / std).numpy())
            if a % 320 == 0:
                print(k, a, flush=True)
        z = np.concatenate(batch)
        assert z.shape == (len(x), 768) and np.isfinite(z).all()
        np.save(out / f"{k}640.npy", z)
        log[k] = {"n": len(x), "pixels": digest(x), "embedding": digest(z)}
        (out / "resolution.json").write_text(json.dumps(log, indent=2) + "\n")
        print(k, log[k], flush=True)
        del x


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
