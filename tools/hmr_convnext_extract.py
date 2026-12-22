"""Frozen, ImageNet-only ConvNeXt Tiny. Neither a coffee fold nor Group A fits the encoder."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

EXPECTED = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"


def initialize():
    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    state = torch.hub.load_state_dict_from_url(
        weights.url, progress=False, check_hash=True, weights_only=True
    )
    path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("Unexpected encoder weights")
    model = convnext_tiny(weights=None)
    model.load_state_dict(state)
    model.classifier[-1] = torch.nn.Identity()
    model.requires_grad_(False)
    model = model.to(memory_format=torch.channels_last).eval()
    return model, weights


def crops(b, d, name):
    if name in ("B", "C"):
        t = pd.read_csv(d / "patterns.csv")
        idx = t[t.group == name][["image", "gt", "class_id"]].reset_index(drop=True)
        raw = pd.read_csv(b / f"{name}.csv")[["image", "gt", "class_id"]]
        pd.testing.assert_frame_equal(raw, idx)
        return np.load(b / f"{name}.npy", mmap_mode="r")[:, 2]
    if name != "P":
        raise ValueError(name)
    keys = []
    images = []
    for path in sorted((b / "proposals").glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:
            images.append(z["raw"])
            keys.extend(
                (str(z["key"]), int(i)) for i in np.flatnonzero(z["conf"] >= 0.05)
            )
    frame = pd.DataFrame(keys, columns=["image", "proposal"])
    for file in ["proposals.csv", "base_proposals.csv"]:
        pd.testing.assert_frame_equal(
            pd.read_csv(d / file)[["image", "proposal"]], frame
        )
    return np.concatenate(images)


@torch.inference_mode()
def run(b, d, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(261223)
    model, weights = initialize()
    mean = torch.tensor(weights.transforms().mean).reshape(1, 3, 1, 1)
    std = torch.tensor(weights.transforms().std).reshape(1, 3, 1, 1)
    meta = {
        "weights": str(weights),
        "url": weights.url,
        "sha256": EXPECTED,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "normalization": [mean.flatten().tolist(), std.flatten().tolist()],
        "crop": "RGB 224x224 full field, no mask attenuation, no second resize/center crop",
        "feature": "post-pooling LayerNorm, 768 variables",
        "device": "cpu",
    }
    for name, n in [("B", 1241), ("C", 1265), ("P", 1337)]:
        a = crops(b, d, name)
        assert a.shape == (n, 224, 224, 3) and a.dtype == np.uint8
        digest = hashlib.sha256()
        emb = []
        start = time.monotonic()
        for i in range(0, n, 16):
            raw = a[i : i + 16].copy()
            digest.update(raw.tobytes())
            x = torch.from_numpy(raw).permute(0, 3, 1, 2).float() / 255
            z = model((x - mean) / std)
            emb.append(z.numpy())
            if i % 320 == 0:
                print(name, i, round(time.monotonic() - start, 1), flush=True)
        z = np.concatenate(emb)
        assert z.shape == (n, 768) and np.isfinite(z).all()
        np.save(out / f"{name}_embedding.npy", z)
        meta[name] = {
            "n": n,
            "input_sha256": digest.hexdigest(),
            "embedding_sha256": hashlib.sha256(z.tobytes()).hexdigest(),
            "seconds": time.monotonic() - start,
        }
        (out / "encoder.json").write_text(json.dumps(meta, indent=2))
        print(name, meta[name], flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
