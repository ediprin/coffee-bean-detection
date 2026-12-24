"""Extract paired, frozen ImageNet features. Grouped shards allow safe CPU restarts."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from hmr_abc_audit import _sha256, check_roles, checked_file, paths, required
from hmr_convnext_extract import EXPECTED, initialize

from coffee_detector.auliya_roi_classifier import (
    crop_mask_guided_roi_rgb,
    extract_gt_instances_from_label,
    normalize_roi_batch,
)

VIEWS = ("NATIVE", "SCALE", "LOW")
CHUNK = 192
DTYPE = np.float32
NAMES = {"A": 1352, "B": 1241, "C": 1265}


def inventory(folder):
    contract = json.loads((folder / "contract.json").read_text())
    for name in ["objects.csv.gz", "images.csv.gz"]:
        checked_file(folder / name, contract["tables"][name])
    img = pd.read_csv(folder / "images.csv.gz")
    obj = pd.read_csv(folder / "objects.csv.gz")
    check_roles(img)
    x = obj[
        ["image", "group", "variation", "fold_A", "fold_B", "fold_C"]
    ].drop_duplicates()
    pd.testing.assert_frame_equal(
        x.reset_index(drop=True), img[x.columns].reset_index(drop=True)
    )
    required(
        not obj.duplicated(["image", "gt_index"]).any()
        and obj.groupby("group").size().to_dict() == NAMES,
        "Object index",
    )
    required(obj.class_id.isin(range(21)).all(), "Invalid labels")
    return img.set_index("image"), obj


def three_views(patch):
    required(
        patch.shape == (224, 224, 3) and patch.dtype == np.uint8,
        "Expected a 224 RGB crop",
    )
    small = cv2.resize(patch, (160, 160), interpolation=cv2.INTER_AREA)
    canvas = np.full_like(patch, 114)
    canvas[32:192, 32:192] = small
    low = cv2.resize(small, (224, 224), interpolation=cv2.INTER_LINEAR)
    return np.stack([patch, canvas, low])


def get_crops(root, photo, info, rows):
    image, label = paths(root, photo)
    checked_file(image, info.digest)
    checked_file(label, info.label_digest)
    rgb = cv2.cvtColor(cv2.imread(str(image)), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    required((h, w) == (info.height, info.width), "Input dimensions")
    instances = extract_gt_instances_from_label(label, w, h)
    required(bool(instances), "Missing polygons")
    out = []
    for row in rows.itertuples():
        k, box, poly = instances[row.gt_index]
        required(k == row.class_id and poly is not None, "Annotation mismatch")
        raw = crop_mask_guided_roi_rgb(
            rgb, box, polygon_xy=poly, context_pad=0.14, bg_alpha=0.35
        )
        out.append(three_views(raw))
    return np.stack(out)


@torch.inference_mode()
def encode(net, x):
    y = []
    for j in range(0, len(x), 16):
        t = normalize_roi_batch(x[j : j + 16], "cpu").contiguous(
            memory_format=torch.channels_last
        )
        y.append(net(t).numpy())
    v = np.concatenate(y)
    required(
        v.shape == (len(x), 768) and v.dtype == DTYPE and np.isfinite(v).all(),
        "Unexpected encoder output",
    )
    return v


def start(threads):
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    net, _ = initialize()
    required(
        not net.training and not any(p.requires_grad for p in net.parameters()),
        "Encoder must be frozen",
    )
    return net


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def shard(folder, g, i):
    return folder / g / f"part_{i:02d}.npz"


def verify(path, ids, manifest):
    with np.load(path, allow_pickle=False) as data:
        required(
            str(data["encoder"]) == EXPECTED and str(data["inventory"]) == manifest,
            "Wrong feature source",
        )
        np.testing.assert_array_equal(data["ids"], ids)
        np.testing.assert_array_equal(data["views"], VIEWS)
        z = data["x"]
        required(
            z.dtype == DTYPE and z.shape == (len(ids), 3, 768) and np.isfinite(z).all(),
            "Feature shape",
        )
        required(digest(z) == str(data["features_sha"]), "Changed features")
        required(len(str(data["pixels_sha"])) == 64, "Missing crop signature")
        return z


def extract(audit, root_bc, root_a, out, groups, threads):
    imgs, objects = inventory(audit)
    manifest = _sha256(audit / "objects.csv.gz")
    net = start(threads)
    tic = monotonic()
    for group in groups:
        t = objects[objects.group == group]
        root = root_a if group == "A" else root_bc
        (out / group).mkdir(parents=True, exist_ok=True)
        summary = {
            "group": group,
            "n": len(t),
            "views": list(VIEWS),
            "encoder": EXPECTED,
            "inventory": manifest,
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "threads": threads,
            "storage": "float32",
            "shards": {},
        }
        for j, k in enumerate(range(0, len(t), CHUNK)):
            dest = shard(out, group, j)
            frame = t.iloc[k : k + CHUNK]
            ids = frame.index.to_numpy()
            if not dest.exists():
                order = []
                batch = []
                for photo, s in frame.groupby("image", sort=False):
                    order.extend(s.index)
                    batch.append(get_crops(root, photo, imgs.loc[photo], s))
                np.testing.assert_array_equal(order, ids)
                x = np.concatenate(batch)
                del batch
                z = encode(net, x.reshape(-1, 224, 224, 3)).reshape(len(frame), 3, 768)
                tmp = dest.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        x=z,
                        ids=ids,
                        views=np.asarray(VIEWS),
                        encoder=EXPECTED,
                        inventory=manifest,
                        features_sha=digest(z),
                        pixels_sha=digest(x),
                    )
                verify(tmp, ids, manifest)
                tmp.replace(dest)
                del x, z
            verify(dest, ids, manifest)
            summary["shards"][dest.name] = _sha256(dest)
            print(
                group, j, k + len(ids), len(t), round(monotonic() - tic, 2), flush=True
            )
        target = out / group / "index.json"
        if target.exists():
            required(
                json.loads(target.read_text()) == summary, "Changed extraction contract"
            )
        else:
            target.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "root_bc", "root_a", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--groups", nargs="+", choices=list(NAMES), default=list(NAMES))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    extract(args.audit, args.root_bc, args.root_a, args.out, args.groups, args.threads)
