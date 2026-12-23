"""Post hoc image-level check on unambiguous alternate exports. Never call this detection AP."""

import hashlib
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import torch
from hmr_integrate_capture import check
from hmr_integrate_roi import model_hash
from hmr_replay import _sha256
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import process_mask

from coffee_detector.analysis.auliya_robusta_preflight import (
    METADATA_SHA256,
    _load_folds,
    _load_manifest,
)
from coffee_detector.auliya_roi_classifier import (
    ROIFineGrainedClassifier,
    match_stage1_21_probs,
    normalize_roi_batch,
    predicted_roi_batch,
)


def stem(k):
    assert ".rf." in k
    return k.split("/")[-1].split(".rf.")[0]


def stage(root):
    dest = root / "inputs/archive"
    mp = next((root / "meta_download").glob("*.zip"))
    xp = next((root / "zips_download").glob("*.zip"))
    assert _sha256(mp) == METADATA_SHA256
    with ZipFile(mp) as z:
        manifest = _load_manifest(z)
        fold = _load_folds(z, manifest)["A"]
        meta = pd.read_csv(z.open("metadata/split_manifest_v4.csv"))
    membership = pd.read_csv(root / "inputs/membership.csv")
    for role in ("train", "val"):
        assert {"source/" + k for k in fold[role]} == set(
            membership.loc[membership.fold_a_role == role, "image"]
        )
    old = pd.read_csv(dest / "group_a_top1.csv")
    assert set(old.image) == {"source/" + k for k in fold["test"]}
    assert len(set(old.image) & set(membership.image)) == 0
    label = dict(
        zip(
            meta.split + "/images/" + meta.file.str.removesuffix(".txt") + ".jpg",
            meta.cls,
            strict=True,
        )
    )
    with ZipFile(xp) as f:
        assert len(f.namelist()) == 1
        archive = f.read(f.namelist()[0])
    z = ZipFile(BytesIO(archive))
    pics = [k for k in z.namelist() if k.lower().endswith(".jpg")]
    m = Counter(stem(k) for k in manifest)
    n = Counter(stem(k) for k in pics)
    paths = {stem(k): k for k in pics if n[stem(k)] == 1}
    usable = []
    for row in old.itertuples():
        k = row.image.removeprefix("source/")
        nm = stem(k)
        if (
            m[nm] != 1
            or n[nm] != 1
            or manifest[k]["objects"] != 1
            or row.class_id >= 18
        ):
            continue
        assert (
            manifest[k]["group"] == "A"
            and row.gt_index == 0
            and float(label[k]) == row.class_id
        )
        image = z.read(paths[nm])
        im = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        assert sorted(im.shape[:2]) == [480, 640]
        usable.append(
            {
                "image": row.image,
                "file": paths[nm],
                "class_id": row.class_id,
                "digest": hashlib.sha256(image).hexdigest(),
                "height": im.shape[0],
                "width": im.shape[1],
            }
        )
    table = pd.DataFrame(usable).sort_values(["height", "image"]).reset_index(drop=True)
    assert (
        len(table) == 484
        and table.class_id.nunique() == 18
        and table.image.nunique() == 484
    )
    assert not table.digest.duplicated().any()
    table.to_csv(dest / "small_manifest.csv", index=False)
    (dest / "archive_digests.txt").write_text(
        _sha256(mp) + "  " + mp.name + "\n" + _sha256(xp) + "  " + xp.name + "\n"
    )
    print("eligible", len(table), table.groupby("height").size().to_dict(), flush=True)
    return z, table


@torch.inference_mode()
def extract(root, base):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    z, table = stage(root)
    model = YOLO(str(check("haar_mask2", base)), task="segment").model.float().eval()
    model.fuse(verbose=False)
    head = model.model[-1]
    assert not head.end2end
    probs = []
    crops = []
    geom = []
    lengths = []
    boxes = []
    for height, group in table.groupby("height", sort=True):
        for i in range(0, len(group), 4):
            batch = group.iloc[i : i + 4]
            images = np.stack(
                [
                    cv2.cvtColor(
                        cv2.imdecode(
                            np.frombuffer(z.read(k), np.uint8), cv2.IMREAD_COLOR
                        ),
                        cv2.COLOR_BGR2RGB,
                    )
                    for k in batch.file
                ]
            )
            x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float() / 255
            (det, proto), _raw = model(x)
            score = det[:, 4:25, :].transpose(1, 2).contiguous()
            selected = non_max_suppression(
                det.clone(),
                0.001,
                0.7,
                nc=21,
                multi_label=True,
                agnostic=True,
                max_det=300,
                end2end=False,
            )
            for j, img in enumerate(images):
                pred = selected[j][selected[j][:, 4] >= 0.05]
                p = match_stage1_21_probs(
                    det[j],
                    score[j],
                    {"bboxes": pred[:, :4], "conf": pred[:, 4], "cls": pred[:, 5]},
                    0.001,
                    300,
                    None,
                )
                assert len(pred) == len(p)
                lengths.append(len(p))
                boxes.append(pred[:, :4].numpy())
                if len(pred):
                    torch.testing.assert_close(
                        p.max(1).values, pred[:, 4], atol=1e-5, rtol=1e-5
                    )
                    assert torch.equal(p.argmax(1), pred[:, 5].long())
                    mk = process_mask(
                        proto[j], pred[:, 6:], pred[:, :4], shape=img.shape[:2]
                    )
                    assert mk.shape[1:] == (img.shape[0] // 2, img.shape[1] // 2)
                    q, g = predicted_roi_batch(
                        img,
                        pred[:, :4],
                        mk,
                        input_hw=img.shape[:2],
                        ratio_pad=((1.0, 1.0), (0.0, 0.0)),
                        bg_alpha=0.35,
                        intrinsic=False,
                    )
                    crops.append(q)
                    geom.append(g)
                    probs.append(p.numpy())
            if i % 64 == 0:
                print("images", len(lengths), sum(lengths), flush=True)
    images, geo = np.concatenate(crops), np.concatenate(geom)
    data = {
        "s1": np.concatenate(probs),
        "lengths": np.array(lengths),
        "boxes": np.concatenate(boxes),
        "keys": np.array(table.image, dtype=str),
    }
    assert len(lengths) == len(table) and len(geo) == len(images) == sum(lengths)
    np.savez_compressed(root / "small_crops.npz", images=images, geometry=geo, **data)
    print("proposals", len(images), flush=True)


@torch.inference_mode()
def classify(root, base):
    torch.set_num_threads(4)
    with np.load(root / "small_crops.npz") as z:
        images, geo = z["images"], z["geometry"]
        data = {k: z[k] for k in ["s1", "lengths", "keys", "boxes"]}
        data["detector"] = data.pop("s1")
    for seed in range(3):
        ck = base / f"roi{seed}.pt"
        assert _sha256(ck) == model_hash(seed)
        net = ROIFineGrainedClassifier(pretrained=False).eval()
        net.load_state_dict(
            torch.load(ck, map_location="cpu", weights_only=True)["model"]
        )
        chunks = []
        for i in range(0, len(images), 16):
            x = normalize_roi_batch(images[i : i + 16], "cpu")
            chunks.append(net(x, torch.from_numpy(geo[i : i + 16])).softmax(1).numpy())
        data[f"s{seed}"] = np.concatenate(chunks)
        print("seed", seed, flush=True)
    np.savez_compressed(root / "inputs/archive/small_scores.npz", **data)


if __name__ == "__main__":
    r, b = map(Path, sys.argv[1:3])
    if sys.argv[3] == "extract":
        extract(r, b)
    else:
        classify(r, b)
