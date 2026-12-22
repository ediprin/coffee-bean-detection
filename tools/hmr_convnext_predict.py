"""Standalone prototype. Re-label unmasked original-image boxes with the B-only ridge."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from hmr_convnext_extract import EXPECTED, initialize
from hmr_convnext_models import fit_ridge, standard
from hmr_local_features import features

from coffee_detector.auliya_roi_classifier import (
    compute_geom_features,
    crop_mask_guided_roi_rgb,
)


def predict_arrays(params, semantic, local):
    if (
        len(semantic) != len(local)
        or semantic.shape[1:] != (768,)
        or local.shape[1:] != (89,)
    ):
        raise ValueError("Expected aligned 768 and 89 dimensional vectors")

    def scale(a, key, n):
        v = (a.astype("float32") - params["mean_" + key]) / params["std_" + key]
        return np.clip(v, -5, 5).astype("float32").astype("float64") / np.sqrt(n)

    x = np.concatenate([scale(semantic, "s", 768), scale(local, "l", 89)], axis=1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    return ((x - params["mu"]) @ params["beta"] + params["center"]).argmax(1)


def export(d, o, contract):
    q = pd.read_csv(d / "patterns.csv")
    src = np.flatnonzero(q.group == "B")
    tgt = np.flatnonzero(q.group == "C")
    y = q.class_id.to_numpy()[src]
    weights = len(y) / (21 * np.bincount(y, minlength=21))
    s = np.concatenate([np.load(o / f"{k}_embedding.npy") for k in "BCP"])
    fields = [pd.read_csv(d / f"{k}.csv.gz") for k in "BCP"]
    x = pd.concat(fields, ignore_index=True)
    dst = np.r_[tgt, np.arange(len(q), len(s))]
    np.testing.assert_array_equal(dst, np.load(o / "transfer_BC_0.npz")["idx"])
    st = standard(s, src, dst)
    local = x.to_numpy(dtype="float32")
    aux = standard(local, src, dst)
    path = o / "heads" / "ridge_B.npz"
    path.parent.mkdir(exist_ok=True)
    predicted = fit_ridge(st, aux, y, weights, "S_GID", export=path).argmax(1)
    np.testing.assert_array_equal(
        predicted, np.load(o / "transfer_BC_0.npz")["ridge__S_GID"]
    )
    with np.load(path) as p:
        check = predict_arrays(p, s[dst], local[dst])
    np.testing.assert_array_equal(predicted, check)
    names = json.loads(contract.read_text())["names"]
    assert len(names) == 21
    (path.with_suffix(".json")).write_text(
        json.dumps(
            {
                "classes": names,
                "features": x.columns.to_list(),
                "encoder_sha256": EXPECTED,
                "training_group": "B",
                "train_n": len(src),
                "features_n": [768, 89],
                "layer": "ConvNeXt Tiny / ImageNet V1 / post-pool LayerNorm",
                "output": "label only, retain original box and detection confidence",
            },
            indent=2,
        )
    )
    print(
        "Ridge checkpoint validated against",
        len(check),
        "labels including all C and proposal crops.",
        flush=True,
    )


class Classifier:
    def __init__(self, path):
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["encoder_sha256"] == EXPECTED
        self.names = meta["classes"]
        self.cols = meta["features"]
        with np.load(path, allow_pickle=False) as z:
            self.head = dict(z)
        self.model, w = initialize()
        self.mean = torch.tensor(w.transforms().mean).reshape(1, 3, 1, 1)
        self.std = torch.tensor(w.transforms().std).reshape(1, 3, 1, 1)

    @torch.inference_mode()
    def classify(self, rgb, boxes):
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
        ):
            raise ValueError("Expected RGB uint8 array")
        h, w = rgb.shape[:2]
        if len(boxes) == 0:
            return []
        labels = []
        for start in range(0, len(boxes), 16):
            crops = []
            local = []
            for box in boxes[start : start + 16]:
                a = np.asarray(box, dtype=float)
                if (
                    a.shape != (4,)
                    or not np.isfinite(a).all()
                    or not (0 <= a[0] < a[2] <= w and 0 <= a[1] < a[3] <= h)
                ):
                    raise ValueError(
                        "Expected box xyxy in original pixel coordinates, clipped to the image"
                    )
                b = tuple(a.tolist())
                raw = crop_mask_guided_roi_rgb(rgb, b)
                g = compute_geom_features(b, w, h)
                row, _ = features((raw, g))
                local.append([row[k] for k in self.cols])
                crops.append(raw)
            x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
            sem = self.model((x - self.mean) / self.std).numpy()
            labels.extend(predict_arrays(self.head, sem, np.array(local)).tolist())
        return labels


def smoke(b, d, o):
    m = Classifier(o / "heads/ridge_B.npz")
    proposals = pd.read_csv(d / "base_proposals.csv")
    ref = np.load(o / "transfer_BC_0.npz")["ridge__S_GID"][1265:]
    checks = []
    for file in sorted((b / "proposals").glob("*.npz"))[::21]:
        with np.load(file) as z:
            key = str(z["key"])
            rgb = cv2.cvtColor(cv2.imread(str(b / "dev" / key)), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            ih, iw = z["input_hw"]
            gain = 640 / max(h, w)
            pad = ((iw - round(gain * w)) // 2, (ih - round(gain * h)) // 2)
            boxes = z["boxes"][z["conf"] >= 0.05].copy()
            for k, top in enumerate((w, h)):
                boxes[:, k::2] = ((boxes[:, k::2] - int(pad[k])) / gain).clip(0, top)
            if not len(boxes):
                continue
            np.testing.assert_array_equal(
                np.stack(
                    [crop_mask_guided_roi_rgb(rgb, tuple(v.tolist())) for v in boxes]
                ),
                z["raw"],
            )
            ix = proposals.index[proposals.image == key].to_numpy()
            pred = m.classify(rgb, boxes)
            assert len(ix) == len(pred)
            checks.extend(
                (key, int(p), int(ref[p]), int(v))
                for p, v in zip(ix, pred, strict=True)
            )
    frame = pd.DataFrame(checks, columns=["image", "roi", "expected", "live_label"])
    assert len(frame) > 0
    frame.to_csv(o / "inference_check.csv", index=False)
    print(
        "Raw image checks",
        frame.image.nunique(),
        len(frame),
        "mismatches",
        int((frame.expected != frame.live_label).sum()),
    )
    np.testing.assert_array_equal(frame.expected, frame.live_label)


if __name__ == "__main__":
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    opt = p.add_subparsers(dest="cmd", required=True)
    for k, names in [
        ("export", ["data", "out", "contract"]),
        ("smoke", ["bc", "data", "out"]),
        ("predict", ["head", "image", "boxes"]),
    ]:
        a = opt.add_parser(k)
        for arg in names:
            a.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.cmd == "export":
        export(args.data, args.out, args.contract)
    elif args.cmd == "smoke":
        smoke(args.bc, args.data, args.out)
    else:
        classifier = Classifier(args.head)
        boxes = json.loads(args.boxes.read_text())
        rgb = cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)
        labels = classifier.classify(rgb, boxes)
        print(
            json.dumps(
                [
                    {"box": b, "class_id": k, "name": classifier.names[k]}
                    for b, k in zip(boxes, labels, strict=True)
                ],
                indent=2,
            )
        )
