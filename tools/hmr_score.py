"""Matched proposal audit, reusing the same boxes/masks across ROI conditions."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from auliya_complementarity_audit import match
from hmr_replay import OLD, _sha256, v2
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class

from coffee_detector.auliya_roi_classifier import (
    ROIFineGrainedClassifier,
    normalize_roi_batch,
)


def scores(rows, agnostic=False):
    matrix = np.zeros((22, 22), dtype=int)  # final row/column = no GT / no prediction
    stats = []
    validator = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    image_stats = []
    for row in rows:
        gt, conf, cls = row["gt"], row["conf"], row["cls"]
        if agnostic:
            gt, cls = np.zeros_like(gt), np.zeros_like(cls)
        order = np.argsort(-conf, kind="stable")
        truth, pred = torch.tensor(gt), torch.tensor(cls[order])
        matches = []
        for field in ("box", "mask"):
            iou = torch.tensor(row[field][:, order])
            matches.append(
                BaseValidator.match_predictions(validator, pred, truth, iou).numpy()
            )
        stats.append((*matches, conf[order], cls[order], gt))
        pairs = match(row["box"], conf, 0.25, 0.5)
        im = np.zeros_like(matrix)
        for j, c in enumerate(gt):
            im[c, cls[pairs[j]] if j in pairs else 21] += 1
        for k in set(np.where(conf >= 0.25)[0]) - set(pairs.values()):
            im[21, cls[k]] += 1
        matrix += im
        image_stats.append(
            np.stack([im.diagonal()[:18], im.sum(0)[:18], im.sum(1)[:18]])
        )
    b, m, conf, pred, gt = map(np.concatenate, zip(*stats))

    def aps(tp):
        values, ids = ap_per_class(tp, conf, pred, gt)[5:7]
        if list(ids) != list(range(1 if agnostic else 21)):
            raise ValueError("Incomplete GT classes")
        return values

    boxes, masks = aps(b), aps(m)
    if agnostic:
        return {"agn_box": boxes.mean(), "agn_mask": masks.mean()}
    tp, pred_n, truth_n = np.sum(image_stats, axis=0)
    f1 = 2 * tp / (pred_n + truth_n)
    return (
        {
            "macro_f1": f1.mean(),
            "correct": tp.sum(),
            "total": truth_n.sum(),
            "correct_local": tp[:3].sum(),
            "found": truth_n.sum() - matrix[:18, 21].sum(),
            "unmatched": matrix[21, :21].sum(),
            "mask18": masks[:18].mean(),
            "box21": boxes.mean(),
            "mask21": masks.mean(),
            "worst_mask": masks[:18].mean(1).min(),
            "bottom3": np.sort(masks[:18].mean(1))[:3].mean(),
        },
        matrix,
        np.array(image_stats),
        masks.mean(1),
    )


def cached(folder):
    index = json.loads((folder / "index.json").read_text())
    paths = [folder / f"{k:05}.npz" for k in range(index["count"])]
    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as rec:
            rows.append(
                {
                    k: rec[k]
                    for k in ("key", "gt", "box", "mask", "conf", "cls", "s1")
                    if k in rec
                }
            )
    return index, paths, rows


@torch.inference_mode()
def infer(paths, model, source, geometry, device):
    crops, geoms = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as rec:
            crops.append(rec[source])
            geoms.append(rec[geometry if geometry != "none" else "relative"])
    x = np.concatenate(crops)
    g = np.concatenate(geoms)
    if geometry == "none":
        g = np.zeros_like(g)
    out = []
    if device != "cpu":
        torch.cuda.synchronize()
    start = perf_counter()
    for j in range(0, len(x), 16):
        inp = normalize_roi_batch(x[j : j + 16], device)
        feat = torch.tensor(g[j : j + 16], device=device)
        out.append(model(inp, feat).softmax(1).cpu().numpy())
    ms = (perf_counter() - start) * 1000 / max(len(x), 1)
    probs = np.concatenate(out) if out else np.empty((0, 21))
    return np.split(probs, np.cumsum(list(map(len, crops)))[:-1]), ms


def fuse(rows, probabilities, weight):
    for row, p in zip(rows, probabilities, strict=True):
        cls = row["cls"].copy()
        conf = row["conf"].copy()
        valid = conf >= 0.05
        if row["s1"].shape != p.shape or len(p) != sum(valid):
            raise ValueError("Candidate misalignment")
        fused = (1 - weight) * row["s1"] + weight * p
        cls[valid], conf[valid] = fused.argmax(1), fused.max(1)
        yield dict(row, cls=cls, conf=conf)


def save(folder, tag, rows, ms=None):
    summary, cm, per_image, mask = scores(rows)
    summary.update(scores(rows, agnostic=True))
    summary["roi_ms_per_object"] = ms
    print(tag, summary, flush=True)
    np.savez(
        folder / f"{tag}.npz",
        stats=per_image,
        images=np.array([str(r["key"]) for r in rows]),
        confusion=cm,
        mask_ap=mask,
    )
    return dict(tag=tag, **summary)


def run(folder, key, device):
    src = folder / "cache" / key
    index, paths, rows = cached(src)
    dest = folder / "scores" / key
    dest.mkdir(parents=True, exist_ok=True)
    results = [save(dest, "top1", rows)]
    if abs(results[0]["mask18"] - index["metrics"]["mask_map50_95_18"]) > 0.001:
        raise ValueError("Processor drift against native Ultralytics evaluation")
    if index["with_roi"]:
        for seed in range(3):
            ck = folder / f"roi{seed}.pt"
            reference = json.loads(
                (
                    OLD
                    / f"seed_{seed}"
                    / v2.ROI_V2_ARM
                    / "evaluation_grid2/summary.json"
                ).read_text()
            )
            if _sha256(ck) != reference["roi_v2_ckpt_sha256"]:
                raise ValueError("Classifier hash mismatch")
            net = ROIFineGrainedClassifier(pretrained=False).to(device).eval()
            net.load_state_dict(
                torch.load(ck, map_location="cpu", weights_only=False)["model"]
            )
            for mode in ["orig", "low", "raw"] if key == "hm_iso" else ["orig"]:
                probs, ms = infer(paths, net, mode, "relative", device)
                for w in [0.55, 1.0] if mode == "orig" else [0.55]:
                    tag = f"{mode}_{int(w * 100)}_s{seed}"
                    results.append(save(dest, tag, list(fuse(rows, probs, w)), ms))
    pd.DataFrame(results).to_csv(dest / "summary.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("runs", nargs="+")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    for key in a.runs:
        run(a.folder, key, a.device)
