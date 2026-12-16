"""Train Stage-2 ConvNeXt-Tiny ROI classifier and evaluate Two-Stage T1_HAAR+ISO on Fold A val."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from coffee_detector.auliya_roi_classifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    ROI_ARM,
    ROI_PROTOCOL,
    ROIFineGrainedClassifier,
    compute_geom_features,
    crop_roi_rgb,
    extract_gt_boxes_from_label,
    fuse_stage1_and_stage2_scores,
    match_stage1_21_probs,
    normalize_roi_batch,
)

T1_HAAR_SHA = "a7bc86b802bdd4e7cdc506c5f8d2fb45735806dc826afa9d406ea103995e4cc2"
LOCAL_IDS = (0, 1, 2)
MIN_STAGE2_CONF = 0.05
METRICS = (
    "mask_map50_95_18",
    "bottom3_mask_ap50_95_18",
    "worst_mask_ap50_95_18",
    "mask_ap95_18",
    "box_map50_95_21",
)
EVAL_MODES = (
    ("STAGE1_BASELINE", False, None),
    ("STAGE1_TOP1", True, None),
    ("TWO_STAGE_TOP1_GEOMEAN", True, "geomean"),
    ("TWO_STAGE_FUSED21_POE40", True, "fused21_poe_40"),
    ("TWO_STAGE_FUSED21_POE50", True, "fused21_poe_50"),
    ("TWO_STAGE_FUSED21_LIN45", True, "fused21_lin_45"),
)


def _label_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Cannot infer label path for {image_path}")


def build_roi_arrays(image_paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract cropped RGB uint8 ROIs, geometric features, and class IDs from GT labels."""
    crops, geoms, labels = [], [], []
    for img_path in image_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = rgb.shape[:2]
        lbl_path = _label_for_image(img_path)
        for cls_id, box in extract_gt_boxes_from_label(lbl_path, img_w, img_h):
            crops.append(crop_roi_rgb(rgb, box))
            geoms.append(compute_geom_features(box, img_w, img_h))
            labels.append(cls_id)
    return (
        np.stack(crops, axis=0),
        np.stack(geoms, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
    )


class ROICropDataset(Dataset):
    """In-memory uint8 ROI crop dataset with lossless symmetry + mild color jitter."""

    def __init__(self, crops: np.ndarray, geoms: np.ndarray, labels: np.ndarray, train: bool) -> None:
        self.crops = crops
        self.geoms = geoms
        self.labels = labels
        self.train = train
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.crops[idx]
        if self.train:
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k)
            if random.random() < 0.5:
                img = np.fliplr(img)
            if random.random() < 0.5:
                img = np.flipud(img)
            img = np.ascontiguousarray(img)
            tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            gain = 1.0 + (random.random() * 0.20 - 0.10)
            bias = random.random() * 0.06 - 0.03
            tensor = (tensor * gain + bias).clamp(0.0, 1.0)
        else:
            tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - self.mean) / self.std
        return tensor, torch.from_numpy(self.geoms[idx]), int(self.labels[idx])


def _class_weights(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    counts = Counter(int(x) for x in labels)
    vals = np.array([max(1, counts.get(c, 1)) for c in range(num_classes)], dtype=np.float32)
    med = float(np.median(vals))
    w = np.clip((med / vals) ** 0.25, 0.5, 2.5)
    w /= w.mean()
    return torch.from_numpy(w.astype(np.float32))


def train_roi_classifier(
    train_paths: list[Path],
    val_paths: list[Path],
    out_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    device: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best_roi.pt"
    last_ckpt = out_dir / "last_roi.pt"
    log_csv = out_dir / "roi_training_log.csv"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("Extracting Stage-2 RGB ROIs from 676 train & 119 val images...", flush=True)
    tr_crops, tr_geoms, tr_labels = build_roi_arrays(train_paths)
    va_crops, va_geoms, va_labels = build_roi_arrays(val_paths)
    print(f"ROIs built: train={len(tr_labels)}, val={len(va_labels)}", flush=True)

    tr_ds = ROICropDataset(tr_crops, tr_geoms, tr_labels, train=True)
    va_ds = ROICropDataset(va_crops, va_geoms, va_labels, train=False)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    dev = torch.device(f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu")
    model = ROIFineGrainedClassifier(num_classes=NUM_CLASSES, pretrained=True).to(dev)
    weights = _class_weights(tr_labels).to(dev)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    start_epoch = 0
    best_acc = -1.0
    history = []
    if last_ckpt.is_file():
        ck = torch.load(last_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_acc = float(ck["best_acc"])
        history = list(ck.get("history", []))
        print(f"Resumed ROI training from epoch {start_epoch}/{epochs} (best_val_acc={best_acc:.4f})", flush=True)

    for epoch in range(start_epoch, epochs):
        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
        for imgs, geom, y in tr_loader:
            imgs = imgs.to(dev, non_blocking=True)
            geom = geom.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                logits = model(imgs, geom)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += float(loss.item()) * len(y)
            tr_ok += int((logits.argmax(dim=1) == y).sum().item())
            tr_n += len(y)
        scheduler.step()

        model.eval()
        va_ok, va_n = 0, 0
        with torch.no_grad():
            for imgs, geom, y in va_loader:
                imgs = imgs.to(dev, non_blocking=True)
                geom = geom.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                logits = model(imgs, geom)
                va_ok += int((logits.argmax(dim=1) == y).sum().item())
                va_n += len(y)

        tr_acc = tr_ok / max(1, tr_n)
        va_acc = va_ok / max(1, va_n)
        history.append({"epoch": epoch + 1, "train_loss": tr_loss / max(1, tr_n), "train_acc": tr_acc, "val_gt_roi_acc": va_acc})
        pd.DataFrame(history).to_csv(log_csv, index=False)

        if va_acc >= best_acc:
            best_acc = va_acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_gt_roi_acc": va_acc, "seed": seed}, best_ckpt)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_acc": best_acc,
                "history": history,
            },
            last_ckpt,
        )
        print(f"ROI epoch {epoch + 1:02d}/{epochs}: train_acc={tr_acc:.4f} val_gt_roi_acc={va_acc:.4f} (best={best_acc:.4f})", flush=True)

    del model, tr_crops, va_crops
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_ckpt


def evaluate_two_stage(
    pipeline,
    nms_audit,
    haar_ckpt: Path,
    roi_ckpt: Path,
    data: Path,
    val_paths: dict[str, str],
    gt_signatures: dict[str, str],
    device: str,
    eval_dir: Path,
) -> dict:
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import ops
    from coffee_detector.analysis.auliya_robusta_preflight import _sha256
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    if ultralytics.__version__ != "8.4.210":
        raise RuntimeError(f"Expected Ultralytics 8.4.210, got {ultralytics.__version__}")
    if _sha256(haar_ckpt) != T1_HAAR_SHA:
        raise ValueError(f"T1_HAAR checkpoint SHA mismatch: {haar_ckpt}")

    dev = torch.device(f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu")
    roi_state = torch.load(roi_ckpt, map_location=dev, weights_only=False)
    roi_model = ROIFineGrainedClassifier(num_classes=NUM_CLASSES, pretrained=False).to(dev)
    roi_model.load_state_dict(roi_state["model"])
    roi_model.eval()

    eval_dir.mkdir(parents=True, exist_ok=True)
    values = {}
    dfs = {}

    for mode_name, agnostic, blend_mode in EVAL_MODES:
        folder = eval_dir / mode_name
        folder.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(haar_ckpt), task="segment")
        head = model.model.model[-1]
        vclass = pipeline.validator_for("ISO", capture=True, allowed=val_paths, expected_gt=gt_signatures)
        holder = []

        class TwoStageValidator(vclass):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.relabeled_count = 0
                holder.append(self)

            def preprocess(self, batch):
                self._batch_meta = {
                    "im_file": list(batch["im_file"]),
                    "ori_shape": list(batch["ori_shape"]),
                    "ratio_pad": list(batch["ratio_pad"]),
                }
                return super().preprocess(batch)

            def postprocess(self, preds):
                results = super().postprocess(preds)
                if blend_mode is None:
                    return results

                det_native = preds[0][0]
                raw_dict = preds[1]
                branch = raw_dict["one2one"] if "one2one" in raw_dict else raw_dict
                if "scores" not in branch:
                    raise KeyError(f"Expected 'scores' in branch dict; got keys={list(raw_dict.keys())}")
                s21_all = branch["scores"].sigmoid().transpose(1, 2).float()
                is_dense = det_native.ndim == 3 and det_native.shape[1] >= 4 + NUM_CLASSES and det_native.shape[2] == s21_all.shape[1]
                topk_anchor_idx = None if is_dense else head.get_topk_index(s21_all, head.max_det)[2]

                updated = []
                for si, pred in enumerate(results):
                    s1_scores_21 = match_stage1_21_probs(
                        det_native_i=det_native[si],
                        s21_all_i=s21_all[si],
                        pred=pred,
                        conf_thres=float(self.args.conf),
                        max_det=int(self.args.max_det),
                        topk_anchor_idx_i=None if topk_anchor_idx is None else topk_anchor_idx[si],
                    )

                    scores = pred["conf"]
                    eligible = torch.nonzero(scores >= MIN_STAGE2_CONF, as_tuple=False).view(-1)
                    if not eligible.numel():
                        updated.append(pred)
                        continue
                    im_file = self._batch_meta["im_file"][si]
                    ori_shape = tuple(int(v) for v in self._batch_meta["ori_shape"][si])
                    ratio_pad = self._batch_meta["ratio_pad"][si]
                    bgr = cv2.imread(str(im_file))
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    img_h, img_w = rgb.shape[:2]

                    boxes_orig = ops.scale_boxes(
                        self.input_hw,
                        pred["bboxes"][eligible].detach().clone(),
                        ori_shape,
                        ratio_pad=ratio_pad,
                    ).cpu().numpy()

                    crops, geoms = [], []
                    for box in boxes_orig:
                        b = tuple(float(v) for v in box[:4])
                        crops.append(crop_roi_rgb(rgb, b))
                        geoms.append(compute_geom_features(b, img_w, img_h))

                    crop_t = normalize_roi_batch(np.stack(crops, axis=0), dev)
                    geom_t = torch.from_numpy(np.stack(geoms, axis=0)).to(dev)
                    with torch.no_grad():
                        s2_probs = F.softmax(roi_model(crop_t, geom_t), dim=1).float()
                    s1_sub = s1_scores_21[eligible].to(device=dev, dtype=torch.float32)
                    fused_conf, fused_cls = fuse_stage1_and_stage2_scores(s1_sub, s2_probs, blend_mode)

                    new_pred = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in pred.items()}
                    old_cls = new_pred["cls"][eligible]
                    fused_cls_t = fused_cls.to(dtype=pred["cls"].dtype, device=pred["cls"].device)
                    fused_conf_t = fused_conf.to(dtype=pred["conf"].dtype, device=pred["conf"].device)
                    self.relabeled_count += int((old_cls != fused_cls_t).sum().item())
                    new_pred["cls"][eligible] = fused_cls_t
                    new_pred["conf"][eligible] = fused_conf_t
                    updated.append(new_pred)
                return updated

        metrics = model.val(
            validator=TwoStageValidator,
            data=str(data),
            split="val",
            imgsz=640,
            mask_ratio=2,
            batch=4,
            workers=0,
            device=device,
            half=False,
            conf=0.001,
            iou=0.7,
            max_det=300,
            agnostic_nms=agnostic,
            plots=False,
            save_txt=False,
            save_json=False,
            project=str(folder),
            name="grid2",
        )
        m = _metrics(metrics)
        v = holder[-1]
        df = pd.DataFrame(v.instance_rows)
        primary = df[df["primary18"]]
        local = primary[primary["class_id"].isin(LOCAL_IDS)]
        if len(df) != 376 or len(primary) != 302 or len(local) != 70 or v.gt_signatures != gt_signatures:
            raise RuntimeError(f"Validation coverage mismatch in {mode_name}")
        m.update(
            mode=mode_name,
            agnostic_nms=agnostic,
            blend_mode=blend_mode or "none",
            relabeled_proposals=int(v.relabeled_count),
            correct_all=int(primary["correct_class"].sum()),
            correct_local=int(local["correct_class"].sum()),
            unmatched_predictions=int(sum(x["unmatched_predictions"] for x in v.fp_rows)),
        )
        df.to_csv(folder / "instances_grid2.csv", index=False)
        pd.DataFrame(v.fp_rows).to_csv(folder / "unmatched_grid2.csv", index=False)
        values[mode_name] = m
        dfs[mode_name] = df
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"EVAL {mode_name}: mAP18={m['mask_map50_95_18']*100:.2f}% "
            f"local={m['correct_local']}/70 primary={m['correct_all']}/302 "
            f"unmatched={m['unmatched_predictions']} relabeled={m['relabeled_proposals']}",
            flush=True,
        )

    base = values["STAGE1_BASELINE"]
    top1 = values["STAGE1_TOP1"]
    summary_rows = []
    per_class_rows = []
    transitions = {}
    for mode_name, _, _ in EVAL_MODES:
        m = values[mode_name]
        row = {
            "mode": mode_name,
            "agnostic_nms": m["agnostic_nms"],
            "blend_mode": m["blend_mode"],
            "relabeled_proposals": m["relabeled_proposals"],
            "correct_local": m["correct_local"],
            "correct_all": m["correct_all"],
            "unmatched_predictions": m["unmatched_predictions"],
            **{k: m[k] for k in METRICS},
            **{f"delta_vs_stage1_baseline_{k}_pp": 100.0 * (m[k] - base[k]) for k in METRICS},
            **{f"delta_vs_stage1_top1_{k}_pp": 100.0 * (m[k] - top1[k]) for k in METRICS},
        }
        if mode_name.startswith("TWO_STAGE"):
            t_base = nms_audit.summarize_transitions(dfs["STAGE1_BASELINE"], dfs[mode_name])
            t_top1 = nms_audit.summarize_transitions(dfs["STAGE1_TOP1"], dfs[mode_name])
            transitions[mode_name] = {"vs_stage1_baseline": t_base, "vs_stage1_top1": t_top1}
            row["rescue_vs_base"] = t_base["primary18"]["rescue"]
            row["damage_vs_base"] = t_base["primary18"]["damage"]
            row["rescue_vs_top1"] = t_top1["primary18"]["rescue"]
            row["damage_vs_top1"] = t_top1["primary18"]["damage"]
            for cls_name, ap in m["mask_ap_per_class"].items():
                per_class_rows.append(
                    {
                        "mode": mode_name,
                        "class_name": cls_name,
                        "stage1_baseline_ap": base["mask_ap_per_class"][cls_name],
                        "stage1_top1_ap": top1["mask_ap_per_class"][cls_name],
                        "two_stage_ap": ap,
                        "delta_vs_baseline_pp": 100.0 * (ap - base["mask_ap_per_class"][cls_name]),
                        "delta_vs_top1_pp": 100.0 * (ap - top1["mask_ap_per_class"][cls_name]),
                    }
                )
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(eval_dir / "two_stage_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(eval_dir / "two_stage_vs_stage1_per_class_pp.csv", index=False)
    report = {
        "protocol": ROI_PROTOCOL,
        "arm": ROI_ARM,
        "evaluation_split": "val",
        "training_executed": True,
        "test_images_accessed": False,
        "t1_haar_sha256": T1_HAAR_SHA,
        "roi_val_gt_acc": float(roi_state["val_gt_roi_acc"]),
        "values": values,
        "transitions": transitions,
    }
    (eval_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("development", "haar", "gt", "output"):
        parser.add_argument(f"--{param}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    import sys
    import traceback

    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import auliya_agnostic_nms_audit as nms_audit

    try:
        pipeline, _ = nms_audit.load_pipeline()
        data, train_map, val_map = pipeline.check_dataset(args.development)
        gt_signatures = json.loads(args.gt.read_text(encoding="utf-8"))
        if set(gt_signatures) != set(val_map.values()):
            raise RuntimeError("GT fingerprints do not match official Fold A val list")

        arm_dir = args.output / f"seed_{args.seed}" / ROI_ARM
        if args.eval_only:
            roi_ckpt = arm_dir / "best_roi.pt"
            if not roi_ckpt.is_file():
                raise FileNotFoundError(f"Missing trained Stage-2 checkpoint: {roi_ckpt}")
        else:
            train_paths = [Path(p) for p in sorted(train_map)]
            val_paths = [Path(p) for p in sorted(val_map)]
            roi_ckpt = train_roi_classifier(
                train_paths=train_paths,
                val_paths=val_paths,
                out_dir=arm_dir,
                seed=args.seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                device=args.device,
            )

        evaluate_two_stage(
            pipeline=pipeline,
            nms_audit=nms_audit,
            haar_ckpt=args.haar,
            roi_ckpt=roi_ckpt,
            data=data,
            val_paths=val_map,
            gt_signatures=gt_signatures,
            device=args.device,
            eval_dir=arm_dir / "evaluation_grid2",
        )
    except Exception:
        tb = traceback.format_exc()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "last_error_traceback.txt").write_text(tb, encoding="utf-8")
        print(tb, file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
