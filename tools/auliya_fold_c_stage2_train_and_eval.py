"""Option 2 Stage-2: Scale-Invariant Mask-Guided Focal ConvNeXt-Tiny v3 on Fold C dev (A+B)."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import copy, deepcopy
import gc
import json
from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
from coffee_detector.auliya_roi_classifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INTRINSIC_GEOM_DIM,
    NUM_CLASSES,
    ROI_SIZE,
    ClassBalancedFocalLoss,
    ROIFineGrainedClassifier,
    compute_intrinsic_mask_geom_features,
    crop_mask_guided_roi_rgb,
    extract_gt_instances_from_label,
    fuse_stage1_and_stage2_scores,
    match_stage1_21_probs,
    normalize_roi_batch,
)
from coffee_detector.experiments.prepare_auliya_official_fold_c import (
    FOLD_C_DEV_COUNTS,
    validate_official_fold_c_dev,
)

ROI_V3_ARM = "TWO_STAGE_ROI_V3_SCALE_INV"
ROI_V3_PROTOCOL = "auliya-official-fold-c-two-stage-roi-v3"
LOCAL_IDS = (0, 1, 2)
MIN_STAGE2_CONF = 0.05
HARD_CLASS_BOOST = {
    "biji_berlubang_lebih_satu": 1.35,
    "biji_berlubang_satu": 1.50,
    "biji_bertutul_tutul": 1.25,
    "biji_coklat": 1.25,
    "biji_hitam_pecah": 1.35,
    "biji_kulit_tanduk": 1.50,
    "biji_normal": 1.35,
    "kulit_tanduk_ukuran_besar": 1.35,
}
METRICS = (
    "mask_map50_95_18",
    "bottom3_mask_ap50_95_18",
    "worst_mask_ap50_95_18",
    "mask_ap95_18",
    "box_map50_95_21",
)
EVAL_RULES = (
    "lin_45",
    "lin_55",
    "lin_70",
    "lin_85",
    "lin_100",
    "poe_55",
)


def _label_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Cannot infer label path for {image_path}")


def build_scale_inv_roi_arrays(
    image_paths: list[Path],
    *,
    bg_alpha: float = 0.35,
    out_size: int = ROI_SIZE,
    context_pad: float = 0.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract mask-guided RGB ROIs and zoom-invariant intrinsic shape features."""
    crops, geoms, labels = [], [], []
    for img_path in image_paths:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_h, img_w = rgb.shape[:2]
        lbl_path = _label_for_image(img_path)
        for cls_id, box, poly in extract_gt_instances_from_label(lbl_path, img_w, img_h):
            crops.append(
                crop_mask_guided_roi_rgb(
                    rgb,
                    box,
                    polygon_xy=poly,
                    context_pad=context_pad,
                    out_size=out_size,
                    bg_alpha=bg_alpha,
                )
            )
            geoms.append(compute_intrinsic_mask_geom_features(box, polygon_xy=poly))
            labels.append(cls_id)
    return (
        np.stack(crops, axis=0),
        np.stack(geoms, axis=0).astype(np.float32),
        np.array(labels, dtype=np.int64),
    )


class ScaleInvariantROICropDataset(Dataset):
    """ROI dataset with symmetry, context-scale jitter, and low-res blur simulation."""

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
            h, w = img.shape[:2]
            # Simulate varying context framing (tighter or wider crop) and camera distance.
            frac = random.uniform(0.78, 1.0)
            cw = max(32, int(round(w * frac)))
            ch = max(32, int(round(h * frac)))
            y0 = random.randint(0, max(0, h - ch))
            x0 = random.randint(0, max(0, w - cw))
            patch = img[y0 : y0 + ch, x0 : x0 + cw]
            if random.random() < 0.35:
                s = random.uniform(0.42, 0.85)
                dw = max(24, int(round(ROI_SIZE * s)))
                dh = max(24, int(round(ROI_SIZE * s)))
                patch = cv2.resize(patch, (dw, dh), interpolation=cv2.INTER_AREA)
            img = cv2.resize(patch, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_LINEAR)

            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k)
            if random.random() < 0.5:
                img = np.fliplr(img)
            if random.random() < 0.5:
                img = np.flipud(img)
            img = np.ascontiguousarray(img)
            tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            gain = 1.0 + (random.random() * 0.24 - 0.12)
            bias = random.random() * 0.06 - 0.03
            tensor = (tensor * gain + bias).clamp(0.0, 1.0)
        else:
            if img.shape[:2] != (ROI_SIZE, ROI_SIZE):
                img = cv2.resize(img, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)
            tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - self.mean) / self.std
        return tensor, torch.from_numpy(self.geoms[idx]), int(self.labels[idx])


def _hard_class_weights(labels: np.ndarray, names: list[str]) -> torch.Tensor:
    counts = Counter(int(x) for x in labels)
    vals = np.array([max(1, counts.get(c, 1)) for c in range(len(names))], dtype=np.float32)
    med = float(np.median(vals))
    w = np.clip((med / vals) ** 0.35, 0.5, 2.5)
    for c, name in enumerate(names):
        w[c] *= HARD_CLASS_BOOST.get(name, 1.0)
    w /= w.mean()
    return torch.from_numpy(w.astype(np.float32))


def train_scale_inv_roi_v3(
    train_paths: list[Path],
    val_paths: list[Path],
    names: list[str],
    out_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    device: str,
    bg_alpha: float = 0.35,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best_roi_v3.pt"
    last_ckpt = out_dir / "last_roi_v3.pt"
    log_csv = out_dir / "roi_v3_training_log.csv"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(
        f"Extracting scale-invariant Fold C ROIs (bg_alpha={bg_alpha}) from "
        f"{len(train_paths)} train & {len(val_paths)} val images...",
        flush=True,
    )
    tr_crops, tr_geoms, tr_labels = build_scale_inv_roi_arrays(
        train_paths,
        bg_alpha=bg_alpha,
        out_size=256,
        context_pad=0.20,
    )
    va_crops, va_geoms, va_labels = build_scale_inv_roi_arrays(
        val_paths,
        bg_alpha=bg_alpha,
        out_size=ROI_SIZE,
        context_pad=0.14,
    )
    print(f"Scale-invariant Fold C ROIs built: train={len(tr_labels)}, val={len(va_labels)}", flush=True)

    tr_loader = DataLoader(
        ScaleInvariantROICropDataset(tr_crops, tr_geoms, tr_labels, train=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    va_loader = DataLoader(
        ScaleInvariantROICropDataset(va_crops, va_geoms, va_labels, train=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    dev = torch.device(f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu")
    model = ROIFineGrainedClassifier(
        num_classes=len(names),
        pretrained=True,
        dropout=0.30,
        geom_dim=INTRINSIC_GEOM_DIM,
    ).to(dev)
    weights = _hard_class_weights(tr_labels, names).to(dev)
    criterion = ClassBalancedFocalLoss(weight=weights, gamma=1.5, label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=2e-2)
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
        print(f"Resumed ROI v3 seed={seed} from epoch {start_epoch}/{epochs} (best_val_acc={best_acc:.4f})", flush=True)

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
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_gt_roi_acc": va_acc, "seed": seed, "bg_alpha": bg_alpha, "geom_dim": INTRINSIC_GEOM_DIM},
                best_ckpt,
            )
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
        print(f"ROI-v3 seed={seed} epoch {epoch + 1:02d}/{epochs}: train_acc={tr_acc:.4f} val_gt_roi_acc={va_acc:.4f} (best={best_acc:.4f})", flush=True)

    del model, tr_crops, va_crops
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_ckpt


def evaluate_fold_c_v3(
    pipeline,
    nms_audit,
    stage1_ckpt: Path,
    roi_ckpt: Path,
    data: Path,
    val_paths: dict[str, str],
    policy: str,
    device: str,
    eval_dir: Path,
    seed: int,
    bg_alpha: float = 0.35,
) -> dict:
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import ops
    from ultralytics.utils.metrics import box_iou
    from coffee_detector.auliya_mask2 import CommonMaskGridValidator
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    if ultralytics.__version__ != "8.4.210":
        raise RuntimeError(f"Expected Ultralytics 8.4.210, got {ultralytics.__version__}")

    dev = torch.device(f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu")
    roi_state = torch.load(roi_ckpt, map_location=dev, weights_only=False)
    roi_model = ROIFineGrainedClassifier(
        num_classes=NUM_CLASSES,
        pretrained=False,
        geom_dim=int(roi_state.get("geom_dim", INTRINSIC_GEOM_DIM)),
    ).to(dev)
    roi_model.load_state_dict(roi_state["model"])
    roi_model.eval()

    eval_dir.mkdir(parents=True, exist_ok=True)
    yolo_model = YOLO(str(stage1_ckpt), task="segment")
    head = yolo_model.model.model[-1]
    vclass = pipeline.validator_for(policy, capture=False, allowed=val_paths, expected_gt=None)

    clones = {}
    rule_records = {r: [] for r in ("STAGE1_TOP1", *EVAL_RULES)}
    rule_fp = {r: [] for r in ("STAGE1_TOP1", *EVAL_RULES)}
    seen_images = set()

    def _record_diag(rule_name: str, image: str, g: dict, pred: dict, validator_ref) -> None:
        gt_cls = g["cls"].detach().cpu().numpy().reshape(-1).astype(int)
        pred_cls = pred["cls"].detach().cpu().numpy().reshape(-1).astype(int)
        scores = pred["conf"].detach().cpu().numpy().reshape(-1)
        overlaps = box_iou(g["bboxes"], pred["bboxes"]).detach().cpu().numpy()
        pairs = pipeline.match(overlaps, scores, 0.25, 0.5)
        rule_fp[rule_name].append({"image": image, "unmatched_predictions": int(sum(scores >= 0.25) - len(pairs))})
        for i, c in enumerate(gt_cls):
            j = pairs.get(i)
            rule_records[rule_name].append(
                {
                    "image": image,
                    "gt_index": i,
                    "class_id": int(c),
                    "class_name": validator_ref.names[int(c)],
                    "primary18": int(c) not in REUSED_OBJECT_CLASSES,
                    "matched": j is not None,
                    "correct_class": bool(j is not None and c == pred_cls[j]),
                    "pred_class": int(pred_cls[j]) if j is not None else None,
                    "pred_conf": float(scores[j]) if j is not None else None,
                }
            )

    class ScaleInvTwoStageValidator(vclass):
        def init_metrics(self, mdl):
            super().init_metrics(mdl)
            for rule in EVAL_RULES:
                c = copy(self)
                c.metrics = deepcopy(self.metrics)
                c.confusion_matrix = deepcopy(self.confusion_matrix)
                c.jdict = []
                c.seen = 0
                clones[rule] = c

        def preprocess(self, batch):
            self._batch_meta = {
                "im_file": list(batch["im_file"]),
                "ori_shape": list(batch["ori_shape"]),
                "ratio_pad": list(batch["ratio_pad"]),
            }
            return super().preprocess(batch)

        def postprocess(self, preds):
            results = super().postprocess(preds)
            det_native = preds[0][0]
            raw_dict = preds[1]
            branch = raw_dict["one2one"] if "one2one" in raw_dict else raw_dict
            s21_all = branch["scores"].sigmoid().transpose(1, 2).float()
            is_dense = det_native.ndim == 3 and det_native.shape[1] >= 4 + NUM_CLASSES and det_native.shape[2] == s21_all.shape[1]
            topk_anchor_idx = None if is_dense else head.get_topk_index(s21_all, head.max_det)[2]

            self._stage1_s21 = []
            self._stage2_s21 = []
            self._eligible = []
            for si, pred in enumerate(results):
                s1_scores_21 = match_stage1_21_probs(
                    det_native_i=det_native[si],
                    s21_all_i=s21_all[si],
                    pred=pred,
                    conf_thres=float(self.args.conf),
                    max_det=int(self.args.max_det),
                    topk_anchor_idx_i=None if topk_anchor_idx is None else topk_anchor_idx[si],
                )
                eligible = torch.nonzero(pred["conf"] >= MIN_STAGE2_CONF, as_tuple=False).view(-1)
                self._stage1_s21.append(s1_scores_21)
                self._eligible.append(eligible)
                if not eligible.numel():
                    self._stage2_s21.append(s1_scores_21.new_zeros((0, NUM_CLASSES)))
                    continue

                im_file = self._batch_meta["im_file"][si]
                ori_shape = tuple(int(v) for v in self._batch_meta["ori_shape"][si])
                ratio_pad = self._batch_meta["ratio_pad"][si]
                bgr = cv2.imread(str(im_file))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                lb_boxes = pred["bboxes"][eligible].detach().cpu().numpy()
                orig_boxes = ops.scale_boxes(
                    self.input_hw,
                    pred["bboxes"][eligible].detach().clone(),
                    ori_shape,
                    ratio_pad=ratio_pad,
                ).cpu().numpy()
                lb_masks = pred["masks"][eligible].detach().cpu().numpy()

                crops, geoms = [], []
                for idx in range(len(orig_boxes)):
                    b_orig = tuple(float(v) for v in orig_boxes[idx, :4])
                    b_lb = tuple(float(v) for v in lb_boxes[idx, :4])
                    crops.append(
                        crop_mask_guided_roi_rgb(
                            rgb,
                            b_orig,
                            letterbox_mask=lb_masks[idx],
                            letterbox_box_xyxy=b_lb,
                            bg_alpha=bg_alpha,
                        )
                    )
                    geoms.append(
                        compute_intrinsic_mask_geom_features(
                            b_orig,
                            letterbox_mask=lb_masks[idx],
                            letterbox_box_xyxy=b_lb,
                        )
                    )

                crop_t = normalize_roi_batch(np.stack(crops, axis=0), dev)
                geom_t = torch.from_numpy(np.stack(geoms, axis=0)).to(dev)
                with torch.no_grad():
                    s2_probs = F.softmax(roi_model(crop_t, geom_t), dim=1).float()
                self._stage2_s21.append(s2_probs)
            return results

        def update_metrics(self, preds, batch):
            per_rule_preds = {r: [] for r in EVAL_RULES}
            for si, pred in enumerate(preds):
                path = str(Path(batch["im_file"][si]).resolve())
                if path not in val_paths:
                    raise RuntimeError(f"Unexpected Fold C val image: {path}")
                image = val_paths[path]
                if image in seen_images:
                    raise RuntimeError(f"Duplicate Fold C val image: {image}")
                seen_images.add(image)

                g = self._prepare_batch(si, batch)
                _record_diag("STAGE1_TOP1", image, g, pred, self)
                eligible = self._eligible[si]
                s1_sub = self._stage1_s21[si][eligible].to(device=dev, dtype=torch.float32) if eligible.numel() else None
                s2_sub = self._stage2_s21[si]

                for rule in EVAL_RULES:
                    if not eligible.numel():
                        per_rule_preds[rule].append(pred)
                        _record_diag(rule, image, g, pred, self)
                        continue
                    fused_conf, fused_cls = fuse_stage1_and_stage2_scores(s1_sub, s2_sub, rule)
                    q = dict(pred, cls=pred["cls"].clone(), conf=pred["conf"].clone())
                    q["cls"][eligible] = fused_cls.to(dtype=pred["cls"].dtype, device=pred["cls"].device)
                    q["conf"][eligible] = fused_conf.to(dtype=pred["conf"].dtype, device=pred["conf"].device)
                    per_rule_preds[rule].append(q)
                    _record_diag(rule, image, g, q, self)

            for rule in EVAL_RULES:
                CommonMaskGridValidator.update_metrics(clones[rule], per_rule_preds[rule], batch)
            return super().update_metrics(preds, batch)

    base_res = yolo_model.val(
        validator=ScaleInvTwoStageValidator,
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
        agnostic_nms=True,
        plots=False,
        save_txt=False,
        save_json=False,
        project=str(eval_dir),
        name="grid2_v3",
    )
    if len(seen_images) != FOLD_C_DEV_COUNTS["val"]:
        raise RuntimeError(f"Expected {FOLD_C_DEV_COUNTS['val']} Fold C val images, saw {len(seen_images)}")

    all_results = {"STAGE1_TOP1": _metrics(base_res)}
    for rule in EVAL_RULES:
        clone = clones[rule]
        clone.get_stats()
        clone.metrics.speed = {}
        all_results[rule] = _metrics(clone.metrics)

    base_df = pd.DataFrame(rule_records["STAGE1_TOP1"])
    base_df.to_csv(eval_dir / "stage1_top1_instances.csv", index=False)
    total_primary = int(base_df["primary18"].sum())
    total_local = int((base_df["primary18"] & base_df["class_id"].isin(LOCAL_IDS)).sum())

    rows = []
    per_class_rows = []
    for rule in ("STAGE1_TOP1", *EVAL_RULES):
        df = pd.DataFrame(rule_records[rule])
        primary = df[df["primary18"]]
        local = primary[primary["class_id"].isin(LOCAL_IDS)]
        m = all_results[rule]
        unm = int(sum(x["unmatched_predictions"] for x in rule_fp[rule]))
        if rule == "STAGE1_TOP1":
            rescue, damage = 0, 0
        else:
            df.to_csv(eval_dir / f"{rule}_instances.csv", index=False)
            t = nms_audit.summarize_transitions(base_df, df)
            rescue, damage = t["primary18"]["rescue"], t["primary18"]["damage"]
            for cls_name, ap in m["mask_ap_per_class"].items():
                per_class_rows.append(
                    {
                        "rule": rule,
                        "class_name": cls_name,
                        "stage1_top1_ap": all_results["STAGE1_TOP1"]["mask_ap_per_class"][cls_name],
                        "v3_ap": ap,
                        "delta_vs_top1_pp": 100.0 * (ap - all_results["STAGE1_TOP1"]["mask_ap_per_class"][cls_name]),
                    }
                )
        rows.append(
            {
                "seed": seed,
                "rule": rule,
                "policy": policy,
                "correct_local": int(local["correct_class"].sum()),
                "total_local": total_local,
                "correct_all": int(primary["correct_class"].sum()),
                "total_primary": total_primary,
                "unmatched_predictions": unm,
                "rescue_vs_top1": rescue,
                "damage_vs_top1": damage,
                **{k: m[k] for k in METRICS},
                **{f"delta_vs_top1_{k}_pp": 100.0 * (m[k] - all_results["STAGE1_TOP1"][k]) for k in METRICS},
            }
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(eval_dir / "fold_c_v3_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(eval_dir / "fold_c_v3_per_class_pp.csv", index=False)

    best_rule = max(EVAL_RULES, key=lambda r: all_results[r]["mask_map50_95_18"])
    report = {
        "protocol": ROI_V3_PROTOCOL,
        "arm": ROI_V3_ARM,
        "fold": "C",
        "seed": seed,
        "policy": policy,
        "bg_alpha": bg_alpha,
        "geom_dim": INTRINSIC_GEOM_DIM,
        "evaluation_split": "val",
        "training_executed": True,
        "test_images_accessed": False,
        "stage1_ckpt_sha256": _sha256(stage1_ckpt),
        "roi_v3_ckpt_sha256": _sha256(roi_ckpt),
        "roi_val_gt_acc": float(roi_state["val_gt_roi_acc"]),
        "best_val_rule": best_rule,
        "values": all_results,
        "summary_rows": rows,
    }
    (eval_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        df_out[
            [
                "seed",
                "rule",
                "correct_local",
                "correct_all",
                "unmatched_predictions",
                "rescue_vs_top1",
                "damage_vs_top1",
                "mask_map50_95_18",
                "bottom3_mask_ap50_95_18",
                "worst_mask_ap50_95_18",
                "box_map50_95_21",
            ]
        ].to_string(index=False),
        flush=True,
    )

    del yolo_model, roi_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--stage1-dir", type=Path, required=True, help="Completed Fold C Stage-1 folder containing weights/best.pt and validation_result.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bg-alpha", type=float, default=0.35)
    parser.add_argument("--policy", choices=("auto", "NONE", "ISO"), default="auto")
    parser.add_argument("--device", default="0")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    import sys

    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import auliya_agnostic_nms_audit as nms_audit

    pipeline, _ = nms_audit.load_pipeline()
    data, contract = validate_official_fold_c_dev(args.development)
    base = data.parent
    train_paths = [
        (base / line.strip()).resolve()
        for line in (base / "train.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_map = {
        str((base / line.strip()).resolve()): str((base / line.strip()).resolve().relative_to(base))
        for line in (base / "val.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    names = contract["names"]

    stage1_ckpt = args.stage1_dir / "weights" / "best.pt"
    if not stage1_ckpt.is_file():
        raise FileNotFoundError(f"Missing Stage-1 checkpoint: {stage1_ckpt}")
    policy = args.policy
    if policy == "auto":
        val_json = args.stage1_dir / "validation_result.json"
        if not val_json.is_file():
            raise FileNotFoundError(f"Missing Stage-1 validation_result.json for --policy auto: {val_json}")
        policy = json.loads(val_json.read_text(encoding="utf-8"))["selected_top1_policy"]
    print(f"Using Stage-1 checkpoint {stage1_ckpt} with policy={policy}", flush=True)

    arm_dir = args.output / f"seed_{args.seed}" / ROI_V3_ARM
    if args.eval_only:
        roi_ckpt = arm_dir / "best_roi_v3.pt"
        if not roi_ckpt.is_file():
            raise FileNotFoundError(f"Missing Stage-2 v3 checkpoint: {roi_ckpt}")
    else:
        roi_ckpt = train_scale_inv_roi_v3(
            train_paths=train_paths,
            val_paths=[Path(p) for p in sorted(val_map)],
            names=names,
            out_dir=arm_dir,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            bg_alpha=args.bg_alpha,
        )

    evaluate_fold_c_v3(
        pipeline=pipeline,
        nms_audit=nms_audit,
        stage1_ckpt=stage1_ckpt,
        roi_ckpt=roi_ckpt,
        data=data,
        val_paths=val_map,
        policy=policy,
        device=args.device,
        eval_dir=arm_dir / "evaluation_grid2",
        seed=args.seed,
        bg_alpha=args.bg_alpha,
    )


if __name__ == "__main__":
    main()
