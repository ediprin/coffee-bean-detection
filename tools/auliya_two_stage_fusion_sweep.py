"""Fast single-pass 14-point fusion weight & gating sweep on frozen T1_HAAR+ISO and Stage-2 ROI."""

from __future__ import annotations

import argparse
from copy import copy, deepcopy
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from coffee_detector.auliya_mask2 import CommonMaskGridValidator
from coffee_detector.auliya_roi_classifier import (
    NUM_CLASSES,
    ROIFineGrainedClassifier,
    compute_geom_features,
    crop_roi_rgb,
    fuse_stage1_and_stage2_scores,
    match_stage1_21_probs,
    normalize_roi_batch,
)

PROTOCOL = "auliya-two-stage-fusion-sweep-v1"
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
SWEEP_RULES = (
    "lin_25",
    "lin_35",
    "lin_40",
    "lin_45",
    "lin_50",
    "lin_55",
    "lin_65",
    "poe_35",
    "poe_45",
    "poe_50",
    "logit_35",
    "logit_45",
    "gated_70_lin_50",
    "gated_60_lin_50",
)


def run_sweep(
    pipeline,
    nms_audit,
    development: Path,
    haar_ckpt: Path,
    roi_ckpt: Path,
    gt_path: Path,
    out_dir: Path,
    device: str,
) -> dict:
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import ops
    from ultralytics.utils.metrics import box_iou
    from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    if ultralytics.__version__ != "8.4.210":
        raise RuntimeError(f"Expected Ultralytics 8.4.210, got {ultralytics.__version__}")
    if _sha256(haar_ckpt) != T1_HAAR_SHA:
        raise ValueError(f"T1_HAAR checkpoint SHA mismatch: {haar_ckpt}")

    data, _, val_paths = pipeline.check_dataset(development)
    gt_signatures = json.loads(gt_path.read_text(encoding="utf-8"))
    if set(gt_signatures) != set(val_paths.values()):
        raise RuntimeError("GT fingerprints do not match official Fold A val list")

    dev = torch.device(f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu")
    roi_state = torch.load(roi_ckpt, map_location=dev, weights_only=False)
    roi_model = ROIFineGrainedClassifier(num_classes=NUM_CLASSES, pretrained=False).to(dev)
    roi_model.load_state_dict(roi_state["model"])
    roi_model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(haar_ckpt), task="segment")
    head = model.model.model[-1]
    vclass = pipeline.validator_for("ISO", capture=False, allowed=val_paths, expected_gt=gt_signatures)

    clones = {}
    rule_records = {r: [] for r in ("STAGE1_TOP1", *SWEEP_RULES)}
    rule_fp = {r: [] for r in ("STAGE1_TOP1", *SWEEP_RULES)}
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
            row = {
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
            rule_records[rule_name].append(row)

    class SweepValidator(vclass):
        def init_metrics(self, mdl):
            super().init_metrics(mdl)
            for rule in SWEEP_RULES:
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
                self._stage2_s21.append(s2_probs)
            return results

        def update_metrics(self, preds, batch):
            per_rule_preds = {r: [] for r in SWEEP_RULES}
            for si, pred in enumerate(preds):
                path = str(Path(batch["im_file"][si]).resolve())
                if path not in val_paths:
                    raise RuntimeError(f"Unexpected validation image: {path}")
                image = val_paths[path]
                if image in seen_images:
                    raise RuntimeError(f"Duplicate validation image: {image}")
                seen_images.add(image)

                g = self._prepare_batch(si, batch)
                gt_cls = g["cls"].detach().cpu().numpy().reshape(-1).astype(int)
                gt_b = g["bboxes"].detach().cpu().numpy()
                gt_m = g["masks"].detach().cpu().numpy().astype(bool)
                sig = hashlib_sha(gt_cls, gt_b, gt_m)
                if gt_signatures[image] != sig:
                    raise RuntimeError(f"GT signature drift: {image}")

                _record_diag("STAGE1_TOP1", image, g, pred, self)
                eligible = self._eligible[si]
                s1_sub = self._stage1_s21[si][eligible].to(device=dev, dtype=torch.float32) if eligible.numel() else None
                s2_sub = self._stage2_s21[si]

                for rule in SWEEP_RULES:
                    if not eligible.numel():
                        per_rule_preds[rule].append(pred)
                        _record_diag(rule, image, g, pred, self)
                        continue
                    fused_conf, fused_cls = fuse_stage1_and_stage2_scores(s1_sub, s2_sub, rule)
                    q = dict(
                        pred,
                        cls=pred["cls"].clone(),
                        conf=pred["conf"].clone(),
                    )
                    q["cls"][eligible] = fused_cls.to(dtype=pred["cls"].dtype, device=pred["cls"].device)
                    q["conf"][eligible] = fused_conf.to(dtype=pred["conf"].dtype, device=pred["conf"].device)
                    per_rule_preds[rule].append(q)
                    _record_diag(rule, image, g, q, self)

            for rule in SWEEP_RULES:
                CommonMaskGridValidator.update_metrics(clones[rule], per_rule_preds[rule], batch)
            return super().update_metrics(preds, batch)

    def hashlib_sha(gt_cls, gt_b, gt_m) -> str:
        import hashlib

        return hashlib.sha256(gt_cls.tobytes() + gt_b.tobytes() + gt_m.tobytes()).hexdigest()

    base_res = model.val(
        validator=SweepValidator,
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
        project=str(out_dir),
        name="grid2_sweep",
    )

    if len(seen_images) != 119:
        raise RuntimeError(f"Expected 119 validation images, saw {len(seen_images)}")

    all_results = {"STAGE1_TOP1": _metrics(base_res)}
    for rule in SWEEP_RULES:
        clone = clones[rule]
        clone.get_stats()
        clone.metrics.speed = {}
        all_results[rule] = _metrics(clone.metrics)

    base_df = pd.DataFrame(rule_records["STAGE1_TOP1"])
    rows = []
    for rule in ("STAGE1_TOP1", *SWEEP_RULES):
        df = pd.DataFrame(rule_records[rule])
        primary = df[df["primary18"]]
        local = primary[primary["class_id"].isin(LOCAL_IDS)]
        m = all_results[rule]
        unm = int(sum(x["unmatched_predictions"] for x in rule_fp[rule]))
        if rule == "STAGE1_TOP1":
            rescue, damage = 0, 0
        else:
            t = nms_audit.summarize_transitions(base_df, df)
            rescue, damage = t["primary18"]["rescue"], t["primary18"]["damage"]
        rows.append(
            {
                "rule": rule,
                "correct_local": int(local["correct_class"].sum()),
                "correct_all": int(primary["correct_class"].sum()),
                "unmatched_predictions": unm,
                "rescue_vs_top1": rescue,
                "damage_vs_top1": damage,
                **{k: m[k] for k in METRICS},
                **{f"delta_vs_top1_{k}_pp": 100.0 * (m[k] - all_results["STAGE1_TOP1"][k]) for k in METRICS},
            }
        )

    df_out = pd.DataFrame(rows).sort_values(["mask_map50_95_18", "correct_all"], ascending=[False, False])
    df_out.to_csv(out_dir / "fusion_sweep_metrics.csv", index=False)
    report = {
        "protocol": PROTOCOL,
        "evaluation_split": "val",
        "training_executed": False,
        "test_images_accessed": False,
        "t1_haar_sha256": T1_HAAR_SHA,
        "roi_ckpt_sha256": _sha256(roi_ckpt),
        "values": all_results,
        "sweep_table": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(df_out[["rule", "correct_local", "correct_all", "unmatched_predictions", "rescue_vs_top1", "damage_vs_top1", "mask_map50_95_18", "bottom3_mask_ap50_95_18", "worst_mask_ap50_95_18", "box_map50_95_21"]].to_string(index=False), flush=True)

    del model, roi_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("development", "haar", "roi", "gt", "output"):
        parser.add_argument(f"--{param}", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    import sys

    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import auliya_agnostic_nms_audit as nms_audit

    pipeline, _ = nms_audit.load_pipeline()
    run_sweep(
        pipeline=pipeline,
        nms_audit=nms_audit,
        development=args.development,
        haar_ckpt=args.haar,
        roi_ckpt=args.roi,
        gt_path=args.gt,
        out_dir=args.output.resolve(),
        device=args.device,
    )


if __name__ == "__main__":
    main()
