"""One-shot frozen evaluation on held-out Group A (1,351 images) for TWO_STAGE_ROI_V2_MASK_FOCAL."""

from __future__ import annotations

import argparse
from copy import copy, deepcopy
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
from coffee_detector.auliya_roi_classifier import (
    NUM_CLASSES,
    ROIFineGrainedClassifier,
    compute_geom_features,
    crop_mask_guided_roi_rgb,
    fuse_stage1_and_stage2_scores,
    match_stage1_21_probs,
    normalize_roi_batch,
)
from coffee_detector.experiments.prepare_auliya_group_a_test import (
    GROUP_A_COUNT,
    validate_group_a_test,
)

GROUP_A_EVAL_PROTOCOL = "auliya-group-a-oneshot-eval-v1"
T1_HAAR_SHA = "a7bc86b802bdd4e7cdc506c5f8d2fb45735806dc826afa9d406ea103995e4cc2"
ROI_V2_ARM = "TWO_STAGE_ROI_V2_MASK_FOCAL"
ROI_V2_SHAS = {
    0: "1b838722515de918b7c7019359de67c9f2753a22172fe14fdcc2860397f0ba75",
    1: "3994d7562fc980b3fd5eb0a04b3c64cafd48a3c104422f9f0e1d181bdec2b63e",
    2: "cfbf20f0a5282dc5f538f45e53c418a0f02e0efc59734d08eb1dcbdb1aee23f9",
}
FROZEN_RULE = "lin_55"
BG_ALPHA = 0.35
MIN_STAGE2_CONF = 0.05
LOCAL_IDS = (0, 1, 2)
METRICS = (
    "mask_map50_95_18",
    "bottom3_mask_ap50_95_18",
    "worst_mask_ap50_95_18",
    "mask_ap95_18",
    "mask_map50_95_21",
    "box_map50_95_21",
)
TWO_STAGE_CONDITIONS = (
    ("V2_SEED0_LIN55", "0"),
    ("V2_SEED1_LIN55", "1"),
    ("V2_SEED2_LIN55", "2"),
    ("V2_ENS3_LIN55", "ens3"),
)


def verify_frozen_checkpoints(haar_ckpt: Path, roi_v2_root: Path) -> dict[int, Path]:
    """Verify exact SHA-256 checksums of frozen T1_HAAR and seed 0/1/2 Stage-2 v2 checkpoints."""
    if not haar_ckpt.is_file():
        raise FileNotFoundError(f"Missing frozen T1_HAAR checkpoint: {haar_ckpt}")
    if _sha256(haar_ckpt) != T1_HAAR_SHA:
        raise ValueError(f"T1_HAAR SHA-256 mismatch: {haar_ckpt}")

    seed_ckpts: dict[int, Path] = {}
    for seed, expected_sha in ROI_V2_SHAS.items():
        ckpt = roi_v2_root / f"seed_{seed}" / ROI_V2_ARM / "best_roi_v2.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing frozen Stage-2 v2 checkpoint for seed {seed}: {ckpt}")
        actual_sha = _sha256(ckpt)
        if actual_sha != expected_sha:
            raise ValueError(f"Stage-2 seed {seed} SHA-256 mismatch: got {actual_sha}, expected {expected_sha}")
        seed_ckpts[seed] = ckpt
    return seed_ckpts


def _record_diag(
    records: list[dict],
    fp_rows: list[dict],
    image: str,
    g: dict,
    pred: dict,
    names: dict[int, str],
    match_fn,
    box_iou_fn,
    reused_classes: tuple[int, ...] = REUSED_OBJECT_CLASSES,
) -> None:
    gt_cls = g["cls"].detach().cpu().numpy().reshape(-1).astype(int)
    pred_cls = pred["cls"].detach().cpu().numpy().reshape(-1).astype(int)
    scores = pred["conf"].detach().cpu().numpy().reshape(-1)
    overlaps = box_iou_fn(g["bboxes"], pred["bboxes"]).detach().cpu().numpy()
    pairs = match_fn(overlaps, scores, 0.25, 0.5)
    fp_rows.append({"image": image, "unmatched_predictions": int(sum(scores >= 0.25) - len(pairs))})
    for i, c in enumerate(gt_cls):
        j = pairs.get(i)
        records.append(
            {
                "image": image,
                "gt_index": i,
                "class_id": int(c),
                "class_name": names[int(c)],
                "primary18": int(c) not in reused_classes,
                "matched": j is not None,
                "correct_class": bool(j is not None and c == pred_cls[j]),
                "pred_class": int(pred_cls[j]) if j is not None else None,
                "pred_conf": float(scores[j]) if j is not None else None,
            }
        )


def compute_seed_summary_rows(rows: list[dict]) -> list[dict]:
    """Compute V2_SEEDS_MEAN and V2_SEEDS_STD aggregate rows from V2_SEED{0,1,2}_LIN55 rows."""
    seed_rows = [r for r in rows if r["condition"] in ("V2_SEED0_LIN55", "V2_SEED1_LIN55", "V2_SEED2_LIN55")]
    if len(seed_rows) != 3:
        raise ValueError(f"Expected 3 seed rows, got {len(seed_rows)}")
    numeric_keys = [
        k
        for k in seed_rows[0]
        if k not in ("condition", "fusion_rule", "agnostic_nms") and isinstance(seed_rows[0][k], (int, float))
    ]
    mean_row = {"condition": "V2_SEEDS_MEAN", "fusion_rule": FROZEN_RULE, "agnostic_nms": True}
    std_row = {"condition": "V2_SEEDS_STD", "fusion_rule": FROZEN_RULE, "agnostic_nms": True}
    for k in numeric_keys:
        vals = [float(r[k]) for r in seed_rows]
        mean_row[k] = float(statistics.mean(vals))
        std_row[k] = float(statistics.stdev(vals))
    return [mean_row, std_row]


def run_group_a_eval(
    group_a_dir: Path,
    haar_ckpt: Path,
    roi_v2_root: Path,
    output_dir: Path,
    device: str,
    authorize_group_a_test: bool = False,
) -> dict:
    import sys
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import ops
    from ultralytics.utils.metrics import box_iou
    from coffee_detector.auliya_mask2 import CommonMaskGridValidator
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    if ultralytics.__version__ != "8.4.210":
        raise RuntimeError(f"Expected Ultralytics 8.4.210, got {ultralytics.__version__}")

    data, contract = validate_group_a_test(group_a_dir)
    seed_ckpts = verify_frozen_checkpoints(haar_ckpt, roi_v2_root)

    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import auliya_agnostic_nms_audit as nms_audit

    pipeline, tool_hashes = nms_audit.load_pipeline()
    if pipeline.POLICIES["ISO"] != (0.12, 0.0, 0.5):
        raise ValueError("Frozen ISO inference policy mismatch")

    root = data.parent
    test_paths = {
        str((root / line.strip()).resolve()): str((root / line.strip()).resolve().relative_to(root))
        for line in (root / "test.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if len(test_paths) != GROUP_A_COUNT:
        raise RuntimeError(f"Expected {GROUP_A_COUNT} Group A paths, got {len(test_paths)}")

    preflight = {
        "protocol": GROUP_A_EVAL_PROTOCOL,
        "status": "PREFLIGHT_ONLY" if not authorize_group_a_test else "AUTHORIZED",
        "frozen_rule": FROZEN_RULE,
        "bg_alpha": BG_ALPHA,
        "held_out_group": "A",
        "held_out_count": len(test_paths),
        "t1_haar_sha256": T1_HAAR_SHA,
        "roi_v2_ckpt_sha256": ROI_V2_SHAS,
        "group_a_contract": contract,
        "test_images_accessed": False,
    }
    if not authorize_group_a_test:
        return preflight

    if (output_dir / "group_a_summary.json").exists():
        raise FileExistsError(
            f"Refusing to overwrite completed Group A one-shot evaluation: {output_dir / 'group_a_summary.json'}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu")
    roi_models: dict[int, ROIFineGrainedClassifier] = {}
    for seed, ckpt in seed_ckpts.items():
        state = torch.load(ckpt, map_location=dev, weights_only=False)
        mdl = ROIFineGrainedClassifier(num_classes=NUM_CLASSES, pretrained=False).to(dev)
        mdl.load_state_dict(state["model"])
        mdl.eval()
        roi_models[seed] = mdl

    base_vclass = pipeline.validator_for("ISO", capture=False, allowed=test_paths, expected_gt=None)

    # Pass 1: STAGE1_BASELINE (T1_HAAR + ISO, agnostic_nms=False)
    base_records: list[dict] = []
    base_fp: list[dict] = []
    seen_base: set[str] = set()

    class GroupABaselineValidator(base_vclass):
        def update_metrics(self, preds, batch):
            for si, pred in enumerate(preds):
                path = str(Path(batch["im_file"][si]).resolve())
                if path not in test_paths:
                    raise RuntimeError(f"Unexpected Group A test image: {path}")
                image = test_paths[path]
                if image in seen_base:
                    raise RuntimeError(f"Duplicate Group A test image: {image}")
                seen_base.add(image)
                g = self._prepare_batch(si, batch)
                _record_diag(base_records, base_fp, image, g, pred, self.names, pipeline.match, box_iou)
            return super().update_metrics(preds, batch)

    yolo_model = YOLO(str(haar_ckpt), task="segment")
    print("GROUP A ONE-SHOT PASS 1/2: STAGE1_BASELINE (1,351 images, agnostic_nms=False)...", flush=True)
    res_baseline = yolo_model.val(
        validator=GroupABaselineValidator,
        data=str(data),
        split="test",
        imgsz=640,
        mask_ratio=2,
        batch=4,
        workers=0,
        device=device,
        half=False,
        conf=0.001,
        iou=0.7,
        max_det=300,
        agnostic_nms=False,
        plots=False,
        save_txt=False,
        save_json=False,
        project=str(output_dir),
        name="pass1_baseline",
    )
    if len(seen_base) != GROUP_A_COUNT:
        raise RuntimeError(f"Expected {GROUP_A_COUNT} Group A images in Pass 1, saw {len(seen_base)}")

    # Pass 2: STAGE1_TOP1 + all 4 TWO_STAGE_ROI_V2_MASK_FOCAL lin_55 conditions in one shared Stage-1 pass
    head = yolo_model.model.model[-1]
    cond_names = ("STAGE1_TOP1", *(c for c, _ in TWO_STAGE_CONDITIONS))
    records_by_cond: dict[str, list[dict]] = {c: [] for c in cond_names}
    fp_by_cond: dict[str, list[dict]] = {c: [] for c in cond_names}
    clones = {}
    seen_top1: set[str] = set()

    class GroupATwoStageValidator(base_vclass):
        def init_metrics(self, mdl):
            super().init_metrics(mdl)
            for cname, _ in TWO_STAGE_CONDITIONS:
                c = copy(self)
                c.metrics = deepcopy(self.metrics)
                c.confusion_matrix = deepcopy(self.confusion_matrix)
                c.jdict = []
                c.seen = 0
                clones[cname] = c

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
            self._stage2_s21_by_key = []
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
                    self._stage2_s21_by_key.append({})
                    continue

                im_file = self._batch_meta["im_file"][si]
                ori_shape = tuple(int(v) for v in self._batch_meta["ori_shape"][si])
                ratio_pad = self._batch_meta["ratio_pad"][si]
                bgr = cv2.imread(str(im_file))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img_h, img_w = rgb.shape[:2]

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
                            bg_alpha=BG_ALPHA,
                        )
                    )
                    geoms.append(compute_geom_features(b_orig, img_w, img_h))

                crop_t = normalize_roi_batch(np.stack(crops, axis=0), dev)
                geom_t = torch.from_numpy(np.stack(geoms, axis=0)).to(dev)
                s2_map: dict[str, torch.Tensor] = {}
                with torch.no_grad():
                    for seed, mdl in roi_models.items():
                        s2_map[str(seed)] = F.softmax(mdl(crop_t, geom_t), dim=1).float()
                    s2_map["ens3"] = torch.stack([s2_map["0"], s2_map["1"], s2_map["2"]], dim=0).mean(dim=0)
                self._stage2_s21_by_key.append(s2_map)
            return results

        def update_metrics(self, preds, batch):
            per_cond_preds = {c: [] for c, _ in TWO_STAGE_CONDITIONS}
            for si, pred in enumerate(preds):
                path = str(Path(batch["im_file"][si]).resolve())
                if path not in test_paths:
                    raise RuntimeError(f"Unexpected Group A test image: {path}")
                image = test_paths[path]
                if image in seen_top1:
                    raise RuntimeError(f"Duplicate Group A test image: {image}")
                seen_top1.add(image)

                g = self._prepare_batch(si, batch)
                _record_diag(records_by_cond["STAGE1_TOP1"], fp_by_cond["STAGE1_TOP1"], image, g, pred, self.names, pipeline.match, box_iou)

                eligible = self._eligible[si]
                s1_sub = self._stage1_s21[si][eligible].to(device=dev, dtype=torch.float32) if eligible.numel() else None
                s2_map = self._stage2_s21_by_key[si]
                for cname, key in TWO_STAGE_CONDITIONS:
                    if not eligible.numel():
                        per_cond_preds[cname].append(pred)
                        _record_diag(records_by_cond[cname], fp_by_cond[cname], image, g, pred, self.names, pipeline.match, box_iou)
                        continue
                    fused_conf, fused_cls = fuse_stage1_and_stage2_scores(s1_sub, s2_map[key], FROZEN_RULE)
                    q = dict(pred, cls=pred["cls"].clone(), conf=pred["conf"].clone())
                    q["cls"][eligible] = fused_cls.to(dtype=pred["cls"].dtype, device=pred["cls"].device)
                    q["conf"][eligible] = fused_conf.to(dtype=pred["conf"].dtype, device=pred["conf"].device)
                    per_cond_preds[cname].append(q)
                    _record_diag(records_by_cond[cname], fp_by_cond[cname], image, g, q, self.names, pipeline.match, box_iou)

            for cname, _ in TWO_STAGE_CONDITIONS:
                CommonMaskGridValidator.update_metrics(clones[cname], per_cond_preds[cname], batch)
            return super().update_metrics(preds, batch)

    print("GROUP A ONE-SHOT PASS 2/2: STAGE1_TOP1 + V2_SEED0/1/2 + V2_ENS3 (1,351 images, lin_55)...", flush=True)
    res_top1 = yolo_model.val(
        validator=GroupATwoStageValidator,
        data=str(data),
        split="test",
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
        project=str(output_dir),
        name="pass2_two_stage",
    )
    if len(seen_top1) != GROUP_A_COUNT:
        raise RuntimeError(f"Expected {GROUP_A_COUNT} Group A images in Pass 2, saw {len(seen_top1)}")

    all_values = {
        "STAGE1_BASELINE": _metrics(res_baseline),
        "STAGE1_TOP1": _metrics(res_top1),
    }
    for cname, _ in TWO_STAGE_CONDITIONS:
        clone = clones[cname]
        clone.get_stats()
        clone.metrics.speed = {}
        all_values[cname] = _metrics(clone.metrics)

    records_all = {"STAGE1_BASELINE": base_records, **records_by_cond}
    fp_all = {"STAGE1_BASELINE": base_fp, **fp_by_cond}

    base_top1_df = pd.DataFrame(records_all["STAGE1_TOP1"])
    base_bl_df = pd.DataFrame(records_all["STAGE1_BASELINE"])
    total_all = int(len(base_top1_df))
    total_primary = int(base_top1_df["primary18"].sum())
    total_local = int((base_top1_df["primary18"] & base_top1_df["class_id"].isin(LOCAL_IDS)).sum())

    rows: list[dict] = []
    per_class_rows: list[dict] = []
    for cond in ("STAGE1_BASELINE", *cond_names):
        df = pd.DataFrame(records_all[cond])
        df.to_csv(output_dir / f"{cond}_instances.csv", index=False)
        primary = df[df["primary18"]]
        local = primary[primary["class_id"].isin(LOCAL_IDS)]
        unm = int(sum(x["unmatched_predictions"] for x in fp_all[cond]))
        m = all_values[cond]
        if cond == "STAGE1_TOP1":
            rescue_t1, damage_t1 = 0, 0
        else:
            t1 = nms_audit.summarize_transitions(base_top1_df, df)
            rescue_t1, damage_t1 = t1["primary18"]["rescue"], t1["primary18"]["damage"]
        if cond == "STAGE1_BASELINE":
            rescue_bl, damage_bl = 0, 0
        else:
            tb = nms_audit.summarize_transitions(base_bl_df, df)
            rescue_bl, damage_bl = tb["primary18"]["rescue"], tb["primary18"]["damage"]

        rows.append(
            {
                "condition": cond,
                "fusion_rule": "none" if cond.startswith("STAGE1") else FROZEN_RULE,
                "agnostic_nms": cond != "STAGE1_BASELINE",
                "correct_local": int(local["correct_class"].sum()),
                "total_local": total_local,
                "correct_all": int(primary["correct_class"].sum()),
                "total_primary": total_primary,
                "total_annotations": total_all,
                "unmatched_predictions": unm,
                "rescue_vs_top1": rescue_t1,
                "damage_vs_top1": damage_t1,
                "rescue_vs_baseline": rescue_bl,
                "damage_vs_baseline": damage_bl,
                **{k: m[k] for k in METRICS},
                **{f"delta_vs_top1_{k}_pp": 100.0 * (m[k] - all_values["STAGE1_TOP1"][k]) for k in METRICS},
                **{f"delta_vs_baseline_{k}_pp": 100.0 * (m[k] - all_values["STAGE1_BASELINE"][k]) for k in METRICS},
            }
        )
        for cls_name, ap in m["mask_ap_per_class"].items():
            per_class_rows.append(
                {
                    "condition": cond,
                    "class_name": cls_name,
                    "mask_ap": ap,
                    "stage1_top1_ap": all_values["STAGE1_TOP1"]["mask_ap_per_class"][cls_name],
                    "stage1_baseline_ap": all_values["STAGE1_BASELINE"]["mask_ap_per_class"][cls_name],
                    "delta_vs_top1_pp": 100.0 * (ap - all_values["STAGE1_TOP1"]["mask_ap_per_class"][cls_name]),
                    "delta_vs_baseline_pp": 100.0 * (ap - all_values["STAGE1_BASELINE"]["mask_ap_per_class"][cls_name]),
                }
            )

    summary_rows = rows + compute_seed_summary_rows(rows)
    df_metrics = pd.DataFrame(summary_rows)
    df_metrics.to_csv(output_dir / "group_a_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(output_dir / "group_a_per_class_pp.csv", index=False)

    report = {
        "protocol": GROUP_A_EVAL_PROTOCOL,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": "test",
        "held_out_group": "A",
        "held_out_images_evaluated": GROUP_A_COUNT,
        "test_images_accessed": True,
        "training_executed": False,
        "frozen_rule": FROZEN_RULE,
        "bg_alpha": BG_ALPHA,
        "t1_haar_sha256": T1_HAAR_SHA,
        "roi_v2_ckpt_sha256": ROI_V2_SHAS,
        "tool_sha256": tool_hashes,
        "group_a_contract": contract,
        "counts": {"images": GROUP_A_COUNT, "all_annotations": total_all, "primary18": total_primary, "local_defect": total_local},
        "values": all_values,
        "summary_rows": summary_rows,
    }
    (output_dir / "group_a_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        df_metrics[
            [
                "condition",
                "correct_local",
                "correct_all",
                "unmatched_predictions",
                "rescue_vs_top1",
                "damage_vs_top1",
                "mask_map50_95_18",
                "bottom3_mask_ap50_95_18",
                "worst_mask_ap50_95_18",
                "mask_ap95_18",
                "box_map50_95_21",
            ]
        ].to_string(index=False),
        flush=True,
    )

    del yolo_model
    for mdl in roi_models.values():
        del mdl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-a", type=Path, required=True, help="Staged Group A test directory from prepare_auliya_group_a_test")
    parser.add_argument("--haar", type=Path, required=True, help="Frozen T1_HAAR weights/best.pt")
    parser.add_argument("--roi-v2-root", type=Path, required=True, help="Experiments dir containing seed_{0,1,2}/TWO_STAGE_ROI_V2_MASK_FOCAL/best_roi_v2.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--authorize-group-a-test", action="store_true", help="Explicitly unlock the single-shot held-out Group A test pass")
    args = parser.parse_args()

    res = run_group_a_eval(
        group_a_dir=args.group_a,
        haar_ckpt=args.haar,
        roi_v2_root=args.roi_v2_root,
        output_dir=args.output,
        device=args.device,
        authorize_group_a_test=args.authorize_group_a_test,
    )
    if not args.authorize_group_a_test:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
