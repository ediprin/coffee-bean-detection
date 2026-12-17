"""One-shot frozen evaluation on held-out Group C (420 V5 mixed-touching images) for Fold C v3."""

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
    INTRINSIC_GEOM_DIM,
    NUM_CLASSES,
    ROIFineGrainedClassifier,
    compute_intrinsic_mask_geom_features,
    crop_mask_guided_roi_rgb,
    fuse_stage1_and_stage2_scores,
    match_stage1_21_probs,
    normalize_roi_batch,
)
from coffee_detector.experiments.prepare_auliya_official_fold_c import (
    GROUP_C_COUNT,
    validate_group_c_test,
)

GROUP_C_EVAL_PROTOCOL = "auliya-group-c-oneshot-eval-v1"
ROI_V3_ARM = "TWO_STAGE_ROI_V3_SCALE_INV"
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
    ("V3_SEED0", "0"),
    ("V3_SEED1", "1"),
    ("V3_SEED2", "2"),
    ("V3_ENS3", "ens3"),
)


def resolve_verified_fold_c_checkpoints(stage1_dir: Path, roi_v3_root: Path) -> tuple[Path, str, str, dict[int, tuple[Path, str]], str]:
    """Verify Fold C Stage-1 & multi-seed Stage-2 v3 checkpoints against saved val summaries."""
    s1_ckpt = stage1_dir / "weights" / "best.pt"
    s1_val_json = stage1_dir / "validation_result.json"
    if not s1_ckpt.is_file() or not s1_val_json.is_file():
        raise FileNotFoundError(f"Missing Stage-1 checkpoint or validation_result.json in {stage1_dir}")
    s1_report = json.loads(s1_val_json.read_text(encoding="utf-8"))
    if s1_report.get("test_images_accessed") is not False:
        raise RuntimeError("Stage-1 summary must have test_images_accessed=False")
    s1_sha = _sha256(s1_ckpt)
    if s1_sha != s1_report["checkpoint_sha256"]:
        raise ValueError(f"Stage-1 SHA-256 mismatch vs validation_result.json: {s1_sha}")
    policy = str(s1_report["selected_top1_policy"])

    seed_ckpts: dict[int, tuple[Path, str]] = {}
    seed_best_rules = []
    for seed in (0, 1, 2):
        arm_dir = roi_v3_root / f"seed_{seed}" / ROI_V3_ARM
        ckpt = arm_dir / "best_roi_v3.pt"
        sum_json = arm_dir / "evaluation_grid2" / "summary.json"
        if not ckpt.is_file() or not sum_json.is_file():
            raise FileNotFoundError(f"Missing Stage-2 v3 seed_{seed} checkpoint or summary.json in {arm_dir}")
        rep = json.loads(sum_json.read_text(encoding="utf-8"))
        if rep.get("test_images_accessed") is not False or rep.get("stage1_ckpt_sha256") != s1_sha:
            raise ValueError(f"Seed {seed} v3 summary mismatch vs Stage-1 checkpoint")
        ckpt_sha = _sha256(ckpt)
        if ckpt_sha != rep["roi_v3_ckpt_sha256"]:
            raise ValueError(f"Seed {seed} best_roi_v3.pt SHA-256 mismatch vs summary.json")
        seed_ckpts[seed] = (ckpt, ckpt_sha)
        seed_best_rules.append(rep["best_val_rule"])
    return s1_ckpt, s1_sha, policy, seed_ckpts, seed_best_rules[0]


def _record_diag(records: list[dict], fp_rows: list[dict], image: str, g: dict, pred: dict, names: dict[int, str], match_fn, box_iou_fn) -> None:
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
                "primary18": int(c) not in REUSED_OBJECT_CLASSES,
                "matched": j is not None,
                "correct_class": bool(j is not None and c == pred_cls[j]),
                "pred_class": int(pred_cls[j]) if j is not None else None,
                "pred_conf": float(scores[j]) if j is not None else None,
            }
        )


def compute_seed_summary_rows(rows: list[dict], rule: str) -> list[dict]:
    seed_rows = [r for r in rows if r["condition"] in ("V3_SEED0", "V3_SEED1", "V3_SEED2")]
    if len(seed_rows) != 3:
        raise ValueError(f"Expected 3 V3_SEED rows, got {len(seed_rows)}")
    numeric_keys = [
        k
        for k in seed_rows[0]
        if k not in ("condition", "fusion_rule", "agnostic_nms") and isinstance(seed_rows[0][k], (int, float))
    ]
    mean_row = {"condition": "V3_SEEDS_MEAN", "fusion_rule": rule, "agnostic_nms": True}
    std_row = {"condition": "V3_SEEDS_STD", "fusion_rule": rule, "agnostic_nms": True}
    for k in numeric_keys:
        vals = [float(r[k]) for r in seed_rows]
        mean_row[k] = float(statistics.mean(vals))
        std_row[k] = float(statistics.stdev(vals))
    return [mean_row, std_row]


def run_group_c_eval(
    group_c_dir: Path,
    stage1_dir: Path,
    roi_v3_root: Path,
    output_dir: Path,
    device: str,
    rule_override: str | None = None,
    authorize_group_c_test: bool = False,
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

    data, contract = validate_group_c_test(group_c_dir)
    s1_ckpt, s1_sha, policy, seed_ckpts, val_best_rule = resolve_verified_fold_c_checkpoints(stage1_dir, roi_v3_root)
    frozen_rule = rule_override or val_best_rule

    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import auliya_agnostic_nms_audit as nms_audit

    pipeline, tool_hashes = nms_audit.load_pipeline()
    root = data.parent
    test_paths = {
        str((root / line.strip()).resolve()): str((root / line.strip()).resolve().relative_to(root))
        for line in (root / "test.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if len(test_paths) != GROUP_C_COUNT:
        raise RuntimeError(f"Expected {GROUP_C_COUNT} Group C paths, got {len(test_paths)}")

    preflight = {
        "protocol": GROUP_C_EVAL_PROTOCOL,
        "status": "PREFLIGHT_ONLY" if not authorize_group_c_test else "AUTHORIZED",
        "frozen_rule": frozen_rule,
        "policy": policy,
        "bg_alpha": BG_ALPHA,
        "held_out_group": "C",
        "held_out_count": len(test_paths),
        "stage1_sha256": s1_sha,
        "roi_v3_ckpt_sha256": {str(s): sha for s, (_, sha) in seed_ckpts.items()},
        "test_images_accessed": False,
    }
    if not authorize_group_c_test:
        return preflight

    if (output_dir / "group_c_summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed Group C evaluation: {output_dir / 'group_c_summary.json'}")
    output_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu")
    roi_models: dict[int, ROIFineGrainedClassifier] = {}
    for seed, (ckpt, _) in seed_ckpts.items():
        state = torch.load(ckpt, map_location=dev, weights_only=False)
        mdl = ROIFineGrainedClassifier(
            num_classes=NUM_CLASSES,
            pretrained=False,
            geom_dim=int(state.get("geom_dim", INTRINSIC_GEOM_DIM)),
        ).to(dev)
        mdl.load_state_dict(state["model"])
        mdl.eval()
        roi_models[seed] = mdl

    base_vclass = pipeline.validator_for(policy, capture=False, allowed=test_paths, expected_gt=None)
    base_records, base_fp, seen_base = [], [], set()

    class GroupCBaselineValidator(base_vclass):
        def update_metrics(self, preds, batch):
            for si, pred in enumerate(preds):
                path = str(Path(batch["im_file"][si]).resolve())
                image = test_paths[path]
                if image in seen_base:
                    raise RuntimeError(f"Duplicate Group C image: {image}")
                seen_base.add(image)
                g = self._prepare_batch(si, batch)
                _record_diag(base_records, base_fp, image, g, pred, self.names, pipeline.match, box_iou)
            return super().update_metrics(preds, batch)

    yolo_model = YOLO(str(s1_ckpt), task="segment")
    print(f"GROUP C ONE-SHOT PASS 1/2: STAGE1_BASELINE ({GROUP_C_COUNT} V5 images, policy={policy}, agnostic_nms=False)...", flush=True)
    res_baseline = yolo_model.val(
        validator=GroupCBaselineValidator,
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
    if len(seen_base) != GROUP_C_COUNT:
        raise RuntimeError(f"Expected {GROUP_C_COUNT} Group C images in Pass 1, saw {len(seen_base)}")

    head = yolo_model.model.model[-1]
    cond_names = ("STAGE1_TOP1", *(c for c, _ in TWO_STAGE_CONDITIONS))
    records_by_cond = {c: [] for c in cond_names}
    fp_by_cond = {c: [] for c in cond_names}
    clones = {}
    seen_top1 = set()

    class GroupCTwoStageValidator(base_vclass):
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
                    geoms.append(
                        compute_intrinsic_mask_geom_features(
                            b_orig,
                            letterbox_mask=lb_masks[idx],
                            letterbox_box_xyxy=b_lb,
                        )
                    )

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
                image = test_paths[path]
                if image in seen_top1:
                    raise RuntimeError(f"Duplicate Group C image: {image}")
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
                    fused_conf, fused_cls = fuse_stage1_and_stage2_scores(s1_sub, s2_map[key], frozen_rule)
                    q = dict(pred, cls=pred["cls"].clone(), conf=pred["conf"].clone())
                    q["cls"][eligible] = fused_cls.to(dtype=pred["cls"].dtype, device=pred["cls"].device)
                    q["conf"][eligible] = fused_conf.to(dtype=pred["conf"].dtype, device=pred["conf"].device)
                    per_cond_preds[cname].append(q)
                    _record_diag(records_by_cond[cname], fp_by_cond[cname], image, g, q, self.names, pipeline.match, box_iou)

            for cname, _ in TWO_STAGE_CONDITIONS:
                CommonMaskGridValidator.update_metrics(clones[cname], per_cond_preds[cname], batch)
            return super().update_metrics(preds, batch)

    print(f"GROUP C ONE-SHOT PASS 2/2: STAGE1_TOP1 + V3_SEED0/1/2 + V3_ENS3 (rule={frozen_rule})...", flush=True)
    res_top1 = yolo_model.val(
        validator=GroupCTwoStageValidator,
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
    if len(seen_top1) != GROUP_C_COUNT:
        raise RuntimeError(f"Expected {GROUP_C_COUNT} Group C images in Pass 2, saw {len(seen_top1)}")

    all_values = {"STAGE1_BASELINE": _metrics(res_baseline), "STAGE1_TOP1": _metrics(res_top1)}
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

    rows, per_class_rows = [], []
    for cond in ("STAGE1_BASELINE", *cond_names):
        df = pd.DataFrame(records_all[cond])
        df.to_csv(output_dir / f"{cond}_instances.csv", index=False)
        primary = df[df["primary18"]]
        local = primary[primary["class_id"].isin(LOCAL_IDS)]
        unm = int(sum(x["unmatched_predictions"] for x in fp_all[cond]))
        m = all_values[cond]
        rescue_t1, damage_t1 = (0, 0) if cond == "STAGE1_TOP1" else (
            nms_audit.summarize_transitions(base_top1_df, df)["primary18"]["rescue"],
            nms_audit.summarize_transitions(base_top1_df, df)["primary18"]["damage"],
        )
        rescue_bl, damage_bl = (0, 0) if cond == "STAGE1_BASELINE" else (
            nms_audit.summarize_transitions(base_bl_df, df)["primary18"]["rescue"],
            nms_audit.summarize_transitions(base_bl_df, df)["primary18"]["damage"],
        )
        rows.append(
            {
                "condition": cond,
                "fusion_rule": "none" if cond.startswith("STAGE1") else frozen_rule,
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

    summary_rows = rows + compute_seed_summary_rows(rows, frozen_rule)
    df_metrics = pd.DataFrame(summary_rows)
    df_metrics.to_csv(output_dir / "group_c_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(output_dir / "group_c_per_class_pp.csv", index=False)

    report = {
        "protocol": GROUP_C_EVAL_PROTOCOL,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": "test",
        "held_out_group": "C",
        "held_out_images_evaluated": GROUP_C_COUNT,
        "test_images_accessed": True,
        "training_executed": False,
        "frozen_rule": frozen_rule,
        "policy": policy,
        "bg_alpha": BG_ALPHA,
        "stage1_sha256": s1_sha,
        "roi_v3_ckpt_sha256": {str(s): sha for s, (_, sha) in seed_ckpts.items()},
        "tool_sha256": tool_hashes,
        "group_c_contract": contract,
        "counts": {"images": GROUP_C_COUNT, "all_annotations": total_all, "primary18": total_primary, "local_defect": total_local},
        "values": all_values,
        "summary_rows": summary_rows,
    }
    (output_dir / "group_c_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
    parser.add_argument("--group-c", type=Path, required=True)
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--roi-v3-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rule", default=None, help="Optional explicit frozen rule from Fold C val (default: seed_0 best_val_rule)")
    parser.add_argument("--device", default="0")
    parser.add_argument("--authorize-group-c-test", action="store_true")
    args = parser.parse_args()
    res = run_group_c_eval(
        group_c_dir=args.group_c,
        stage1_dir=args.stage1_dir,
        roi_v3_root=args.roi_v3_root,
        output_dir=args.output,
        device=args.device,
        rule_override=args.rule,
        authorize_group_c_test=args.authorize_group_c_test,
    )
    if not args.authorize_group_c_test:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
