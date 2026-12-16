"""Class-agnostic suppression audit on frozen T1_HAAR + ISO (official Fold A val only)."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import torch


PROTOCOL = "auliya-agnostic-nms-audit-v1"
T1_HAAR_SHA = "a7bc86b802bdd4e7cdc506c5f8d2fb45735806dc826afa9d406ea103995e4cc2"
AP_TOLERANCE = 0.001  # 0.10 percentage points, inclusive
LOCAL_IDS = (0, 1, 2)
MIN_CONF = 0.25
METRICS = (
    "mask_map50_95_18",
    "bottom3_mask_ap50_95_18",
    "worst_mask_ap50_95_18",
    "mask_ap95_18",
    "box_map50_95_21",
)
CONDITIONS = (
    ("BASELINE", False, None),
    ("SAME_ANCHOR_TOP1", True, None),
    ("BOX_NMS_IOU70", True, 0.70),
    ("BOX_NMS_IOU50", True, 0.50),
)

TOOLS = Path(__file__).resolve().parent
EVIDENCE = TOOLS.parent / "docs/evidence/auliya-experiments-2026-12-16"
CROSSED_METRICS = EVIDENCE / "auliya-train-inference-crossed-v1/20261216T053631089852Z/crossed_metrics.csv"


def load_pipeline():
    """Load the pinned Fold A frequency training helpers without modifying them."""
    aliases = {
        "complementarity_audit": "auliya_complementarity_audit",
        "controlled_cue_v1": "auliya_controlled_cue_intervention",
        "directional_selectivity_v2": "auliya_directional_selectivity_v2",
        "frequency_angular_response_surface": "auliya_frequency_angular_response_surface",
        "frequency_attenuation_training": "auliya_frequency_attenuation_training",
    }
    hashes = {}
    for short, full in aliases.items():
        source = TOOLS / f"{full}.py"
        hashes[full] = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if short not in sys.modules:
            spec = importlib.util.spec_from_file_location(short, source)
            module = importlib.util.module_from_spec(spec)
            sys.modules[short] = module
            spec.loader.exec_module(module)
    return sys.modules["frequency_attenuation_training"], hashes


def apply_class_agnostic_box_nms(
    pred: dict[str, torch.Tensor],
    iou_threshold: float,
    min_conf_diag: float = MIN_CONF,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Suppress overlapping predictions across all classes on one image."""
    from ultralytics.utils.nms import TorchNMS

    boxes = pred["bboxes"]
    scores = pred["conf"]
    n = int(boxes.shape[0])
    if n <= 1:
        return pred, 0, 0
    keep = TorchNMS.nms(boxes.float(), scores.float(), float(iou_threshold))
    kept_mask = torch.zeros(n, dtype=torch.bool, device=boxes.device)
    kept_mask[keep] = True
    suppressed_mask = ~kept_mask
    suppressed_total = int(suppressed_mask.sum().item())
    suppressed_ge_diag = int((suppressed_mask & (scores >= min_conf_diag)).sum().item())
    filtered = {
        key: value[keep] if isinstance(value, torch.Tensor) and value.shape[0] == n else value
        for key, value in pred.items()
    }
    return filtered, suppressed_total, suppressed_ge_diag


def summarize_transitions(
    baseline_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    local_ids: tuple[int, ...] = LOCAL_IDS,
) -> dict[str, dict[str, int]]:
    """Compute rescue/damage counts between two paired instances_grid2 tables."""
    key = ["image", "gt_index", "class_id"]
    merged = baseline_df[key + ["primary18", "correct_class", "matched"]].merge(
        candidate_df[key + ["correct_class", "matched"]],
        on=key,
        validate="one_to_one",
        suffixes=("_base", "_cand"),
    )
    if len(merged) != len(baseline_df):
        raise RuntimeError(f"Row mismatch in paired transitions: {len(merged)} vs {len(baseline_df)}")

    def _count(sub: pd.DataFrame) -> dict[str, int]:
        counts = Counter()
        for row in sub.itertuples(index=False):
            was = bool(row.correct_class_base)
            now = bool(row.correct_class_cand)
            label = (
                "both_correct"
                if was and now
                else "both_wrong"
                if not was and not now
                else "rescue"
                if now
                else "damage"
            )
            counts[label] += 1
        return {k: int(counts[k]) for k in ("both_correct", "both_wrong", "rescue", "damage")}

    primary = merged[merged["primary18"]]
    local = primary[primary["class_id"].isin(local_ids)]
    return {
        "all_376": _count(merged),
        "primary18": _count(primary),
        "local_defect": _count(local),
    }


def _expected_t1_iso() -> dict[str, float]:
    with CROSSED_METRICS.open(newline="", encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["training_arm"] == "T1_HAAR" and r["inference_policy"] == "ISO"
        ]
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 T1_HAAR/ISO row in {CROSSED_METRICS}, got {len(rows)}")
    row = rows[0]
    return {
        **{k: float(row[k]) for k in METRICS},
        "correct_all": int(row["correct_all"]),
        "correct_local": int(row["correct_local"]),
        "unmatched_predictions": int(row["unmatched_predictions"]),
    }


def _evaluate_condition(
    pipeline,
    checkpoint: Path,
    data: Path,
    val_paths: dict[str, str],
    gt_signatures: dict[str, str],
    device: str,
    folder: Path,
    name: str,
    head_agnostic: bool,
    box_nms_iou: float | None,
) -> tuple[dict, pd.DataFrame]:
    from ultralytics import YOLO
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    folder.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(checkpoint), task="segment")
    base_validator = pipeline.validator_for("ISO", capture=True, allowed=val_paths, expected_gt=gt_signatures)
    holder = []

    class AgnosticAuditValidator(base_validator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.suppressed_total = 0
            self.suppressed_ge_025 = 0
            holder.append(self)

        def postprocess(self, preds):
            results = super().postprocess(preds)
            if box_nms_iou is None:
                return results
            filtered = []
            for pred in results:
                kept, sup_all, sup_025 = apply_class_agnostic_box_nms(pred, box_nms_iou, MIN_CONF)
                self.suppressed_total += sup_all
                self.suppressed_ge_025 += sup_025
                filtered.append(kept)
            return filtered

    metrics = model.val(
        validator=AgnosticAuditValidator,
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
        agnostic_nms=head_agnostic,
        plots=False,
        save_txt=False,
        save_json=False,
        project=str(folder),
        name="grid2",
    )
    values = _metrics(metrics)
    validator = holder[-1]
    df = pd.DataFrame(validator.instance_rows)
    primary = df[df["primary18"]]
    local = primary[primary["class_id"].isin(LOCAL_IDS)]
    if len(df) != 376 or len(primary) != 302 or len(local) != 70 or validator.gt_signatures != gt_signatures:
        raise RuntimeError(f"Validation coverage mismatch in {name}")

    values.update(
        condition=name,
        head_agnostic_nms=head_agnostic,
        box_nms_iou=box_nms_iou,
        correct_all=int(primary["correct_class"].sum()),
        correct_local=int(local["correct_class"].sum()),
        unmatched_predictions=int(sum(x["unmatched_predictions"] for x in validator.fp_rows)),
        suppressed_rows_total=int(validator.suppressed_total),
        suppressed_rows_ge_025=int(validator.suppressed_ge_025),
    )
    df.to_csv(folder / "instances_grid2.csv", index=False)
    pd.DataFrame(validator.fp_rows).to_csv(folder / "unmatched_grid2.csv", index=False)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return values, df


def run(development: Path, haar: Path, gt_path: Path, out: Path, device: str) -> dict:
    import ultralytics
    from coffee_detector.analysis.auliya_robusta_preflight import _sha256

    if ultralytics.__version__ != "8.4.210":
        raise RuntimeError(f"Expected Ultralytics 8.4.210, got {ultralytics.__version__}")
    if _sha256(haar) != T1_HAAR_SHA:
        raise ValueError(f"Checkpoint SHA mismatch for T1_HAAR: {haar}")

    pipeline, hashes = load_pipeline()
    if pipeline.POLICIES["ISO"] != (0.12, 0.0, 0.5):
        raise ValueError("Frozen ISO policy changed")

    data, _, val_paths = pipeline.check_dataset(development)
    gt_signatures = json.loads(gt_path.read_text(encoding="utf-8"))
    if set(gt_signatures) != set(val_paths.values()):
        raise RuntimeError("GT fingerprints do not match official Fold A val paths")

    out.mkdir(parents=True, exist_ok=True)
    expected = _expected_t1_iso()
    results = {}
    dfs = {}
    summary_rows = []

    for name, head_agnostic, box_nms_iou in CONDITIONS:
        print(f"EVALUATING {name} (head_agnostic={head_agnostic}, box_nms_iou={box_nms_iou})", flush=True)
        values, df = _evaluate_condition(
            pipeline=pipeline,
            checkpoint=haar,
            data=data,
            val_paths=val_paths,
            gt_signatures=gt_signatures,
            device=device,
            folder=out / name,
            name=name,
            head_agnostic=head_agnostic,
            box_nms_iou=box_nms_iou,
        )
        results[name] = values
        dfs[name] = df

    base = results["BASELINE"]
    drift_pp = {k: 100.0 * (base[k] - expected[k]) for k in METRICS}
    reproduced = (
        all(abs(v) <= 100.0 * AP_TOLERANCE for v in drift_pp.values())
        and base["correct_all"] == expected["correct_all"]
        and base["correct_local"] == expected["correct_local"]
        and base["unmatched_predictions"] == expected["unmatched_predictions"]
    )

    transitions = {}
    per_class_rows = []
    base_ap = base["mask_ap_per_class"]
    for name, _, _ in CONDITIONS:
        row = {
            "condition": name,
            "head_agnostic_nms": results[name]["head_agnostic_nms"],
            "box_nms_iou": results[name]["box_nms_iou"],
            "correct_local": results[name]["correct_local"],
            "correct_all": results[name]["correct_all"],
            "unmatched_predictions": results[name]["unmatched_predictions"],
            "suppressed_rows_total": results[name]["suppressed_rows_total"],
            "suppressed_rows_ge_025": results[name]["suppressed_rows_ge_025"],
            **{k: results[name][k] for k in METRICS},
            **{f"delta_{k}_pp": 100.0 * (results[name][k] - base[k]) for k in METRICS},
        }
        if name != "BASELINE":
            t = summarize_transitions(dfs["BASELINE"], dfs[name])
            transitions[name] = t
            row["primary18_rescue"] = t["primary18"]["rescue"]
            row["primary18_damage"] = t["primary18"]["damage"]
            row["local_rescue"] = t["local_defect"]["rescue"]
            row["local_damage"] = t["local_defect"]["damage"]
            for cls_name, ap in results[name]["mask_ap_per_class"].items():
                per_class_rows.append(
                    {
                        "condition": name,
                        "class_name": cls_name,
                        "baseline_ap": base_ap[cls_name],
                        "candidate_ap": ap,
                        "delta_pp": 100.0 * (ap - base_ap[cls_name]),
                    }
                )
        else:
            row["primary18_rescue"] = 0
            row["primary18_damage"] = 0
            row["local_rescue"] = 0
            row["local_damage"] = 0
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(out / "nms_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(out / "per_class_delta_pp.csv", index=False)

    report = {
        "protocol": PROTOCOL,
        "evaluation_split": "val",
        "validation_images": len(val_paths),
        "training_executed": False,
        "test_images_accessed": False,
        "checkpoint_sha256": T1_HAAR_SHA,
        "inherited_code_sha256": hashes,
        "runtime": {
            "device": device,
            "torch": str(torch.__version__),
            "ultralytics": ultralytics.__version__,
            "gpu_name": torch.cuda.get_device_name(int(device)) if device.isdecimal() and torch.cuda.is_available() else "cpu",
        },
        "historical_t1_iso_reproduced": reproduced,
        "historical_drift_pp": drift_pp,
        "values": results,
        "transitions_vs_baseline": transitions,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"historical_t1_iso_reproduced": reproduced, "historical_drift_pp": drift_pp, "summary": summary_rows}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("development", "haar", "gt", "output"):
        parser.add_argument(f"--{param}", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run(args.development, args.haar, args.gt, args.output.resolve(), args.device)


if __name__ == "__main__":
    main()
