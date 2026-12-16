"""Train and evaluate HAAR_MASK2_SUPCON_DETACHED on official Fold A development only (multi-seed ready)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pandas as pd
import torch

from coffee_detector.auliya_mask2 import HaarMask2Model
from coffee_detector.auliya_supcon_detached import (
    SUPCON_DETACHED_ARM,
    SUPCON_DETACHED_CONTRACT,
    SUPCON_DETACHED_PROTOCOL,
    HaarMask2DetachedSupConModel,
)

LOCAL_IDS = (0, 1, 2)
METRICS = (
    "mask_map50_95_18",
    "bottom3_mask_ap50_95_18",
    "worst_mask_ap50_95_18",
    "mask_ap95_18",
    "box_map50_95_21",
)
EVAL_MODES = (
    ("NONE_BASELINE", "NONE", False),
    ("NONE_SAME_ANCHOR_TOP1", "NONE", True),
    ("ISO_BASELINE", "ISO", False),
    ("ISO_SAME_ANCHOR_TOP1", "ISO", True),
)


def _detached_trainer_class(allowed_val: dict[str, str], allowed_train: dict[str, str]):
    from coffee_detector.experiments.run_auliya_official_frequency import trainer_for

    base = trainer_for("HAAR_MASK2")

    class DetachedSupConTrainer(base):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = HaarMask2DetachedSupConModel(
                cfg,
                nc=self.data["nc"],
                ch=self.data["channels"],
                verbose=verbose,
            )
            model = self.set_model_names_for_load(model)
            if weights is not None:
                model.load(weights)
            model.supcon_contract = SUPCON_DETACHED_CONTRACT
            return model

        def preprocess_batch(self, batch):
            paths = {str(Path(p).resolve()) for p in batch["im_file"]}
            if not paths <= set(allowed_train):
                raise RuntimeError("Unexpected training image outside official Fold A train list")
            return super().preprocess_batch(batch)

        def get_validator(self):
            validator = super().get_validator()
            orig_preprocess = validator.preprocess

            def checked_preprocess(batch):
                paths = {str(Path(p).resolve()) for p in batch["im_file"]}
                if not paths <= set(allowed_val):
                    raise RuntimeError("Unexpected validation image outside official Fold A val list")
                return orig_preprocess(batch)

            validator.preprocess = checked_preprocess
            return validator

    return DetachedSupConTrainer


def preflight(weights: Path, data: Path, seed: int, device: str) -> None:
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from coffee_detector.experiments.run_auliya_official_frequency import _ensure_runtime

    _ensure_runtime(weights)
    source = YOLO(str(weights), task="segment").model
    names = json.loads((data.parent / "official_fold_contract.json").read_text(encoding="utf-8"))["names"]

    def build(cls):
        tr = object.__new__(cls)
        tr.data = {"nc": 21, "channels": 3, "names": dict(enumerate(names))}
        tr.args = SimpleNamespace(cls_remap=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(source.yaml, nc=21, ch=3, verbose=False)
            model = model.to("cpu")
            model.load(source)
        return model

    ref = build(HaarMask2Model).eval()
    cand = build(HaarMask2DetachedSupConModel)
    ref_sd, cand_sd = ref.state_dict(), cand.state_dict()
    if cand_sd.keys() != ref_sd.keys() or not all(torch.equal(cand_sd[k], v) for k, v in ref_sd.items()):
        raise RuntimeError("HaarMask2DetachedSupConModel initial weights diverge from HaarMask2Model")

    dev = f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu"
    cand = cand.to(dev)
    cand.args = get_cfg(overrides={"task": "segment", "mask_ratio": 2})
    cand.train()
    x = torch.rand(2, 3, 96, 128, device=dev) * 0.7 + 0.15
    masks = torch.zeros((2, 48, 64), dtype=torch.uint8, device=dev)
    masks[0, 8:32, 12:44] = 1
    masks[1, 14:40, 20:52] = 1
    batch = {
        "img": x,
        "batch_idx": torch.tensor([0, 1], device=dev),
        "cls": torch.tensor([[0.0], [1.0]], device=dev),
        "bboxes": torch.tensor([[0.4375, 0.4167, 0.5, 0.5], [0.5625, 0.5625, 0.5, 0.5]], device=dev),
        "masks": masks,
        "sem_masks": masks.clone(),
    }
    loss, _ = cand(batch)
    if not torch.isfinite(loss).all():
        raise RuntimeError(f"Non-finite synthetic training loss: {loss}")
    loss.sum().backward()
    head = cand.model[-1]
    if head.cv3[0][0][0].conv.weight.grad is None or head.one2one_cv3[0][0][0].conv.weight.grad is None:
        raise RuntimeError("Missing cv3 detached SupCon gradient")
    if head.proto.detail.weight.grad is None or torch.count_nonzero(head.proto.detail.weight.grad) == 0:
        raise RuntimeError("Zero MASK2 prototype gradient")
    del ref, cand, loss
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"PASS preflight: Ultralytics {ultralytics.__version__}, detached SupCon + MASK2 grads OK", flush=True)


def evaluate_four_modes(
    pipeline,
    checkpoint: Path,
    data: Path,
    val_paths: dict[str, str],
    gt_signatures: dict[str, str],
    device: str,
    eval_dir: Path,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    from ultralytics import YOLO
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    eval_dir.mkdir(parents=True, exist_ok=True)
    values = {}
    dfs = {}
    for mode_name, policy, agnostic in EVAL_MODES:
        folder = eval_dir / mode_name
        folder.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(checkpoint), task="segment")
        vclass = pipeline.validator_for(policy, capture=True, allowed=val_paths, expected_gt=gt_signatures)
        holder = []

        class Capture(vclass):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                holder.append(self)

        metrics = model.val(
            validator=Capture,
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
            policy=policy,
            agnostic_nms=agnostic,
            correct_all=int(primary["correct_class"].sum()),
            correct_local=int(local["correct_class"].sum()),
            local_class_correct={str(int(c)): int(g["correct_class"].sum()) for c, g in local.groupby("class_id")},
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
            f"AP95={m['mask_ap95_18']*100:.2f}% "
            f"local={m['correct_local']}/70 primary={m['correct_all']}/302 "
            f"unmatched={m['unmatched_predictions']}",
            flush=True,
        )
    return values, dfs


def train_and_evaluate(
    pipeline,
    nms_audit,
    development: Path,
    weights: Path,
    gt_path: Path,
    output: Path,
    work: Path,
    seed: int,
    device: str,
    authorize_training: bool,
    eval_only: bool,
    t1_eval_dir: Path | None,
) -> dict:
    import ultralytics
    from ultralytics import YOLO
    from coffee_detector.analysis.auliya_robusta_preflight import _sha256
    from coffee_detector.experiments.run_auliya_official_frequency import SCHEDULE, WEIGHTS_SHA256
    from coffee_detector.experiments.run_auliya_robusta_frequency import _publish_file, _restore_results, _write_json

    data, train_paths, val_paths = pipeline.check_dataset(development)
    gt_signatures = json.loads(gt_path.read_text(encoding="utf-8"))
    if set(gt_signatures) != set(val_paths.values()):
        raise RuntimeError("GT fingerprints do not match official Fold A val list")

    if not eval_only:
        preflight(weights, data, seed, device)
    if not authorize_training and not eval_only:
        print("PREFLIGHT ONLY: pass --authorize-training to train or --eval-only to evaluate.", flush=True)
        return {"status": "PREFLIGHT_ONLY"}

    sched = {**SCHEDULE, "mask_ratio": 2, "seed": seed, "deterministic": True, "multi_scale": 0.0}
    folder = output / f"seed_{seed}" / SUPCON_DETACHED_ARM
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "weights").mkdir(exist_ok=True)
    last, best = folder / "weights/last.pt", folder / "weights/best.pt"
    marker = folder / "run_contract.json"
    progress = folder / "progress.json"
    result = folder / "validation_result.json"

    contract = {
        "protocol": SUPCON_DETACHED_PROTOCOL,
        "arm": SUPCON_DETACHED_ARM,
        "frontend": "HAAR",
        "supcon": SUPCON_DETACHED_CONTRACT,
        "seed": seed,
        "schedule": sched,
        "pretrained_sha256": WEIGHTS_SHA256,
        "development_sha256": pipeline.CONTRACT_SHA,
        "ultralytics": ultralytics.__version__,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(int(device)) if device.isdecimal() and torch.cuda.is_available() else "cpu",
    }
    contract = json.loads(json.dumps(contract))

    if not eval_only:
        lock = folder / ".active_run"
        with lock.open("x", encoding="utf-8") as f:
            f.write("Only one active training session per arm/seed.\n")
        try:
            if marker.exists():
                saved_contract = json.loads(marker.read_text(encoding="utf-8"))
                if saved_contract != contract:
                    raise RuntimeError("Run contract changed vs existing marker")
            else:
                if any(p.exists() for p in (last, best, progress, result)):
                    raise RuntimeError("Found orphaned files without run_contract.json")
                _write_json(marker, contract)

            local = work / "runs" / f"seed_{seed}" / SUPCON_DETACHED_ARM
            local_last, local_best = local / "weights/last.pt", local / "weights/best.pt"
            local_last.parent.mkdir(parents=True, exist_ok=True)
            state = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else {}
            if last.exists() != bool(state) or best.exists() != bool(state):
                raise RuntimeError("Incomplete checkpoint publication state")

            if state:
                for src, dst in ((last, local_last), (best, local_best)):
                    if _sha256(src) != state[f"{src.stem}_sha256"]:
                        raise RuntimeError(f"Checksum mismatch for {src}")
                    shutil.copyfile(src, dst)
                model = YOLO(str(local_last), task="segment")
                ck = model.ckpt
                if getattr(model.model, "frequency_arm", None) != SUPCON_DETACHED_ARM:
                    raise RuntimeError("Checkpoint frequency_arm mismatch")
                if ck["epoch"] + 1 != state["epoch"] or ck.get("optimizer") is None:
                    raise RuntimeError("Invalid resume optimizer/epoch state")
                _restore_results(local / "results.csv", ck.get("train_results", {}))
            else:
                if local_last.exists() or local_best.exists():
                    raise RuntimeError("Unidentified local checkpoint")
                model = YOLO(str(weights), task="segment")

            if not state.get("training_complete", False):
                best_sha = state.get("best_sha256")

                def publish(trainer):
                    nonlocal best_sha
                    if getattr(trainer.ema.ema, "frequency_arm", None) != SUPCON_DETACHED_ARM:
                        raise RuntimeError("Model frequency_arm changed")
                    _publish_file(trainer.last, last)
                    if trainer.best_fitness == trainer.fitness or best_sha is None:
                        _publish_file(trainer.best, best)
                        best_sha = _sha256(trainer.best)
                    _publish_file(trainer.csv, folder / "results.csv")
                    _write_json(
                        progress,
                        {
                            "epoch": trainer.epoch + 1,
                            "maximum_epochs": sched["epochs"],
                            "training_complete": bool(trainer.stop),
                            "last_sha256": _sha256(last),
                            "best_sha256": best_sha,
                        },
                    )
                    print(f"{SUPCON_DETACHED_ARM} seed={seed} saved epoch {trainer.epoch + 1}/{sched['epochs']}", flush=True)

                model.add_callback("on_model_save", publish)
                model.train(
                    trainer=_detached_trainer_class(val_paths, train_paths),
                    data=str(data),
                    save_dir=str(local),
                    resume=str(local_last) if state else False,
                    device=device,
                    plots=False,
                    **sched,
                )
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            lock.unlink(missing_ok=True)

    state = json.loads(progress.read_text(encoding="utf-8"))
    if not state.get("training_complete") or _sha256(best) != state["best_sha256"]:
        raise RuntimeError("Training not cleanly completed for evaluation")

    eval_values, eval_dfs = evaluate_four_modes(
        pipeline=pipeline,
        checkpoint=best,
        data=data,
        val_paths=val_paths,
        gt_signatures=gt_signatures,
        device=device,
        eval_dir=folder / "evaluation_grid2",
    )

    summary_rows = []
    for mode_name, policy, agnostic in EVAL_MODES:
        m = eval_values[mode_name]
        summary_rows.append(
            {
                "seed": seed,
                "arm": SUPCON_DETACHED_ARM,
                "mode": mode_name,
                "policy": policy,
                "agnostic_nms": agnostic,
                "correct_local": m["correct_local"],
                "correct_all": m["correct_all"],
                "unmatched_predictions": m["unmatched_predictions"],
                **{k: m[k] for k in METRICS},
            }
        )

    comparisons = {}
    per_class_rows = []
    if t1_eval_dir is not None:
        t1_summary_path = t1_eval_dir / "summary.json"
        if t1_summary_path.is_file():
            t1_report = json.loads(t1_summary_path.read_text(encoding="utf-8"))
            mapping = {
                "ISO_BASELINE": ("BASELINE", t1_eval_dir / "BASELINE/instances_grid2.csv"),
                "ISO_SAME_ANCHOR_TOP1": ("SAME_ANCHOR_TOP1", t1_eval_dir / "SAME_ANCHOR_TOP1/instances_grid2.csv"),
            }
            for cand_mode, (t1_key, t1_csv) in mapping.items():
                if t1_key in t1_report.get("values", {}) and t1_csv.is_file():
                    t1_vals = t1_report["values"][t1_key]
                    t1_df = pd.read_csv(t1_csv)
                    trans = nms_audit.summarize_transitions(t1_df, eval_dfs[cand_mode])
                    delta_pp = {k: 100.0 * (eval_values[cand_mode][k] - t1_vals[k]) for k in METRICS}
                    comparisons[cand_mode] = {
                        "reference": f"T1_HAAR_{t1_key}",
                        "delta_pp": delta_pp,
                        "correct_all_delta": eval_values[cand_mode]["correct_all"] - t1_vals["correct_all"],
                        "correct_local_delta": eval_values[cand_mode]["correct_local"] - t1_vals["correct_local"],
                        "unmatched_delta": eval_values[cand_mode]["unmatched_predictions"] - t1_vals["unmatched_predictions"],
                        "transitions": trans,
                    }
                    for cls_name, ap in eval_values[cand_mode]["mask_ap_per_class"].items():
                        per_class_rows.append(
                            {
                                "mode": cand_mode,
                                "class_name": cls_name,
                                "t1_ap": t1_vals["mask_ap_per_class"][cls_name],
                                "supcon_detached_ap": ap,
                                "delta_pp": 100.0 * (ap - t1_vals["mask_ap_per_class"][cls_name]),
                            }
                        )

    pd.DataFrame(summary_rows).to_csv(folder / "supcon_detached_metrics.csv", index=False)
    if per_class_rows:
        pd.DataFrame(per_class_rows).to_csv(folder / "supcon_detached_vs_t1_per_class_pp.csv", index=False)

    payload = {
        "run_contract": contract,
        "checkpoint_sha256": _sha256(best),
        "completed_epochs": state["epoch"],
        "evaluation_split": "val",
        "test_images_accessed": False,
        "grid2_modes": eval_values,
        "comparisons_vs_t1_haar": comparisons,
    }
    _write_json(result, payload)
    print(json.dumps({"completed_epochs": state["epoch"], "summary": summary_rows, "comparisons": comparisons}, indent=2), flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("development", "weights", "gt", "output", "work"):
        parser.add_argument(f"--{param}", type=Path, required=True)
    parser.add_argument("--t1-eval-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--device", default="0")
    parser.add_argument("--authorize-training", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    import sys

    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import auliya_agnostic_nms_audit as nms_audit

    pipeline, _ = nms_audit.load_pipeline()
    train_and_evaluate(
        pipeline=pipeline,
        nms_audit=nms_audit,
        development=args.development,
        weights=args.weights,
        gt_path=args.gt,
        output=args.output,
        work=args.work,
        seed=args.seed,
        device=args.device,
        authorize_training=args.authorize_training,
        eval_only=args.eval_only,
        t1_eval_dir=args.t1_eval_dir,
    )


if __name__ == "__main__":
    main()
