"""Option 2 Stage-1: Multi-scale HAAR_MASK2 training and validation on official Fold C dev (A+B)."""

from __future__ import annotations

import argparse
from copy import copy
import gc
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pandas as pd
import torch

from coffee_detector.analysis.auliya_robusta_preflight import REUSED_OBJECT_CLASSES, _sha256
from coffee_detector.experiments.prepare_auliya_official_fold_c import (
    FOLD_C_DEV_COUNTS,
    validate_official_fold_c_dev,
)

FOLD_C_S1_ARM = "HAAR_MASK2_FOLD_C_MS"
FOLD_C_S1_PROTOCOL = "auliya-official-fold-c-haar-mask2-ms-v1"
LOCAL_IDS = (0, 1, 2)
EVAL_MODES = (
    ("NONE_BASELINE", "NONE", False),
    ("NONE_SAME_ANCHOR_TOP1", "NONE", True),
    ("ISO_BASELINE", "ISO", False),
    ("ISO_SAME_ANCHOR_TOP1", "ISO", True),
)
METRICS = (
    "mask_map50_95_18",
    "bottom3_mask_ap50_95_18",
    "worst_mask_ap50_95_18",
    "mask_ap95_18",
    "box_map50_95_21",
)


def _fold_c_schedule(seed: int, epochs: int) -> dict:
    return {
        "epochs": epochs,
        "patience": 25,
        "imgsz": 640,
        "batch": 16,
        "workers": 4,
        "seed": seed,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "weight_decay": 0.0005,
        "cos_lr": True,
        "hsv_h": 0.015,
        "hsv_s": 0.45,
        "hsv_v": 0.30,
        "translate": 0.12,
        "scale": 0.50,
        "perspective": 0.0005,
        "mosaic": 0.50,
        "fliplr": 0.5,
        "mixup": 0.0,
        "mask_ratio": 2,
        "deterministic": True,
        "multi_scale": 0.0,
    }


def _load_pipeline():
    import sys

    tools_dir = Path(__file__).resolve().parent
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import auliya_agnostic_nms_audit as nms_audit

    return nms_audit.load_pipeline()


def _check_fold_c_dataset(root: Path):
    data, contract = validate_official_fold_c_dev(root)
    base = data.parent
    paths = {
        role: {
            str((base / line.strip()).resolve()): str((base / line.strip()).resolve().relative_to(base))
            for line in (base / f"{role}.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for role in ("train", "val")
    }
    if len(paths["train"]) != FOLD_C_DEV_COUNTS["train"] or len(paths["val"]) != FOLD_C_DEV_COUNTS["val"]:
        raise RuntimeError("Unexpected Fold C dev split sizes")
    if set(paths["train"]) & set(paths["val"]):
        raise RuntimeError("Overlap between Fold C train and val paths")
    return data, contract, paths["train"], paths["val"]


def _trainer_class(allowed_val: dict[str, str], allowed_train: dict[str, str]):
    from ultralytics.models.yolo.segment import SegmentationTrainer
    from coffee_detector.auliya_mask2 import HaarMask2Model, prototypes_at_grid

    class FoldCStage1Trainer(SegmentationTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = HaarMask2Model(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
            model = self.set_model_names_for_load(model)
            if weights is not None:
                model.load(weights)
            model.frequency_arm = FOLD_C_S1_ARM
            return model

        def preprocess_batch(self, batch):
            paths = {str(Path(p).resolve()) for p in batch["im_file"]}
            if not paths <= set(allowed_train):
                raise RuntimeError("Unexpected training image outside Fold C train list")
            return super().preprocess_batch(batch)

        def get_validator(self):
            from copy import copy as _copy
            from ultralytics.models.yolo.segment import SegmentationValidator

            args = _copy(self.args)
            args.mask_ratio = 4
            self.loss_names = ("box_loss", "seg_loss", "cls_loss", "dfl_loss") if not hasattr(self, "loss_names") else self.loss_names

            class CheckedVal(SegmentationValidator):
                def preprocess(self_v, batch):
                    paths = {str(Path(p).resolve()) for p in batch["im_file"]}
                    if not paths <= set(allowed_val):
                        raise RuntimeError("Unexpected validation image outside Fold C val list")
                    batch = super().preprocess(batch)
                    self_v._hw = tuple(batch["img"].shape[-2:])
                    return batch

                def postprocess(self_v, preds):
                    if isinstance(preds[0], tuple):
                        det, proto = preds[0]
                        preds = (det, prototypes_at_grid(proto, self_v._hw, self_v.args.mask_ratio))
                    return super().postprocess(preds)

            return CheckedVal(self.test_loader, save_dir=self.save_dir, args=args, _callbacks=self.callbacks)

    return FoldCStage1Trainer, HaarMask2Model


def preflight(weights: Path, data: Path, seed: int, device: str) -> None:
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from coffee_detector.auliya_mask2 import HaarMask2Model
    from coffee_detector.experiments.run_auliya_official_frequency import _ensure_runtime

    _ensure_runtime(weights)
    source = YOLO(str(weights), task="segment").model
    names = json.loads((data.parent / "official_fold_c_contract.json").read_text(encoding="utf-8"))["names"]
    tr = object.__new__(HaarMask2Model)
    tr.data = {"nc": 21, "channels": 3, "names": dict(enumerate(names))}
    tr.args = SimpleNamespace(cls_remap=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = HaarMask2Model(source.yaml, nc=21, ch=3, verbose=False).to("cpu")
        model.load(source)
    dev = f"cuda:{device}" if device.isdecimal() and torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    model.args = get_cfg(overrides={"task": "segment", "mask_ratio": 2})
    model.train()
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
    loss, _ = model(batch)
    if not torch.isfinite(loss).all():
        raise RuntimeError(f"Non-finite preflight loss: {loss}")
    loss.sum().backward()
    if model.model[-1].proto.detail.weight.grad is None:
        raise RuntimeError("Missing MASK2 proto detail gradient")
    del model, loss
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"PASS Fold C Stage-1 preflight: Ultralytics {ultralytics.__version__}", flush=True)


def evaluate_val_modes(
    pipeline,
    checkpoint: Path,
    data: Path,
    val_paths: dict[str, str],
    device: str,
    eval_dir: Path,
) -> dict:
    from ultralytics import YOLO
    from ultralytics.utils.metrics import box_iou
    from coffee_detector.experiments.compare_auliya_mask2 import _metrics

    eval_dir.mkdir(parents=True, exist_ok=True)
    values = {}
    for mode_name, policy, agnostic in EVAL_MODES:
        folder = eval_dir / mode_name
        folder.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(checkpoint), task="segment")
        base_vclass = pipeline.validator_for(policy, capture=False, allowed=val_paths, expected_gt=None)
        records = []
        fp_rows = []
        seen = set()

        class Capture(base_vclass):
            def update_metrics(self, preds, batch):
                for si, p in enumerate(preds):
                    path = str(Path(batch["im_file"][si]).resolve())
                    image = val_paths[path]
                    if image in seen:
                        raise RuntimeError(f"Duplicate val image: {image}")
                    seen.add(image)
                    g = self._prepare_batch(si, batch)
                    gt = g["cls"].detach().cpu().numpy().reshape(-1).astype(int)
                    pred_cls = p["cls"].detach().cpu().numpy().reshape(-1).astype(int)
                    scores = p["conf"].detach().cpu().numpy().reshape(-1)
                    overlaps = box_iou(g["bboxes"], p["bboxes"]).detach().cpu().numpy()
                    pairs = pipeline.match(overlaps, scores, 0.25, 0.5)
                    fp_rows.append({"image": image, "unmatched_predictions": int(sum(scores >= 0.25) - len(pairs))})
                    for i, c in enumerate(gt):
                        j = pairs.get(i)
                        records.append(
                            {
                                "image": image,
                                "gt_index": i,
                                "class_id": int(c),
                                "class_name": self.names[int(c)],
                                "primary18": int(c) not in REUSED_OBJECT_CLASSES,
                                "matched": j is not None,
                                "correct_class": bool(j is not None and c == pred_cls[j]),
                                "pred_class": int(pred_cls[j]) if j is not None else None,
                                "pred_conf": float(scores[j]) if j is not None else None,
                            }
                        )
                return super().update_metrics(preds, batch)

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
        if len(seen) != FOLD_C_DEV_COUNTS["val"]:
            raise RuntimeError(f"Expected {FOLD_C_DEV_COUNTS['val']} Fold C val images, saw {len(seen)}")
        m = _metrics(metrics)
        df = pd.DataFrame(records)
        primary = df[df["primary18"]]
        local = primary[primary["class_id"].isin(LOCAL_IDS)]
        m.update(
            mode=mode_name,
            policy=policy,
            agnostic_nms=agnostic,
            correct_local=int(local["correct_class"].sum()),
            total_local=int(len(local)),
            correct_all=int(primary["correct_class"].sum()),
            total_primary=int(len(primary)),
            unmatched_predictions=int(sum(x["unmatched_predictions"] for x in fp_rows)),
        )
        df.to_csv(folder / "instances_grid2.csv", index=False)
        pd.DataFrame(fp_rows).to_csv(folder / "unmatched_grid2.csv", index=False)
        values[mode_name] = m
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"FOLD C VAL {mode_name}: mAP18={m['mask_map50_95_18']*100:.2f}% "
            f"AP95={m['mask_ap95_18']*100:.2f}% local={m['correct_local']}/{m['total_local']} "
            f"primary={m['correct_all']}/{m['total_primary']} unmatched={m['unmatched_predictions']}",
            flush=True,
        )
    return values


def train_and_eval(
    development: Path,
    weights: Path,
    output: Path,
    work: Path,
    seed: int,
    epochs: int,
    device: str,
    authorize_training: bool,
    eval_only: bool,
) -> dict:
    import ultralytics
    from ultralytics import YOLO
    from coffee_detector.experiments.run_auliya_official_frequency import WEIGHTS_SHA256
    from coffee_detector.experiments.run_auliya_robusta_frequency import _publish_file, _restore_results, _write_json

    pipeline, _ = _load_pipeline()
    data, contract, train_paths, val_paths = _check_fold_c_dataset(development)

    if not eval_only:
        preflight(weights, data, seed, device)
    if not authorize_training and not eval_only:
        print("PREFLIGHT ONLY: pass --authorize-training to train or --eval-only to evaluate.", flush=True)
        return {"status": "PREFLIGHT_ONLY"}

    sched = _fold_c_schedule(seed, epochs)
    folder = output / f"seed_{seed}" / FOLD_C_S1_ARM
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "weights").mkdir(exist_ok=True)
    last, best = folder / "weights/last.pt", folder / "weights/best.pt"
    marker = folder / "run_contract.json"
    progress = folder / "progress.json"

    run_contract = {
        "protocol": FOLD_C_S1_PROTOCOL,
        "arm": FOLD_C_S1_ARM,
        "fold": "C",
        "seed": seed,
        "schedule": sched,
        "pretrained_sha256": WEIGHTS_SHA256,
        "development_contract_sha256": _sha256(data.parent / "official_fold_c_contract.json"),
        "ultralytics": ultralytics.__version__,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(int(device)) if device.isdecimal() and torch.cuda.is_available() else "cpu",
    }
    run_contract = json.loads(json.dumps(run_contract))

    if not eval_only:
        lock = folder / ".active_run"
        with lock.open("x", encoding="utf-8") as f:
            f.write("Only one active training session per Fold C Stage-1 seed.\n")
        try:
            if marker.exists():
                if json.loads(marker.read_text(encoding="utf-8")) != run_contract:
                    raise RuntimeError("Run contract mismatch on resume")
            else:
                if any(p.exists() for p in (last, best, progress)):
                    raise RuntimeError("Found orphaned files without run_contract.json")
                _write_json(marker, run_contract)

            local = work / "runs" / f"seed_{seed}" / FOLD_C_S1_ARM
            local_last, local_best = local / "weights/last.pt", local / "weights/best.pt"
            local_last.parent.mkdir(parents=True, exist_ok=True)
            state = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else {}
            if state:
                for src, dst in ((last, local_last), (best, local_best)):
                    if _sha256(src) != state[f"{src.stem}_sha256"]:
                        raise RuntimeError(f"Checksum mismatch for {src}")
                    shutil.copyfile(src, dst)
                model = YOLO(str(local_last), task="segment")
                _restore_results(local / "results.csv", model.ckpt.get("train_results", {}))
            else:
                model = YOLO(str(weights), task="segment")

            if not state.get("training_complete", False):
                best_sha = state.get("best_sha256")
                trainer_cls, _ = _trainer_class(val_paths, train_paths)

                def publish(trainer):
                    nonlocal best_sha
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
                    print(f"{FOLD_C_S1_ARM} seed={seed} saved epoch {trainer.epoch + 1}/{sched['epochs']}", flush=True)

                model.add_callback("on_model_save", publish)
                model.train(
                    trainer=trainer_cls,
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
        raise RuntimeError("Fold C Stage-1 training is incomplete")

    values = evaluate_val_modes(pipeline, best, data, val_paths, device, folder / "evaluation_grid2")
    best_top1_mode = max(("NONE_SAME_ANCHOR_TOP1", "ISO_SAME_ANCHOR_TOP1"), key=lambda m: values[m]["mask_map50_95_18"])
    rows = [
        {
            "seed": seed,
            "mode": mode_name,
            "policy": policy,
            "agnostic_nms": agnostic,
            "correct_local": values[mode_name]["correct_local"],
            "total_local": values[mode_name]["total_local"],
            "correct_all": values[mode_name]["correct_all"],
            "total_primary": values[mode_name]["total_primary"],
            "unmatched_predictions": values[mode_name]["unmatched_predictions"],
            **{k: values[mode_name][k] for k in METRICS},
        }
        for mode_name, policy, agnostic in EVAL_MODES
    ]
    pd.DataFrame(rows).to_csv(folder / "fold_c_stage1_metrics.csv", index=False)
    report = {
        "protocol": FOLD_C_S1_PROTOCOL,
        "fold": "C",
        "evaluation_split": "val",
        "test_images_accessed": False,
        "seed": seed,
        "checkpoint_sha256": _sha256(best),
        "selected_top1_policy": values[best_top1_mode]["policy"],
        "selected_top1_mode": best_top1_mode,
        "run_contract": run_contract,
        "values": values,
    }
    (folder / "validation_result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--device", default="0")
    parser.add_argument("--authorize-training", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    train_and_eval(
        development=args.development,
        weights=args.weights,
        output=args.output,
        work=args.work,
        seed=args.seed,
        epochs=args.epochs,
        device=args.device,
        authorize_training=args.authorize_training,
        eval_only=args.eval_only,
    )


if __name__ == "__main__":
    main()
