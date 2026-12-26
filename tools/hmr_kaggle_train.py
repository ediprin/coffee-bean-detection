"""One isolated Kaggle job. Preserve the T1 schedule and ROI v2 recipe across pauses."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import ultralytics
from hmr_abc_gpu import (
    ARM,
    EXPECTED,
    FILES,
    ROI,
    SEEDS,
    checked_file,
    checked_pipeline,
    checkpoint,
    development,
    folder,
    gpu,
    roi_model,
    score,
    task,
    v2,
    verify_checkpoint,
)
from hmr_kaggle_data import AUDIT
from hmr_kaggle_transfer import KINDS, TOTAL, atomic, check, digest, note, package
from torch.utils.data import DataLoader
from torchvision.models import ConvNeXt_Tiny_Weights
from ultralytics import YOLO


class Pause(Exception):
    """The in-progress job has a verified output checkpoint."""


def save_atomic(path, data):
    tmp = path.with_suffix(".saving")
    torch.save(data, tmp)
    tmp.replace(path)


def training_state():
    state = np.random.get_state()
    return {
        "py": random.getstate(),
        "cpu": torch.get_rng_state(),
        "numpy": (state[0], state[1].tolist(), *state[2:]),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_state(state):
    random.setstate(state["py"])
    torch.set_rng_state(state["cpu"].cpu())
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def roi_epochs(model, train_loader, val_loader, weights, dev, out, job, callback):
    """Same loss, optimizer, validation selection and scheduler as train_masked_roi_v2."""
    epochs = job["training"]["epochs"]
    seed = job["seed"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    criterion = v2.ClassBalancedFocalLoss(
        weight=weights, gamma=1.5, label_smoothing=0.03
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    last = out / "last_roi_v2.pt"
    best = out / FILES["roi"]
    log = out / "roi_v2_training_log.csv"
    start = 0
    history = []
    peak = -1.0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        check(
            state["job"] == job
            and best.is_file()
            and state["best_sha"] == digest(best),
            "Wrong ROI resume state",
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start = state["epoch"] + 1
        peak = state["best_acc"]
        history = state["history"]
        check(start == len(history) and 0 < start <= epochs, "ROI history mismatch")
        restore_state(state["rng"])
        del state
        print("Lanjut ROI dari epoch", start + 1, flush=True)
    else:
        check(
            not best.exists() and not log.exists(), "Missing ROI continuation weights"
        )
    best_sha = digest(best) if best.exists() else None
    for epoch in range(start, epochs):
        model.train()
        running = 0.0
        correct = n = 0
        for x, g, y in train_loader:
            x, g, y = (a.to(dev, non_blocking=True) for a in (x, g, y))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                logits = model(x, g)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite ROI loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(y)
            correct += int((logits.argmax(1) == y).sum())
            n += len(y)
        scheduler.step()
        model.eval()
        good = m = 0
        with torch.no_grad():
            for x, g, y in val_loader:
                x, g, y = (a.to(dev, non_blocking=True) for a in (x, g, y))
                pred = model(x, g)
                good += int((pred.argmax(1) == y).sum())
                m += len(y)
        check(n > 0 and m > 0, "Empty ROI partition")
        acc = good / m
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": running / n,
                "train_acc": correct / n,
                "val_gt_roi_acc": acc,
            }
        )
        atomic(log, pd.DataFrame(history).to_csv(index=False).encode())
        if acc >= peak:
            peak = acc
            save_atomic(
                best,
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_gt_roi_acc": acc,
                    "seed": seed,
                    "bg_alpha": job["training"]["bg_alpha"],
                },
            )
            best_sha = digest(best)
        save_atomic(
            last,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_acc": peak,
                "best_sha": best_sha,
                "history": history,
                "job": job,
                "rng": training_state(),
            },
        )
        print(
            f"ROI {seed} {epoch + 1}/{epochs} train={correct / n:.4f} val={acc:.4f}",
            flush=True,
        )
        if epoch + 1 < epochs:
            callback(epoch + 1)
    return best


def train_roi(out, paths, job, device, callback):
    url = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.url
    torch.hub.load_state_dict_from_url(
        url, check_hash=True, weights_only=True, map_location="cpu"
    )
    checked_file(Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name, EXPECTED)
    names = json.loads((AUDIT / "contract.json").read_text())["names"]
    seed = job["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    arrays = [
        v2.build_masked_roi_arrays(
            [Path(x) for x in paths[k]], bg_alpha=ROI["bg_alpha"]
        )
        for k in ("train", "val")
    ]
    loaders = [
        DataLoader(
            v2.MaskedROICropDataset(*a, train=i == 0),
            batch_size=ROI["batch_size"],
            shuffle=i == 0,
            num_workers=2,
            pin_memory=True,
        )
        for i, a in enumerate(arrays)
    ]
    dev = torch.device("cuda:" + device)
    model = v2.ROIFineGrainedClassifier(
        num_classes=len(names), pretrained=True, dropout=0.30
    ).to(dev)
    weights = v2._hard_class_weights(arrays[0][2], names).to(dev)
    return roi_epochs(model, *loaders, weights, dev, out, job, callback)


def train_detector(pipe, out, data, paths, job, device, weights, callback):
    pipe._ensure_runtime(weights)
    seed = job["seed"]
    torch.manual_seed(seed)
    last = out / "run/weights/last.pt"
    best = out / FILES["detector"]
    if last.is_file():
        check(best.is_file(), "Missing best detector")
        verify_checkpoint(last, digest(last), pipe, seed)
        model = YOLO(str(last), task="segment")
        check(
            model.ckpt.get("optimizer") is not None
            and 0 <= model.ckpt["epoch"] < job["training"]["epochs"] - 1,
            "Detector checkpoint is not resumable",
        )
        resume = str(last)
    else:
        check(not best.exists(), "Missing last detector")
        model = YOLO(str(weights), task="segment")
        resume = False

    def saved(trainer):
        check(
            Path(trainer.last).resolve() == last.resolve(),
            "Unexpected checkpoint directory",
        )
        check(
            all(getattr(trainer.args, k) == v for k, v in job["training"].items()),
            "Detector schedule changed",
        )
        if not trainer.stop:
            callback(trainer.epoch + 1)

    model.add_callback("on_model_save", saved)
    model.train(
        trainer=pipe.trainer_class(ARM, paths["val"], paths["train"]),
        data=str(data),
        save_dir=str(out / "run"),
        device=device,
        resume=resume,
        plots=False,
        **job["training"],
    )
    check(Path(model.trainer.best).resolve() == best.resolve(), "Detector output path")
    verify_checkpoint(best, digest(best), pipe, seed)
    return best


def run(args):
    device = gpu(0)
    args.device = 0
    args.audit = AUDIT
    pipe = checked_pipeline()
    out = folder(args, args.action, args.seed)
    check(not (out / "complete.json").exists(), "A completed job cannot be overwritten")
    if args.action == "evaluation":
        check(not out.exists(), "Choose a fresh evaluation directory")
        score(args, pipe)
        return
    data, paths = development(args, pipe, args.fold)
    job = task(pipe, args.fold, args.seed, args.action)
    out.mkdir(exist_ok=True, parents=True)
    path = out / "job.json"
    if path.is_file():
        check(
            json.loads(path.read_text()) == job,
            "Resume fold, seed or protocol mismatch",
        )
    else:
        check(not any(out.iterdir()), "Unknown previous work")
        atomic(path, note(job))
    cache = {}
    seen = 0

    def callback(epoch):
        nonlocal seen
        seen += 1
        stop = time.time() >= args.deadline or (
            args.pause_after > 0 and seen >= args.pause_after
        )
        if stop or epoch % args.interval == 0 or epoch == 1:
            phase = f"{args.action}_{args.seed}:epoch_{epoch}"
            package(
                args.work,
                args.fold,
                args.out,
                "PAUSED" if stop else "RUNNING",
                phase,
                cache,
            )
        if stop:
            raise Pause

    if args.action == "detector":
        best = train_detector(
            pipe, out, data, paths, job, device, args.pretrained, callback
        )
    else:
        best = train_roi(out, paths, job, device, callback)
        roi_model(best, args.seed)
    development(args, pipe, args.fold)
    atomic(
        out / "complete.json",
        note(
            {
                "job": job,
                "sha256": digest(best),
                "test_photos_read": False,
                "ultralytics": ultralytics.__version__,
                "torch": str(torch.__version__),
            }
        ),
    )
    checkpoint(args, pipe, args.action, args.seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("work", "data", "out", "pretrained"):
        p.add_argument(f, type=Path)
    p.add_argument("fold", choices=list(TOTAL))
    p.add_argument("action", choices=list(KINDS))
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("deadline", type=float)
    p.add_argument("interval", type=int)
    p.add_argument("pause_after", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    try:
        run(a)
    except Pause:
        print("PAUSED. Checkpoint disimpan, lanjutkan di sesi berikutnya.", flush=True)
        raise SystemExit(75)
