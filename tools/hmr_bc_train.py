"""Paired pilot, CNNs from scratch. All training choices are fixed. Never select on target scores."""

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

MODES = ("orig", "low", "raw", "lowraw")
ARMS = {
    "orig": "relative",
    "low": "relative",
    "raw": "relative",
    "lowraw": "relative",
    "visual": "none",
    "intrinsic": "shape",
}
SIZE = 96
EPOCHS = 30


class DiagnosticCNN(nn.Module):
    def __init__(self):
        super().__init__()
        work = []
        for a, b, k, s in [
            (3, 16, 5, 3),
            (16, 32, 3, 2),
            (32, 64, 3, 2),
            (64, 96, 3, 2),
        ]:
            work.extend(
                [
                    nn.Conv2d(a, b, k, s, k // 2, bias=False),
                    nn.BatchNorm2d(b),
                    nn.ReLU(),
                ]
            )
        self.net = nn.Sequential(*work)
        self.geo = nn.Sequential(
            nn.Linear(4, 24), nn.ReLU(), nn.Linear(24, 24), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(96 * 2 + 24), nn.Dropout(0.15), nn.Linear(96 * 2 + 24, 21)
        )

    def forward(self, x, g):
        v = self.net(x)
        return self.classifier(
            torch.cat([v.mean((2, 3)), v.amax((2, 3)), self.geo(g)], 1)
        )


def pixels(crops):
    return np.array(
        [cv2.resize(v, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for v in crops],
        dtype=np.uint8,
    ).reshape(-1, SIZE, SIZE, 3)


def prepare_small(root):
    cv2.setNumThreads(1)
    for group in "BC":
        full = np.load(root / f"{group}.npy", mmap_mode="r")
        small = np.stack([pixels(full[:, m]) for m in range(4)], axis=1)
        np.save(root / f"{group}_small.npy", small)


def geometry(frame):
    return {
        k: frame[[f"{c}_{j}" for j in range(4)]].to_numpy(dtype=np.float32)
        for k, c in [("relative", "rel"), ("shape", "shape")]
    }


def represent(geo, kind, stats=None):
    x = geo[kind] if kind != "none" else np.zeros_like(geo["relative"])
    if stats is None:
        stats = (x.mean(0), np.maximum(x.std(0), 1e-5))
    return torch.from_numpy(((x - stats[0]) / stats[1]).clip(-5, 5)), stats


def as_rgb(x):
    return x.permute(0, 3, 1, 2).float().div_(64.0).sub_(2.0)


@torch.no_grad()
def predict(model, x, g):
    model.eval()
    return torch.cat(
        [
            model(as_rgb(v), p).softmax(1)
            for v, p in zip(torch.from_numpy(x).split(96), g.split(96), strict=True)
        ]
    ).numpy()


def fit(root, group, arm, seed):
    path = root / "trained" / f"{group}_{arm}_{seed}.pt"
    info = {
        "source": group,
        "arm": arm,
        "seed": seed,
        "epochs": EPOCHS,
        "size": SIZE,
        "code_sha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha": hashlib.sha256((root / f"{group}.csv").read_bytes()).hexdigest(),
    }
    if path.exists():
        if torch.load(path, weights_only=True)["info"] != info:
            raise ValueError("Stale experiment")
        return
    begin = time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    frame = pd.read_csv(root / f"{group}.csv")
    mode = arm if arm in MODES else "orig"
    x = torch.from_numpy(
        np.load(root / f"{group}_small.npy", mmap_mode="r")[:, MODES.index(mode)].copy()
    )
    y = torch.from_numpy(frame.class_id.to_numpy().copy())
    g, stats = represent(geometry(frame), ARMS[arm])
    model = DiagnosticCNN().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00005)
    log = []
    for epoch in range(EPOCHS):
        model.train()
        n = 0
        losses = 0
        for ids in torch.randperm(len(y)).split(64):
            # Same sequence of minibatches and augmentation parameters for each arm.
            batch = as_rgb(x[ids])
            batch = torch.rot90(batch, int(torch.randint(0, 4, ()).item()), (2, 3))
            if torch.rand(()) < 0.5:
                batch = batch.flip(3)
            batch = batch + torch.rand(len(ids), 1, 1, 1) * 0.30 - 0.15
            opt.zero_grad(set_to_none=True)
            logits = model(batch.contiguous(memory_format=torch.channels_last), g[ids])
            loss = nn.functional.cross_entropy(logits, y[ids], label_smoothing=0.03)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            loss.backward()
            opt.step()
            n += int((logits.detach().argmax(1) == y[ids]).sum())
            losses += loss.item() * len(ids)
        decay.step()
        log.append([epoch + 1, losses / len(y), n / len(y)])
        if epoch in (0, 14, 29):
            print(
                group,
                arm,
                seed,
                epoch + 1,
                round(n / len(y), 3),
                round(time.time() - begin, 2),
                flush=True,
            )
    ck = {
        "model": model.state_dict(),
        "stats": [torch.from_numpy(v) for v in stats],
        "log": log,
        "info": info,
    }
    torch.save(ck, path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    root = args.root
    (root / "trained").mkdir(exist_ok=True)
    if args.prepare:
        prepare_small(root)
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(fit, root, g, arm, s)
            for s in (0, 1, 2)
            for g in "BC"
            for arm in ARMS
        ]
        for job in futures:
            job.result()
