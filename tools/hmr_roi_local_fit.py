"""Paired additive contrast corrections for cached coffee ROI v2 embeddings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from auliya_roi_v2_train_and_eval import _hard_class_weights
from hmr_geom_model import (
    TRAIN_HASH,
    Readout,
    check_train,
    features,
    frozen,
    geometry,
    weights_digest,
)

from coffee_detector.auliya_roi_classifier import ClassBalancedFocalLoss

ARMS = ("ZERO", "BASIC", "LOCAL", "SHUFFLE")
PARTS = ("train", "bc_iso", "group_a")
HEADS = ("original", "refit")


def standardize(x, mu, sd):
    if (
        not np.isfinite(x).all()
        or not np.isfinite(mu).all()
        or not np.isfinite(sd).all()
        or (sd < 0).any()
    ):
        raise ValueError("Bad feature statistics")
    return torch.from_numpy(
        np.clip((x - mu) / np.maximum(sd, 1e-6), -5, 5).astype("float32")
    )


def read_local(d, folder, train_only=False):
    out = {}
    cols = None
    for name in (PARTS[:1] if train_only else PARTS):
        check = TRAIN_HASH
        if name != "train":
            with np.load(d / name / "roi0.npz", allow_pickle=False) as r:
                check = str(r["crop_sha256"])
        with np.load(folder / f"{name}.npz", allow_pickle=False) as a:
            if str(a["crop_sha256"]) != check or str(a["split"]) != name:
                raise ValueError("Crop identity")
            x = a["values"].astype(float)
            k = a["columns"].tolist()
        if x.shape != (len(geometry(d, name)), 52) or len(set(k)) != 52:
            raise ValueError("Incorrect feature table")
        if name == "train":
            mu, sd = x.mean(0), x.std(0)
            cols = k
            if not all(t.startswith("i_" if j < 17 else "d_") for j, t in enumerate(k)):
                raise ValueError("Wrong feature order")
        if k != cols:
            raise ValueError("Different columns")
        out[name] = standardize(x, mu, sd)
    return out


def treatment(z, arm, seed, part):
    if (
        z.ndim != 2
        or z.shape[1] != 52
        or arm not in ARMS
        or part not in PARTS
        or seed not in range(3)
    ):
        raise ValueError("Invalid experiment condition")
    if arm == "ZERO":
        return torch.zeros_like(z)
    if arm == "BASIC":
        out = z.clone()
        out[:, 17:] = 0
        return out
    if arm == "SHUFFLE":
        rng = torch.Generator().manual_seed(240000 + 100 * seed + PARTS.index(part))
        return z[torch.randperm(len(z), generator=rng)]
    return z


def fit(d, x, g, y, names, z, seed, head, arm):
    if head not in HEADS or arm not in ARMS or len(x) != len(y) or len(z) != len(y):
        raise ValueError("Incorrect training specification")
    torch.manual_seed(11000 + seed)
    gen = torch.Generator().manual_seed(21000 + seed)
    net = frozen(d, seed) if head == "original" else Readout()
    start = weights_digest(net)
    W = torch.nn.Parameter(torch.zeros((52, 21)))
    params = [W]
    if head == "original":
        net.requires_grad_(False)
        net.eval()
        logits = net(x, g)
    else:
        net.train()
        params = list(net.parameters()) + params
    opt = torch.optim.AdamW(params, lr=0.0002, weight_decay=0.02, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 25, eta_min=1e-6)
    loss = ClassBalancedFocalLoss(
        _hard_class_weights(y.numpy(), names), gamma=1.5, label_smoothing=0.03
    )
    logs = []
    for epoch in range(25):
        order = torch.randperm(len(y), generator=gen)
        total = 0.0
        for ids in order.split(32):
            opt.zero_grad(set_to_none=True)
            base = logits[ids] if head == "original" else net(x[ids], g[ids])
            cost = loss(base + z[ids] @ W, y[ids])
            if not torch.isfinite(cost):
                raise ValueError("Nonfinite loss")
            cost.backward()
            opt.step()
            total += cost.detach().item() * len(ids)
        logs.append(
            {
                "seed": seed,
                "head": head,
                "arm": arm,
                "epoch": epoch + 1,
                "loss": total / len(y),
                "lr": opt.param_groups[0]["lr"],
                "init": start,
                "order": hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                "dropout_rng": hashlib.sha256(
                    torch.get_rng_state().numpy().tobytes()
                ).hexdigest(),
                "norm": float(W.detach().norm()),
            }
        )
        schedule.step()
    if head == "original" and weights_digest(net) != start:
        raise ValueError("Frozen classifier changed")
    if (
        arm == "ZERO"
        and torch.count_nonzero(W)
        or arm == "BASIC"
        and torch.count_nonzero(W[17:])
    ):
        raise ValueError("Inactive features changed")
    return net.eval(), W.detach(), logs


def train(archive, folder, out, seed):
    d = archive / "inputs"
    y = check_train(d)
    x = features(d, "train", seed)
    g = geometry(d, "train")
    names = json.loads((d / "bc_iso/meta.json").read_text())["index"]["names"]
    label_names = [names[str(i)] for i in range(21)]
    z = read_local(d, folder, train_only=True)["train"]
    logs = []
    params = {}
    for head in HEADS:
        for arm in ARMS:
            net, W, h = fit(
                d,
                x,
                g,
                y,
                label_names,
                treatment(z, arm, seed, "train"),
                seed,
                head,
                arm,
            )
            logs.extend(h)
            params[f"{head}_{arm}_weight"] = W.numpy()
            if head == "refit":
                for key, val in net.state_dict().items():
                    params[f"{head}_{arm}_{key}"] = val.numpy()
                if arm == "ZERO":
                    with np.load(
                        archive / "results" / f"heads_s{seed}.npz", allow_pickle=False
                    ) as r:
                        for k, v in net.state_dict().items():
                            np.testing.assert_allclose(
                                v.numpy(), r["REL__" + k], atol=1e-6, rtol=1e-6
                            )
            print(
                seed,
                head,
                arm,
                round(h[-1]["loss"], 6),
                round(h[-1]["norm"], 5),
                flush=True,
            )
    stats = pd.DataFrame(logs)
    if (
        not stats.groupby(["head", "epoch"])[["init", "order", "dropout_rng"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    ):
        raise ValueError("RNG or initialization not paired")
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"params_s{seed}.npz"
    trace = out / f"train_s{seed}.csv"
    if path.exists() or trace.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **params)
    stats.to_csv(trace, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["archive", "local", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, choices=range(3), default=[0, 1, 2])
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in a.seeds:
        train(a.archive, a.local, a.out, seed)
