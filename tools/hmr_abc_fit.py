"""Fit paired 21-class linear heads on the official training photos only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_abc_audit import _sha256, checked_file, required
from hmr_abc_features import (
    CHUNK,
    EXPECTED,
    NAMES,
    VIEWS,
    digest,
    inventory,
    shard,
    verify,
)
from hmr_abc_prepare import CONTRACT
from torch import nn

FLAG_SHA = "fe5f98363072966ed851a592982e02f1dbd9c3edea56a64816751d348c4b968c"
SEEDS = (0, 1, 2)
SETS = ("official", "purged")
EPOCHS = 24


def dataset(audit):
    checked_file(audit / "contract.json", CONTRACT)
    checked_file(audit / "bc_flagged.csv", FLAG_SHA)
    _, obj = inventory(audit)
    flagged = pd.read_csv(audit / "bc_flagged.csv")
    obj["flagged"] = obj.image.isin(flagged.image)
    required(obj.flagged.sum() == 18, "Flagged set")
    return obj


def load_views(audit, folder, t, groups):
    # Unrequested groups remain NaN. The fit path never opens a test group's shards.
    output = np.full((len(t), 3, 768), np.nan, dtype=np.float32)
    h = _sha256(audit / "objects.csv.gz")
    for group in groups:
        current = t[t.group == group]
        meta = json.loads((folder / group / "index.json").read_text())
        required(
            meta["group"] == group
            and meta["n"] == NAMES[group]
            and meta["encoder"] == EXPECTED
            and meta["inventory"] == h
            and meta["views"] == list(VIEWS),
            "Index mismatch",
        )
        inputs = {}
        for i, j in enumerate(range(0, len(current), CHUNK)):
            ids = current.index.to_numpy()[j : j + CHUNK]
            src = shard(folder, group, i)
            inputs[src.name] = _sha256(src)
            output[ids] = verify(src, ids, h)
        required(inputs == meta["shards"], "Missing, altered or surplus arrays")
    return output


def partition(t, fold, category, role):
    required(
        fold in NAMES and category in SETS and role in ("train", "val", "test"),
        "Unknown split",
    )
    keep = t["fold_" + fold].eq(role)
    if category == "purged":
        keep &= ~t.flagged
    ids = np.flatnonzero(keep)
    required(
        len(ids) > 0 and t.iloc[ids].group.eq(fold).eq(role == "test").all(),
        "Invalid group boundary",
    )
    required(set(t.iloc[ids].class_id) == set(range(21)), "Missing label support")
    return ids


def plan(n, seed):
    # Paired randomization. Each object is perturbed once per two epochs.
    g = torch.Generator().manual_seed(41000 + seed)
    h = torch.Generator().manual_seed(42000 + seed)
    for epoch in range(EPOCHS):
        if epoch % 2 == 0:
            first = torch.zeros(n, dtype=torch.bool)
            first[torch.randperm(n, generator=h)[: n // 2]] = True
        yield torch.randperm(n, generator=g), first if epoch % 2 == 0 else ~first


def fit(train_x, train_y, seed, mode):
    required(mode in VIEWS and seed in SEEDS, "Invalid arm")
    n = len(train_y)
    required(
        train_x.shape == (n, 3, 768) and np.isfinite(train_x).all(),
        "Invalid training features",
    )
    x = torch.as_tensor(train_x, dtype=torch.float32)
    y = torch.as_tensor(train_y, dtype=torch.long)
    counts = torch.bincount(y, minlength=21)
    required(len(counts) == 21 and (counts > 0).all().item(), "Class support")
    weights = counts.float().rsqrt()
    torch.manual_seed(seed)
    head = nn.Linear(768, 21)
    start = digest(
        np.concatenate(
            [head.weight.detach().numpy(), head.bias.detach().numpy()[:, None]], 1
        )
    )
    loss = nn.CrossEntropyLoss(weight=weights)
    optim = torch.optim.AdamW(
        head.parameters(), lr=0.001, weight_decay=0.01, foreach=False
    )
    history = []
    exposure = torch.zeros(n, dtype=torch.int32)
    for epoch, (ordering, mask) in enumerate(plan(n, seed), 1):
        arm = mask.long() * VIEWS.index(mode)
        exposure += arm > 0
        trace = hashlib.sha256(
            ordering.numpy().tobytes() + mask.numpy().tobytes()
        ).hexdigest()
        total = 0.0
        for ids in ordering.split(64):
            optim.zero_grad(set_to_none=True)
            c = loss(head(x[ids, arm[ids]]), y[ids])
            if not torch.isfinite(c):
                raise ValueError("Non-finite loss")
            c.backward()
            optim.step()
            total += c.item() * len(ids)
        history.append(
            {
                "epoch": epoch,
                "weighted_batch_loss": total / n,
                "changed": int((arm > 0).sum()),
                "init": start,
                "order_mask": trace,
            }
        )
    required(
        torch.all(exposure == (0 if mode == "NATIVE" else EPOCHS // 2)).item(),
        "Exposure mismatch",
    )
    w = head.weight.detach().numpy()
    b = head.bias.detach().numpy()
    required(np.isfinite(w).all() and np.isfinite(b).all(), "Unusable head")
    return w, b, history


def train(audit, features, out, fold):
    t = dataset(audit)
    others = [g for g in NAMES if g != fold]
    x = load_views(audit, features, t, others)
    required(np.isnan(x[t.group == fold]).all(), "Unexpected test group")
    saved = {
        "contract": CONTRACT,
        "fold": fold,
        "encoder": EXPECTED,
        "training_groups": np.asarray(others),
    }
    rows = []
    for category in SETS:
        ids = partition(t, fold, category, "train")
        saved[category + "_train"] = ids
        saved[category + "_features"] = digest(x[ids])
        y = t.class_id.to_numpy()[ids]
        saved[category + "_counts"] = np.bincount(y, minlength=21)
        for seed in SEEDS:
            for mode in VIEWS:
                w, b, history = fit(x[ids], y, seed, mode)
                label = f"{category}_{mode}_s{seed}"
                saved[label + "_w"] = w
                saved[label + "_b"] = b
                for h in history:
                    rows.append(
                        {
                            "fold": fold,
                            "set": category,
                            "seed": seed,
                            "mode": mode,
                            "n": len(ids),
                            **h,
                        }
                    )
            print(fold, category, seed, len(ids), flush=True)
    frame = pd.DataFrame(rows)
    paired = frame.groupby(["set", "seed", "epoch"])[["init", "order_mask"]].nunique()
    required(paired.eq(1).all().all(), "Broken pairing")
    folder = out / fold
    folder.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(folder / "heads.npz", **saved)
    frame.to_csv(
        folder / "training.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "features", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--folds", choices=list(NAMES), nargs="+", default=list(NAMES))
    a = p.parse_args()
    configure()
    for fold in a.folds:
        train(a.audit, a.features, a.out, fold)
