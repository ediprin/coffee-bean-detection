"""Geometry controls for the cached ConvNeXt-Tiny ROI v2 visual encoder."""

import hashlib

import numpy as np
import pandas as pd
import torch
from auliya_group_a_oneshot_eval import ROI_V2_SHAS
from auliya_roi_v2_train_and_eval import _hard_class_weights
from torch import nn

from coffee_detector.auliya_roi_classifier import ClassBalancedFocalLoss

ARMS = ("REL", "CONST", "ASPECT", "JITTER", "PERM")
INTERVENTIONS = ("BASE", "SMALL", "LARGE", "MEAN", "SHUFFLE")
TRAIN_HASH = "96eef6c8eb412ef462bad96da218d6a83109e5286ba5dffe0fd7be053bb12f02"


def check_train(d):
    m = pd.read_csv(d / "membership.csv")
    tab = pd.read_csv(d / "train.csv")
    keys = ["group", "image", "gt", "class_id", "fold_a_role"]
    pd.testing.assert_frame_equal(
        tab[keys], m[m.fold_a_role == "train"][keys].reset_index(drop=True)
    )
    assert (
        len(tab) == 2130 and tab.image.nunique() == 676 and tab.class_id.nunique() == 21
    )
    assert set(tab.group) == {"B", "C"}
    split = pd.read_csv(d / "split.csv")
    test = set(split[split.split == "test"].image)
    val = set(split[split.split == "val"].image)
    assert not set(tab.image) & (val | test) and not test & val
    assert set(tab.image) == set(split[split.split == "train"].image)
    assert split.groupby("digest").split.nunique().max() == 1
    g = geometry(d, "train")
    np.testing.assert_allclose(
        640 * (torch.exp(g[:, 1]).numpy() - 1e-4), tab.long_640, atol=1e-3
    )
    return torch.tensor(tab.class_id.to_numpy(), dtype=torch.long)


def geometry(d, split):
    arr = np.load(d / (split + "_geom.npy"), allow_pickle=False)
    if (
        arr.shape != ({"train": 2130, "bc_iso": 382, "group_a": 1386}[split], 4)
        or not np.isfinite(arr).all()
    ):
        raise ValueError("Geometry dimension mismatch")
    major = np.exp(arr[:, 1]) - 1e-4
    minor = np.exp(arr[:, 2]) - 1e-4
    np.testing.assert_allclose(major / minor, np.exp(arr[:, 3]), rtol=2e-5)
    return torch.from_numpy(arr).float()


def features(d, split, seed):
    if split == "train":
        check = TRAIN_HASH
    else:
        with np.load(d / split / f"roi{seed}.npz", allow_pickle=False) as z:
            check = str(z["crop_sha256"])
    with np.load(d / f"{split}_s{seed}.npz", allow_pickle=False) as z:
        if str(z["ckpt"]) != ROI_V2_SHAS[seed] or str(z["digest"]) != check:
            raise ValueError("Checkpoint or crop digest mismatch")
        x = z["vis"]
    assert (
        x.shape == ({"train": 2130, "bc_iso": 382, "group_a": 1386}[split], 768)
        and np.isfinite(x).all()
    )
    return torch.from_numpy(x).float()


class Readout(nn.Module):
    """Keep the 4→64 geometry MLP and 832→21 classification head identical in all arms."""

    def __init__(self):
        super().__init__()
        self.geom_mlp = nn.Sequential(
            nn.LayerNorm(4), nn.Linear(4, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.LayerNorm(832), nn.Dropout(0.30), nn.Linear(832, 21)
        )

    def forward(self, x, g):
        return self.head(torch.cat([x, self.geom_mlp(g)], 1))


def frozen(d, seed):
    m = Readout()
    with np.load(d / f"readout_{seed}.npz", allow_pickle=False) as z:
        m.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return m.eval()


def change_scale(g, factor):
    """Undo epsilon and log exactly, rescale length and area, keep aspect ratio."""
    s = torch.as_tensor(factor, dtype=g.dtype, device=g.device)
    if (
        not bool(torch.isfinite(s).all() and (s > 0).all())
        or s.ndim > 1
        or (s.ndim == 1 and len(s) != len(g))
    ):
        raise ValueError("Expected one positive scale or a scale per box")
    z = g.clone()
    for i, eps in enumerate([1e-6, 1e-4, 1e-4]):
        z[:, i] = torch.log((g[:, i].exp() - eps) * s ** (2 if i == 0 else 1) + eps)
    if not torch.isfinite(z).all():
        raise ValueError("Invalid log geometry")
    return z


def aspect_only(g, train):
    # Same typical size for all objects. Every variation comes from aspect ratio.
    a = g[:, 3]
    length = torch.sqrt(
        (train[:, 1].exp() - 1e-4) * (train[:, 2].exp() - 1e-4)
    ).median()
    return torch.stack(
        [
            train[:, 0].median().expand_as(a),
            torch.log(length * torch.exp(a / 2) + 1e-4),
            torch.log(length * torch.exp(-a / 2) + 1e-4),
            a,
        ],
        1,
    )


def transform(arm, g, training_g, rng=None):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "CONST":
        return torch.zeros_like(g)
    if arm == "ASPECT":
        return aspect_only(g, training_g)
    if rng is not None:
        if arm == "PERM":
            return g[torch.randperm(len(g), generator=rng)]
        if arm == "JITTER":
            s = torch.exp((torch.rand(len(g), generator=rng) * 2 - 1) * np.log(1.5))
            return change_scale(g, s)
    return g


def weights_digest(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def intervene(model, x, g, train, shuffle_seed):
    if model.training:
        raise ValueError("Use evaluation mode")
    order = torch.randperm(
        len(g), generator=torch.Generator().manual_seed(shuffle_seed)
    )
    mean = model.geom_mlp(train).mean(0, keepdim=True)
    for mode in INTERVENTIONS:
        if mode == "BASE":
            v = model.geom_mlp(g)
        elif mode == "SMALL":
            v = model.geom_mlp(change_scale(g, 2 / 3))
        elif mode == "LARGE":
            v = model.geom_mlp(change_scale(g, 1.5))
        elif mode == "MEAN":
            v = mean.expand(len(x), -1)
        elif mode == "SHUFFLE":
            v = model.geom_mlp(g[order])
        z = model.head(torch.cat([x, v], 1))
        yield mode, z.softmax(1).numpy()


def train_head(x, g, y, names, seed, arm, epochs=25):
    if arm not in ARMS:
        raise ValueError(arm)
    if len(x) != len(y) or len(g) != len(y):
        raise ValueError("Training order")
    torch.manual_seed(11000 + seed)
    model = Readout()
    original = weights_digest(model)
    gen = torch.Generator().manual_seed(21000 + seed)
    aug = torch.Generator().manual_seed(31000 + seed)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0002, weight_decay=0.02, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-6)
    loss_fn = ClassBalancedFocalLoss(
        _hard_class_weights(y.numpy(), names), gamma=1.5, label_smoothing=0.03
    )
    history = []
    for epoch in range(epochs):
        model.train()
        ordering = torch.randperm(len(y), generator=gen)
        data = transform(arm, g, g, aug)
        loss = 0.0
        for idx in ordering.split(32):
            opt.zero_grad(set_to_none=True)
            f = loss_fn(model(x[idx], data[idx]), y[idx])
            if not torch.isfinite(f):
                raise ValueError("Nonfinite objective")
            f.backward()
            opt.step()
            loss += float(f.detach()) * len(idx)
        history.append(
            {
                "seed": seed,
                "arm": arm,
                "epoch": epoch + 1,
                "loss": loss / len(y),
                "lr": opt.param_groups[0]["lr"],
                "init": original,
                "order": hashlib.sha256(ordering.numpy().tobytes()).hexdigest(),
                "dropout_rng": hashlib.sha256(
                    torch.get_rng_state().numpy().tobytes()
                ).hexdigest(),
            }
        )
        schedule.step()
    return model.eval(), history
