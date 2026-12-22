"""Matched readouts for semantic and local features. No split selection or target tuning."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_local_order import reorder
from scipy.linalg import solve
from torch import nn

ARMS = ("S", "S_G", "S_GI", "S_U", "S_GID", "S_perm", "GID")
SEEDS = (0, 1, 2)
SPLITS = tuple(range(261223, 261228))
FEATURES = {
    "S": 0,
    "S_G": 37,
    "S_GI": 54,
    "S_U": 74,
    "S_GID": 89,
    "S_perm": 89,
    "GID": 89,
}


def load_inputs(d, out, include_p=True):
    meta = json.loads((out / "encoder.json").read_text())
    tab = pd.read_csv(d / "patterns.csv")
    folds = pd.read_csv(d / "cv5_membership.csv.gz")
    keys = ["id", "image", "class_id", "cluster90"]
    pd.testing.assert_frame_equal(tab[keys], folds[keys])
    assert (tab.id == np.arange(len(tab))).all()
    assert tab.group.tolist() == ["B"] * 1241 + ["C"] * 1265
    for s in SPLITS:
        for name in ["photo", "blocked"]:
            fold = f"{name}_{s}"
            assert (folds.groupby("image")[fold].nunique() == 1).all()
            assert set(folds[fold]) == {0, 1, 2}
            if name == "blocked":
                assert (folds.groupby("cluster90")[fold].nunique() == 1).all()
    chunks = []
    for k in "BCP" if include_p else "BC":
        x = np.load(out / f"{k}_embedding.npy", allow_pickle=False)
        assert x.shape == (meta[k]["n"], 768)
        assert hashlib.sha256(x.tobytes()).hexdigest() == meta[k]["embedding_sha256"]
        df = pd.read_csv(d / f"{k}.csv.gz")
        assert x.shape[0] == len(df)
        with np.load(d / f"spokes_{k}.npz") as z:
            tr = dict(z)
        cols = df.columns
        full = df.to_numpy(dtype=np.float64)
        np.testing.assert_allclose(
            reorder(df, tr, "original"), full, atol=1e-7, rtol=1e-7
        )

        def select(names, data, full=full, cols=cols):
            v = np.zeros_like(full)
            v[:, [i for i, n in enumerate(cols) if n in names]] = data
            return v

        u = [v for v in cols if not v.startswith(("d_h1_", "d_h2_", "d_score_"))]
        z = {
            "sem": x,
            "GID": full,
            "S_GID": full,
            "S": np.zeros_like(full),
            "S_U": select(u, reorder(df, tr, "unordered")),
        }
        for tag, features in [("S_G", ("g_",)), ("S_GI", ("g_", "i_"))]:
            filt = [v for v in cols if v.startswith(features)]
            z[tag] = select(filt, df[filt].to_numpy())
        for j in SEEDS:
            rng = np.random.default_rng([261223, ord(k), j + 1])
            z[f"S_perm{j}"] = reorder(df, tr, "shuffle", rng)
        chunks.append(z)
    data = {
        tag: np.concatenate([v[tag] for v in chunks]).astype("float32")
        for tag in chunks[0]
    }
    assert all(np.isfinite(a).all() for a in data.values())
    return data, tab, folds


def standard(a, src, dst):
    x = a[src].astype(float)
    mu = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5)

    def process(v):
        return np.clip((v - mu) / scale, -5, 5).astype("float32")

    return process(x), process(a[dst]), mu, scale


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic = nn.Sequential(
            nn.Linear(768, 96, bias=False), nn.GELU(), nn.Dropout(0.25)
        )
        self.local = nn.Sequential(
            nn.Linear(89, 48, bias=False), nn.GELU(), nn.Dropout(0.25)
        )
        self.head = nn.Linear(144, 21)

    def forward(self, a, b):
        return self.head(torch.cat((self.semantic(a), self.local(b)), dim=1))


def fit_mlp(st, aux, y, weight, seed):
    torch.manual_seed(seed)
    model = Fusion()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weight, dtype=torch.float32))
    t = torch.as_tensor(y, dtype=torch.long)
    a, b = torch.from_numpy(st[0]), torch.from_numpy(aux[0])
    model.train()
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(a, b), t)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(st[1]), torch.from_numpy(aux[1])).numpy()
    assert np.isfinite(logits).all()
    return logits, model


def fit_ridge(st, aux, y, weight, arm, export=None):
    def concat(i):
        items = []
        if arm != "GID":
            items.append(st[i].astype(float) / np.sqrt(768))
        if FEATURES[arm]:
            items.append(aux[i].astype(float) / np.sqrt(FEATURES[arm]))
        return np.concatenate(items, axis=1)

    x = concat(0)
    xt = concat(1)
    t = np.eye(21)[y]
    w = weight[y, None]
    mu = (w * x).sum(0) / w.sum()
    center = (w * t).sum(0) / w.sum()
    x = x - mu
    a = x.T * w.T
    beta = solve(a @ x + np.eye(x.shape[1]), a @ (t - center), assume_a="pos")
    if export is not None:
        if arm != "S_GID":
            raise ValueError("Only the S_GID prototype is exported")
        np.savez_compressed(
            export,
            mean_s=st[2],
            std_s=st[3],
            mean_l=aux[2],
            std_l=aux[3],
            mu=mu,
            center=center,
            beta=beta,
        )
    return (xt - mu) @ beta + center


def fit_partition(data, tab, src, dst, seed, path=None):
    assert not np.intersect1d(src, dst).size
    y = tab.class_id.to_numpy()[src]
    n = np.bincount(y, minlength=21)
    assert np.all(n > 0)
    weight = len(y) / (21 * n)
    st = standard(data["sem"], src, dst)
    output = {}
    for arm in ARMS:
        branch = st if arm != "GID" else tuple(np.zeros_like(a) for a in st)
        key = arm + str(seed) if arm == "S_perm" else arm
        aux = standard(data[key], src, dst)
        logits, model = fit_mlp(branch, aux, y, weight, seed)
        output["mlp__" + arm] = logits.argmax(1).astype(np.int16)
        if seed == 0 or arm == "S_perm":
            output["ridge__" + arm] = (
                fit_ridge(branch, aux, y, weight, arm).argmax(1).astype(np.int16)
            )
        if path is not None and arm in ("S", "S_GI", "S_U", "S_GID"):
            path.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arm": arm,
                    "seed": seed,
                    "model": model.state_dict(),
                    "mean_s": torch.from_numpy(st[2]),
                    "std_s": torch.from_numpy(st[3]),
                    "mean_l": torch.from_numpy(aux[2]),
                    "std_l": torch.from_numpy(aux[3]),
                },
                path / f"{arm}_s{seed}.pt",
            )
    return output


def main(d, out, seed, part):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, tab, folds = load_inputs(d, out, include_p=part != "cv")
    y = tab.class_id.to_numpy()
    if part in ("all", "transfer"):
        for direction in ("BC", "CB"):
            i = np.flatnonzero(tab.group == direction[0])
            j = np.flatnonzero(tab.group == direction[1])
            assert not set(tab.image[i]) & set(tab.image[j])
            dst = (
                np.concatenate([j, np.arange(len(y), len(data["sem"]))])
                if direction == "BC"
                else j
            )
            scores = fit_partition(
                data, tab, i, dst, seed, out / "heads" if direction == "BC" else None
            )
            np.savez_compressed(
                out / f"transfer_{direction}_{seed}.npz", idx=dst, **scores
            )
            print("transfer", direction, seed, flush=True)
    if part in ("all", "cv"):
        for mode in ("blocked", "photo"):
            for s in SPLITS:
                data_out = {}
                fold = folds[f"{mode}_{s}"].to_numpy()
                for k in range(3):
                    src = np.flatnonzero(fold != k)
                    dst = np.flatnonzero(fold == k)
                    scores = fit_partition(data, tab, src, dst, seed)
                    for tag, pred in scores.items():
                        data_out.setdefault(tag, np.full(len(y), -1, dtype=np.int16))[
                            dst
                        ] = pred
                assert all(np.all(p >= 0) for p in data_out.values())
                np.savez_compressed(out / f"cv_{mode}_{s}_{seed}.npz", **data_out)
                print(mode, s, seed, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
