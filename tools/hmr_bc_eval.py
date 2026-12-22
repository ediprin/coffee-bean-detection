"""Evaluate cross-group GT crops and B-to-C YOLO proposals without changing weights."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_bc_prepare import B_RGB
from hmr_bc_train import (
    ARMS,
    MODES,
    DiagnosticCNN,
    geometry,
    pixels,
    predict,
    represent,
)
from hmr_score import cached, fuse, match, scores


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs(b):
    i, paths, rows = cached(b / "proposals")
    assert len(paths) == 420 and i["detector"] == B_RGB
    a = {key: [] for key in ["orig", "low", "raw", "relative", "shape"]}
    for path, r in zip(paths, rows, strict=True):
        with np.load(path) as f:
            for key, vec in a.items():
                vec.append(pixels(f[key]) if key in MODES else f[key])
        assert len(r["s1"]) == sum(r["conf"] >= 0.05)
    arrays = {key: np.concatenate(val) for key, val in a.items()}
    arrays["lowraw"] = np.load(b / "lowraw_proposals.npy")
    assert len(set(map(len, arrays.values()))) == 1
    return arrays, rows


def read_model(folder, group, arm, seed):
    path = folder / "trained" / f"{group}_{arm}_{seed}.pt"
    obj = torch.load(path, weights_only=True, map_location="cpu")
    m = obj["info"]
    if (
        m["source"],
        m["arm"],
        m["seed"],
        m["epochs"],
        m["data_sha"],
        m["code_sha"],
    ) != (
        group,
        arm,
        seed,
        30,
        sha(folder / f"{group}.csv"),
        sha(Path(__file__).with_name("hmr_bc_train.py")),
    ):
        raise ValueError("Mismatched weights")
    model = DiagnosticCNN().to(memory_format=torch.channels_last)
    model.load_state_dict(obj["model"])
    return model.eval(), [v.numpy() for v in obj["stats"]], obj["log"], sha(path)


def record(d, key, summary, cm, stats, images, ap=None):
    den = cm.sum(0)[:18] + cm.sum(1)[:18]
    assert np.all(den > 0)
    cf = 2 * cm.diagonal()[:18] / den
    top = np.diagonal(cm)[:18]
    rec = {
        "tag": key,
        "macro_f1": cf.mean(),
        "correct": top.sum(),
        "n": cm[:18].sum(),
        "local": top[:3].sum(),
        "local_f1": cf[:3].mean(),
        "n_local": cm[:3].sum(),
        "bean": top[:12].sum(),
        "skin": top[12:18].sum(),
        **summary,
    }
    np.savez_compressed(
        d / (key + ".npz"),
        images=images,
        stats=stats,
        confusion=cm,
        mask_ap=ap if ap is not None else np.zeros(0),
    )
    return rec


def gt_scores(d, key, frame, pred):
    ids, images = pd.factorize(frame.image, sort=True)
    true = frame.class_id.to_numpy()
    im = np.zeros((len(images), 22, 22), dtype=np.int32)
    np.add.at(im, (ids, true, pred), 1)
    st = np.stack(
        [im.diagonal(axis1=1, axis2=2)[:, :18], im.sum(1)[:, :18], im.sum(2)[:, :18]],
        axis=1,
    )
    return record(d, key, {}, im.sum(0), st, images.to_numpy(str))


def system(d, key, rows):
    stats, cm, per, ap = scores(rows)
    rec = record(d, key, stats, cm, per, np.array([str(r["key"]) for r in rows]), ap)
    if key in ("top1", "standard"):
        rec.update(scores(rows, agnostic=True))
    return rec


def aligned(rows):
    res = []
    for r in rows:
        pair = match(r["box"], r["conf"], 0.25, 0.5)
        for i, c in enumerate(r["gt"]):
            j = pair.get(i)
            res.append(
                [str(r["key"]), i, int(c), -1 if j is None else int(r["cls"][j])]
            )
    return pd.DataFrame(res, columns=["image", "gt", "cls", "pred"])


def fixed_predictions(rows, fused):
    """Preserve detector confidence and geometry while assigning only LIN55 labels."""
    return [dict(r, cls=f["cls"].copy()) for r, f in zip(rows, fused, strict=True)]


def run(b):
    torch.set_num_threads(1)
    d = b / "results"
    d.mkdir(exist_ok=True)
    arrays, rows = inputs(b)
    data = {g: pd.read_csv(b / f"{g}.csv") for g in "BC"}
    assert not set(data["B"].image) & set(data["C"].image)
    assert set(data["C"].image) == {str(r["key"]) for r in rows}
    out = [system(d, "top1", rows)]
    print(out[0], flush=True)
    gts = []
    logs = []
    changes = []
    ckinfo = {}
    base = aligned(rows)
    labels = base.rename(columns={"pred": "top1"})
    for src, tgt in [("B", "C"), ("C", "B")]:
        frame = data[tgt]
        xx = np.load(b / f"{tgt}_small.npy", mmap_mode="r")
        x = {k: xx[:, j].copy() for j, k in enumerate(MODES)}
        gt_meta = frame[["image", "gt", "class_id"]].copy()
        for arm, kind in ARMS.items():
            mode = arm if arm in MODES else "orig"
            for seed in (0, 1, 2):
                model, stats, history, hs = read_model(b, src, arm, seed)
                ckinfo[f"{src}_{arm}_{seed}"] = hs
                for ep, loss, acc in history:
                    logs.append([src, arm, seed, ep, loss, acc])
                g = represent(geometry(frame), kind, stats)[0]
                cross = {"orig": "low", "low": "orig", "raw": "lowraw", "lowraw": "raw"}
                for kind_eval in [mode, cross[arm]] if arm in cross else [mode]:
                    key = f"{src}{tgt}_{arm}_{kind_eval}_s{seed}"
                    pred = predict(model, x[kind_eval], g).argmax(1)
                    gt_meta[key] = pred
                    gts.append(gt_scores(d, key, frame, pred))
                if src == "B":
                    geom = represent(arrays, kind, stats)[0]
                    pr = predict(model, arrays[mode], geom)
                    chunks = np.split(pr, np.cumsum([len(r["s1"]) for r in rows])[:-1])
                    fused = list(fuse(rows, chunks, 0.55))
                    key = f"{arm}_s{seed}"
                    out.append(system(d, key, fused))
                    fixed = fixed_predictions(rows, fused)
                    out.append(system(d, "fixed_" + key, fixed))
                    matched = aligned(fixed)
                    if not ((matched.pred >= 0) == (base.pred >= 0)).all():
                        raise ValueError("Proposal set changed")
                    labels["fixed_" + key] = matched.pred
                    n = aligned(fused)
                    assert n[["image", "gt", "cls"]].equals(
                        base[["image", "gt", "cls"]]
                    )
                    labels[key] = n.pred
                    eligible = base.cls < 18
                    hit0 = (base.pred == base.cls) & eligible
                    hit1 = (n.pred == base.cls) & eligible
                    common = eligible & (base.pred >= 0) & (n.pred >= 0)
                    changes.append(
                        [
                            key,
                            common.sum(),
                            (hit0 & common).sum(),
                            (hit1 & common).sum(),
                            (hit1 & ~hit0).sum(),
                            (hit0 & ~hit1).sum(),
                            (hit1 & common & ~hit0).sum(),
                            (hit0 & common & ~hit1).sum(),
                        ]
                    )
            print(src, tgt, arm, flush=True)
        gt_meta.to_csv(d / f"gt_{src}{tgt}.csv", index=False)
    labels.to_csv(d / "detection_pairs.csv", index=False)
    if (b / "control/index.json").exists():
        index, _, standard = cached(b / "control")
        assert index["detector"] == B_RGB and not index["agnostic_nms"]
        out.append(system(d, "standard", standard))
    if (b / "end2end/index.json").exists():
        ii, _, native = cached(b / "end2end")
        assert ii["detector"] == B_RGB and ii["nms"] is False and not ii["agnostic_nms"]
        out.append(system(d, "end2end", native))
    for name, records in [("roi", gts), ("detector", out)]:
        t = pd.DataFrame(records)
        t.to_csv(d / f"{name}.csv", index=False)
        t["tag"] = t.tag.str.replace(r"_s[012]$", "", regex=True)
        avg = t.groupby("tag").mean()
        avg["sd_f1"] = t.groupby("tag").macro_f1.std()
        avg.to_csv(d / f"{name}_mean.csv")
        print(
            avg[
                ["macro_f1", "sd_f1", "correct", "n", "local", "n_local", "local_f1"]
            ].round(4)
        )
    pd.DataFrame(
        logs, columns=["source", "arm", "seed", "epoch", "loss", "train_acc"]
    ).to_csv(d / "history.csv", index=False)
    pd.DataFrame(
        changes,
        columns=[
            "tag",
            "common",
            "top1_common",
            "fused_common",
            "rescued",
            "damaged",
            "rescued_common",
            "damaged_common",
        ],
    ).to_csv(d / "changes.csv", index=False)
    (d / "models.json").write_text(json.dumps(ckinfo, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
