"""Evaluate paired ROI contrast interventions with fixed detector proposals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_cross_group_eval import decisions
from hmr_geom_eval import load_split, read_roi
from hmr_geom_model import Readout, features, frozen
from hmr_res1280_eval import comparisons, metrics
from hmr_roi_local_fit import ARMS, HEADS, PARTS, read_local, treatment
from hmr_score import fuse

CONTRASTS = (
    ("LOCAL", "ZERO"),
    ("BASIC", "ZERO"),
    ("LOCAL", "BASIC"),
    ("SHUFFLE", "ZERO"),
    ("LOCAL", "SHUFFLE"),
)
MODES = {"MIX": 0.55, "ROI": 1.0}


@torch.no_grad()
def outputs(archive, fit, split, seed, head, z):
    d = archive / "inputs"
    name = split["name"]
    x = features(d, name, seed)
    g = split["dims"]
    predictions = {}
    with np.load(fit / f"params_s{seed}.npz", allow_pickle=False) as r:
        for arm in ARMS:
            prefix = f"{head}_{arm}_"
            if head == "original":
                net = frozen(d, seed)
            else:
                net = Readout().eval()
                net.load_state_dict(
                    {k: torch.from_numpy(r[prefix + k]) for k in net.state_dict()}
                )
            weight = torch.from_numpy(r[prefix + "weight"])
            if weight.shape != (52, 21) or not torch.isfinite(weight).all():
                raise ValueError("Invalid auxiliary weights")
            if arm == "ZERO" and torch.count_nonzero(weight):
                raise ValueError("Nonzero baseline")
            if arm == "BASIC" and torch.count_nonzero(weight[17:]):
                raise ValueError("Unexpected directional terms")
            scores = net(x, g) + treatment(z, arm, seed, name) @ weight
            probs = scores.softmax(1).numpy()
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
            if head == "original" and arm == "ZERO":
                ref, _ = read_roi(d / name, split["rows"], seed)
                np.testing.assert_allclose(probs, ref, atol=3e-6, rtol=3e-6)
                np.testing.assert_array_equal(probs.argmax(1), ref.argmax(1))
            predictions[arm] = probs
    return predictions


def check_baseline(archive, name, head, mode, seed, m, pred):
    a = archive / "results"
    if head == "original":
        table = pd.read_csv(a / "fusion.csv")
        ref = table[
            (table.split == name) & (table["mode"] == mode) & (table.seed == seed)
        ]
        prior = pd.read_csv(a / f"fusion_{name}_objects.csv")[f"{mode}_s{seed}"]
    elif mode == "MIX":
        table = pd.read_csv(a / f"{name}_refit_s{seed}_metrics.csv")
        ref = table[table.arm == "REL"]
        prior = pd.read_csv(a / f"{name}_refit_s{seed}_objects.csv").REL
    else:
        return
    np.testing.assert_array_equal(prior, pred)
    for field in ["correct", "found", "macro_f1", "mask18", "correct_local"]:
        np.testing.assert_allclose(m[field], ref[field].item(), atol=1e-6, rtol=1e-6)


def flips(y, before, after):
    keep = y < 18
    good = before == y
    now = after == y
    return {
        "corrected": int((keep & ~good & now).sum()),
        "damaged": int((keep & good & ~now).sum()),
        "changed": int((keep & (before != after)).sum()),
        "net": int((keep & now).sum() - (keep & good).sum()),
    }


def summarize(split, stats, frame, pred):
    y = split["df"].class_id.to_numpy()
    draws = comparisons(stats, split)
    means = (
        frame.groupby(["head", "mode", "arm"], sort=False)
        .mean(numeric_only=True)
        .drop(columns="seed")
    )
    contrast = []
    changes = []
    for head in HEADS:
        for mode in MODES:
            for arm, ref in CONTRASTS:
                a, b = (head, mode, arm), (head, mode, ref)
                row = {"head": head, "mode": mode, "arm": arm, "ref": ref}
                dif = means.loc[a] - means.loc[b]
                vals = 100 * (draws[a] - draws[b])
                for i, k in enumerate(["macro_f1", "macro_local", "macro_holes"]):
                    row[k + "_pp"] = 100 * dif[k]
                    row[k + "_lo"], row[k + "_hi"] = np.quantile(
                        vals[:, i], [0.025, 0.975]
                    )
                for k in [
                    "correct",
                    "correct_local",
                    "correct_single",
                    "correct_multiple",
                    "normal_correct",
                    "normal_false_accept",
                ]:
                    row[k] = dif[k]
                row["mask18_pp"] = 100 * dif.mask18
                row["f1_normal_pp"] = 100 * dif.f1_normal
                pair = []
                for seed in range(3):
                    shift = flips(y, pred[b][seed], pred[a][seed])
                    val = frame[frame.seed == seed].set_index(["head", "mode", "arm"])
                    shift["macro_f1_pp"] = 100 * (
                        val.loc[a, "macro_f1"] - val.loc[b, "macro_f1"]
                    )
                    assert shift["net"] == val.loc[a, "correct"] - val.loc[b, "correct"]
                    changes.append(
                        {
                            "head": head,
                            "mode": mode,
                            "arm": arm,
                            "ref": ref,
                            "seed": seed,
                            **shift,
                        }
                    )
                    pair.append(shift)
                t = pd.DataFrame(pair)
                row["positive_f1_seeds"] = int((t.macro_f1_pp > 0).sum())
                for k in ["corrected", "damaged", "changed"]:
                    row[k] = t[k].mean()
                contrast.append(row)
    return means, pd.DataFrame(contrast), pd.DataFrame(changes)


def run(archive, folder, fit, out, name):
    d = archive / "inputs"
    split = load_split(d, name)
    tab = split["df"][
        ["image", "class_id", "gt_index" if name == "group_a" else "order"]
    ].copy()
    tab["block"] = np.repeat(split["blocks"], [len(r["gt"]) for r in split["rows"]])
    z = read_local(d, folder)[name]
    stats = {}
    predictions = {}
    frames = []
    classes = []
    arrays = {}
    for seed in range(3):
        for head in HEADS:
            p = outputs(archive, fit, split, seed, head, z)
            for mode, w in MODES.items():
                for arm in ARMS:
                    tag = {"head": head, "mode": mode, "arm": arm, "seed": seed}
                    key = (head, mode, arm)
                    label = "_".join(key) + f"_s{seed}"
                    rows = list(fuse(split["rows"], np.split(p[arm], split["ids"]), w))
                    m, cm, byimage, c = metrics(rows)
                    pred = decisions(rows)
                    if arm == "ZERO":
                        check_baseline(archive, name, head, mode, seed, m, pred)
                    assert (
                        int(((pred == tab.class_id) & (tab.class_id < 18)).sum())
                        == m["correct"]
                    )
                    tab[label] = pred
                    stats.setdefault(key, []).append(byimage)
                    predictions.setdefault(key, []).append(pred)
                    arrays[label + "_confusion"] = cm
                    arrays[label + "_stats"] = byimage
                    frames.append({**tag, **m})
                    c["class_name"] = c.id.map(lambda i: split["names"][str(i)])
                    classes.append(c.assign(**tag))
            print("verified baseline", name, seed, head, flush=True)
    frame = pd.DataFrame(frames)
    means, deltas, changes = summarize(split, stats, frame, predictions)
    out.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out / "seeds.csv", index=False)
    means.to_csv(out / "means.csv")
    deltas.to_csv(out / "contrasts.csv", index=False)
    changes.to_csv(out / "changes.csv", index=False)
    tab.to_csv(out / "objects.csv", index=False)
    pd.concat(classes, ignore_index=True).to_csv(out / "classes.csv", index=False)
    np.savez_compressed(out / "stats.npz", **arrays)
    print(
        deltas[(deltas.arm == "LOCAL") & (deltas.ref == "ZERO")]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["archive", "local", "fit", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("split", choices=PARTS[1:])
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(a.archive, a.local, a.fit, a.out, a.split)
