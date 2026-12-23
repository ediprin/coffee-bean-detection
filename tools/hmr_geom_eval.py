"""Paired, class-aware evaluation with the same detector outputs and ROI pixels."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_cross_group_eval import T1_HAAR_SHA, decisions, given_original_scores, read_roi
from hmr_geom_model import (
    ARMS,
    check_train,
    features,
    frozen,
    geometry,
    intervene,
    train_head,
    transform,
)
from hmr_score import fuse, scores

SPLITS = ["bc_iso", "group_a"]


def load_split(d, name):
    meta = json.loads((d / name / "meta.json").read_text())
    info = meta["index"]
    assert (
        info["detector"] == T1_HAAR_SHA
        and info["policy"] == "ISO"
        and info["agnostic_nms"]
    )
    assert info["mask_ratio"] == 2 and info["size"] == 640
    assert info["count"] == (1351 if name == "group_a" else 119)
    with np.load(d / name / "rows.npz", allow_pickle=False) as z:
        rows = [
            {
                k: z[f"{i}_{k}"]
                for k in ("key", "gt", "box", "mask", "s1", "conf", "cls")
            }
            for i in range(info["count"])
        ]
    df = pd.read_csv(d / "reference" / f"{name}_objects.csv")
    keys = [str(row["key"]) for row in rows]
    assert len(set(keys)) == len(keys)
    np.testing.assert_array_equal(
        df.image, np.repeat(keys, [len(r["gt"]) for r in rows])
    )
    np.testing.assert_array_equal(
        df.class_id, np.concatenate([row["gt"] for row in rows])
    )
    np.testing.assert_array_equal(df.native, decisions(rows))
    if name == "bc_iso":
        assert set(keys) == set(
            pd.read_csv(d / "split.csv").query('split=="val"').image
        )
        b = (
            pd.read_csv(d / "membership.csv")
            .drop_duplicates("image")
            .set_index("image")
            .block
        )
        ids = b.loc[keys].to_numpy()
        assert len(np.unique(ids)) == 71
    else:
        assert set(keys) == set(
            pd.read_csv(d / "split.csv").query('split=="test"').image
        )
        ids = np.arange(len(keys))
    dims = geometry(d, name)
    assert len(dims) == sum(len(r["s1"]) for r in rows)
    return {
        "name": name,
        "rows": rows,
        "df": df,
        "dims": dims,
        "names": info["names"],
        "blocks": ids,
        "ids": np.cumsum([len(r["s1"]) for r in rows])[:-1],
    }


def eval_one(split, prob):
    if prob.shape != (len(split["dims"]), 21) or (prob < 0).any():
        raise ValueError("Invalid probability array")
    np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
    rows = split["rows"]
    out = list(fuse(rows, np.split(prob, split["ids"]), 0.55))
    m, cm, im, ap = scores(out)
    labels = decisions(out)
    fixed = decisions(given_original_scores(rows, out))
    df = split["df"]
    y = df.class_id.to_numpy()
    np.testing.assert_array_equal(fixed == 21, df.native.to_numpy() == 21)
    primary = y < 18
    correct = y == labels
    assert m["correct"] == sum(primary & correct)
    f1 = 2 * cm.diagonal()[:21] / (cm.sum(1)[:21] + cm.sum(0)[:21])
    assert np.isclose(m["macro_f1"], f1[:18].mean())
    normal = y == 10
    m.update(
        macro21=f1.mean(),
        macro_local=f1[:3].mean(),
        correct_holes=sum(correct & (y < 2)),
        normal_f1=f1[10],
        normal_tp=cm[10, 10],
        normal_incorrect=sum(normal & ~correct & (labels != 21)),
        normal_missed=cm[10, 21],
        normal_gt=sum(normal),
        correct_fixed=sum(primary & (y == fixed)),
        wrong=sum(primary & (labels != 21) & ~correct),
        accuracy=correct[primary].mean(),
    )
    return m, cm, im, ap, labels, fixed


def compare_predictions(y, labels, fixed, base, base_fixed, prob, ref):
    mask = y < 18
    p = labels == y
    q = base == y
    orig = ref.argmax(1)
    new = prob.argmax(1)
    t = np.abs(prob - ref).sum(1) / 2
    return {
        "roi_candidates": len(t),
        "roi_flips": int(sum(new != orig)),
        "tv_mean": float(t.mean()),
        "tv_max": float(t.max()),
        "decision_flips": int(sum(mask & (labels != base))),
        "fixed_flips": int(sum(mask & (fixed != base_fixed))),
        "gained": int(sum(p & ~q & mask)),
        "lost": int(sum(~p & q & mask)),
    }


def metrics_table(d, out, split, series, models, seed):
    out.mkdir(exist_ok=True, parents=True)
    name = split["name"]
    df = split["df"]
    y = df.class_id.to_numpy()
    v = np.asarray(df.variation if name == "group_a" else df.group)
    base_arm = "BASE" if series == "frozen" else "REL"
    assert next(iter(models)) == base_arm
    tag = f"{name}_{series}_s{seed}"
    metrics = []
    cls = []
    subgroups = []
    arrays = {}
    table = df[
        ["image", "class_id", "gt_index" if name == "group_a" else "order"]
    ].copy()
    table["variant"] = v
    ref_table = pd.read_csv(d / "reference" / f"{name}.csv")
    for arm, prob in models.items():
        m, cm, im, ap, labels, fixed = eval_one(split, prob)
        if arm == base_arm:
            base, base_fix, ref = labels, fixed, prob
            if series == "frozen":
                expected = ref_table[ref_table.seed == seed]
                if name == "group_a":
                    expected = expected[expected.arm == "lin55"]
                assert len(expected) == 1
                for col in [
                    "macro_f1",
                    "correct",
                    "mask18",
                    "found",
                    "unmatched",
                    "correct_local",
                ]:
                    assert np.isclose(m[col], expected.iloc[0][col], atol=1e-7), col
                np.testing.assert_array_equal(labels, df[f"lin55_s{seed}"])
        comp = compare_predictions(y, labels, fixed, base, base_fix, prob, ref)
        sig = {"split": name, "study": series, "arm": arm, "seed": seed}
        metrics.append(dict(**sig, **m, **comp))
        table[arm] = labels
        table[arm + "_fixed"] = fixed
        for k, x in [("stats", im), ("cm", cm), ("prob", prob)]:
            arrays[arm + "_" + k] = x
        for j in range(21):
            correct = int(cm[j, j])
            gt = int(cm[j].sum())
            n = int(cm[:, j].sum())
            cls.append(
                dict(
                    **sig,
                    id=j,
                    class_name=split["names"][str(j)],
                    gt=gt,
                    pred=n,
                    correct=correct,
                    missed=cm[j, 21],
                    f1=2 * correct / (gt + n),
                    mask_ap=ap[j],
                )
            )
        for key, idx in [
            ("all", y < 18),
            ("beans", y < 12),
            ("husk", (y >= 12) & (y < 18)),
            ("local", y < 3),
            ("holes", y < 2),
            ("normal", y == 10),
        ] + [(str(k), (v == k) & (y < 18)) for k in sorted(set(v))]:
            subgroups.append(
                dict(
                    **sig,
                    group=key,
                    n=sum(idx),
                    correct=sum(idx & (labels == y)),
                    accuracy=(labels == y)[idx].mean(),
                    missed=sum(idx & (labels == 21)),
                    flips=sum(idx & (labels != base)),
                    gained=sum(idx & (base != y) & (labels == y)),
                    lost=sum(idx & (base == y) & (labels != y)),
                )
            )
    arrays["blocks"] = split["blocks"]
    np.savez_compressed(out / f"{tag}.npz", **arrays)
    for suffix, data in [
        ("metrics", metrics),
        ("classes", cls),
        ("groups", subgroups),
        ("objects", table),
    ]:
        pd.DataFrame(data).to_csv(out / f"{tag}_{suffix}.csv", index=False)
    for row in metrics:
        print(
            tag,
            row["arm"],
            row["correct"],
            round(row["macro_f1"], 5),
            row["roi_flips"],
            row["decision_flips"],
            flush=True,
        )


def frozen_run(d, out, name, seeds):
    y = check_train(d)
    train = geometry(d, "train")
    assert len(y) == len(train)
    split = load_split(d, name)
    for seed in seeds:
        x = features(d, name, seed)
        ref, _ = read_roi(d / name, split["rows"], seed)
        models = dict(
            intervene(
                frozen(d, seed),
                x,
                split["dims"],
                train,
                513 if name == "group_a" else 514,
            )
        )
        np.testing.assert_allclose(ref, models["BASE"], atol=3e-6, rtol=3e-6)
        np.testing.assert_array_equal(ref.argmax(1), models["BASE"].argmax(1))
        metrics_table(d, out, split, "frozen", models, seed)


def refit_run(d, out, seeds):
    out.mkdir(exist_ok=True, parents=True)
    labels = check_train(d)
    train_geo = geometry(d, "train")
    names = json.loads((d / "bc_iso/meta.json").read_text())["index"]["names"]
    for seed in seeds:
        train_vis = features(d, "train", seed)
        fitted = {}
        logs = []
        arr = {}
        for arm in ARMS:
            net, history = train_head(
                train_vis,
                train_geo,
                labels,
                [names[str(i)] for i in range(21)],
                seed,
                arm,
            )
            fitted[arm] = net
            print("trained", seed, arm, round(history[-1]["loss"], 5), flush=True)
            logs.extend(history)
            for k, v in net.state_dict().items():
                arr[arm + "__" + k] = v.numpy()
        t = pd.DataFrame(logs)
        assert (
            t.groupby("epoch")[["init", "order", "dropout_rng"]]
            .nunique()
            .eq(1)
            .all()
            .all()
        )
        t.to_csv(out / f"train_s{seed}.csv", index=False)
        np.savez_compressed(out / f"heads_s{seed}.npz", **arr)
        for name in SPLITS:
            split = load_split(d, name)
            x = features(d, name, seed)
            with torch.no_grad():
                models = {
                    arm: net(x, transform(arm, split["dims"], train_geo))
                    .softmax(1)
                    .numpy()
                    for arm, net in fitted.items()
                }
            metrics_table(d, out, split, "refit", models, seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    d, out = map(Path, sys.argv[1:3])
    mode = sys.argv[3]
    seeds = list(map(int, sys.argv[4:])) or list(range(3))
    if mode == "refit":
        refit_run(d, out, seeds)
    elif mode in SPLITS:
        frozen_run(d, out, mode, seeds)
    else:
        raise ValueError(mode)
