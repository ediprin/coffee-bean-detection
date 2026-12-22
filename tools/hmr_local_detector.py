"""Rebuild LIN55, verify identical labels, freeze assignments and scores for each seed."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from hmr_bc_eval import aligned, read_model
from hmr_bc_overlap import locate
from hmr_bc_prepare import B_RGB
from hmr_bc_train import pixels, predict, represent
from hmr_local_study import NULL, SEEDS
from hmr_score import cached, fuse, match, scores


def labels_at_candidate(rows, orig):
    return np.concatenate(
        [r["cls"][o["conf"] >= 0.05] for r, o in zip(rows, orig, strict=True)]
    )


def bind(b, d):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    info, paths, rows = cached(b / "proposals")
    assert info["detector"] == B_RGB and len(rows) == 420
    data = pd.read_csv(d / "patterns.csv")
    data = data.loc[data.group == "C"]
    order = locate(b, d, "proposals")
    order = order.merge(
        data[["image", "gt", "id", "class_id"]],
        on=["image", "gt", "class_id"],
        validate="1:1",
    )
    assert len(order) == 1265
    order = order.set_index(["image", "order"])
    truth = pd.read_csv(b / "results/detection_pairs.csv")
    saved = pd.read_csv(b / "results/detector.csv").set_index("tag")
    raw = []
    geo = []
    ref = []
    for path, r in zip(paths, rows, strict=True):
        with np.load(path) as a:
            raw.append(pixels(a["raw"]))
            geo.append(a["relative"])
            ref.extend(
                (str(r["key"]), int(k)) for k in np.flatnonzero(r["conf"] >= 0.05)
            )
    x = np.concatenate(raw)
    g = np.concatenate(geo)
    assert len(g) == len(x) == len(ref)
    records = pd.DataFrame(ref, columns=["image", "proposal"])
    links = {pair: i for i, pair in enumerate(ref)}
    pairs = []
    frozen = {}
    checks = []
    for s in SEEDS:
        model, stats, _, digest = read_model(b, "B", "raw", s)
        geom = represent({"relative": g}, "relative", stats)[0]
        pr = predict(model, x, geom)
        chunk = np.split(pr, np.cumsum([len(r["s1"]) for r in rows])[:-1])
        fused = list(fuse(rows, chunk, 0.55))
        key = f"raw_s{s}"
        original = truth[["image", "gt", "cls", key]].rename(columns={key: "pred"})
        actual = aligned(fused)
        pd.testing.assert_frame_equal(actual, original)
        summary, cm, per, ap = scores(fused)
        before = np.load(b / "results" / f"{key}.npz")
        np.testing.assert_array_equal(before["confusion"], cm)
        np.testing.assert_array_equal(before["stats"], per)
        np.testing.assert_allclose(before["mask_ap"], ap, atol=1e-7, rtol=0)
        checks.append(
            [
                s,
                digest,
                len(actual),
                int((actual.pred != original.pred).sum()),
                summary["macro_f1"],
                summary["mask18"],
                saved.loc[key, "mask18"],
            ]
        )
        records[f"base_s{s}"] = labels_at_candidate(fused, rows)
        frozen[f"conf{s}"] = np.concatenate([r["conf"] for r in fused])
        frozen[f"cls{s}"] = np.concatenate([r["cls"] for r in fused])
        for r in fused:
            name = str(r["key"])
            match_id = match(r["box"], r["conf"], 0.25, 0.5)
            for j, cls in enumerate(r["gt"]):
                k = match_id.get(j, -1)
                tr = order.loc[(name, j)]
                assert int(tr.class_id) == cls
                roi, pred = (
                    (-1, NULL) if k < 0 else (links[(name, k)], int(r["cls"][k]))
                )
                pairs.append([s, name, int(tr["gt"]), int(tr.id), int(cls), roi, pred])
            for k in sorted(
                set(np.flatnonzero(r["conf"] >= 0.25)) - set(match_id.values())
            ):
                pairs.append(
                    [s, name, -1, -1, NULL, links[(name, k)], int(r["cls"][k])]
                )
        print("replay", s, summary["correct"], summary["mask18"], flush=True)
    records.to_csv(d / "base_proposals.csv", index_label="roi")
    out = pd.DataFrame(
        pairs, columns=["seed", "image", "gt", "id", "class_id", "roi", "base"]
    )
    out.to_csv(d / "det_pairs.csv", index=False)
    pd.DataFrame(
        checks,
        columns=[
            "seed",
            "cnn_sha256",
            "gt",
            "label_disagreements",
            "macro18",
            "mask18",
            "reference_mask18",
        ],
    ).to_csv(d / "checks.csv", index=False)
    for k in ("gt", "conf"):
        frozen[k + "_length"] = np.array([len(r[k]) for r in rows])
    for k in ("gt", "box", "mask", "conf"):
        frozen[k] = np.concatenate([r[k].ravel() for r in rows])
    np.savez_compressed(d / "frozen.npz", **frozen)


def load_frozen(d, s):
    with np.load(d / "frozen.npz") as z:
        n = z["conf_length"]
        g = z["gt_length"]
        cc = np.split(z["conf"], np.cumsum(n)[:-1])
        conf = np.split(z[f"conf{s}"], np.cumsum(n)[:-1])
        cls = np.split(z[f"cls{s}"], np.cumsum(n)[:-1])
        box, mask = [np.split(z[k], np.cumsum(n * g)[:-1]) for k in ["box", "mask"]]
        gt = np.split(z["gt"], np.cumsum(g)[:-1])
    rows = [
        {
            "conf": conf[i],
            "cls": cls[i],
            "gt": gt[i],
            "box": box[i].reshape(g[i], n[i]),
            "mask": mask[i].reshape(g[i], n[i]),
        }
        for i in range(len(g))
    ]
    return rows, [c >= 0.05 for c in cc]


def ap_study(d):
    preds = pd.read_csv(d / "det_labels.csv.gz")
    ref = pd.read_csv(d / "base_proposals.csv")
    pd.testing.assert_frame_equal(
        ref[["roi", "image", "proposal"]], preds[["roi", "image", "proposal"]]
    )
    table = []
    for s in SEEDS:
        original, change = load_frozen(d, s)
        for k in [f"base_s{s}"] + [v for v in preds if v.endswith(f"_s{s}")]:
            rows = [dict(r, cls=r["cls"].copy()) for r in original]
            labels = ref[k].to_numpy() if k in ref else preds[k].to_numpy()
            pos = 0
            for r, inds in zip(rows, change, strict=True):
                end = pos + int(inds.sum())
                if k in ref:
                    np.testing.assert_array_equal(r["cls"][inds], labels[pos:end])
                r["cls"][inds] = labels[pos:end]
                pos = end
            assert pos == len(labels)
            a, _cm, _, ap = scores(rows)
            table.append(
                dict(
                    seed=s, model=k[:-3], **a, **{f"ap{j}": p for j, p in enumerate(ap)}
                )
            )
        print("AP", s, flush=True)
    pd.DataFrame(table).to_csv(d / "ap.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "bind":
        bind(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "ap":
        ap_study(Path(sys.argv[2]))
    else:
        raise ValueError("expected bind or ap")
