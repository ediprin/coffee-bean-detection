"""Same frozen ISO pipeline on validation B+C. No selection on group A."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_cross_group_eval import T1_HAAR_SHA, decisions, read_roi
from hmr_integrate_fit import members
from hmr_replay import GT, _sha256
from hmr_score import fuse, scores


def run(d, out):
    src = d / "bc_iso"
    meta = json.loads((src / "meta.json").read_text())
    ix = meta["index"]
    assert meta["contract"] == {"role": "validation", "gt_sha256": _sha256(GT)}
    assert (
        ix["count"] == 119 and ix["detector"] == T1_HAAR_SHA and ix["policy"] == "ISO"
    )
    assert (
        ix["size"] == 640
        and ix["batch"] == 4
        and ix["mask_ratio"] == 2
        and ix["agnostic_nms"]
    )
    with np.load(src / "rows.npz") as z:
        rows = [
            {
                k: z[f"{i}_{k}"]
                for k in ("key", "gt", "conf", "cls", "mask", "box", "s1")
            }
            for i in range(119)
        ]
    _, v = members(d)
    keys = [str(r["key"]) for r in rows]
    assert len(set(keys)) == 119 and set(keys) == set(v.image)
    order = [(str(r["key"]), i) for r in rows for i in range(len(r["gt"]))]
    table = (
        v.set_index(["image", "order"])
        .loc[order, ["class_id", "shared", "group"]]
        .reset_index()
    )
    y = table.class_id.to_numpy()
    np.testing.assert_array_equal(y, np.concatenate([r["gt"] for r in rows]))
    assert (y < 18).sum() == 302 and len(y) == 376
    counts = np.cumsum([len(r["s1"]) for r in rows])
    metrics = []
    hashes = set()
    for seed in [-1, 0, 1, 2]:
        if seed == -1:
            preds = rows
        else:
            p, h = read_roi(src, rows, seed)
            hashes.add(h)
            preds = list(fuse(rows, np.split(p, counts[:-1]), 0.55))
        m, cm, _, _ = scores(preds)
        if seed == -1:
            m.update(scores(rows, agnostic=True))
            assert abs(m["mask18"] - ix["metrics"]["mask_map50_95_18"]) < 0.001
        pred = decisions(preds)
        table["native" if seed == -1 else f"lin55_s{seed}"] = pred
        assert sum((pred == y) & (y < 18)) == m["correct"]
        f1 = 2 * cm.diagonal()[:21] / (cm.sum(0)[:21] + cm.sum(1)[:21])
        metrics.append(
            dict(
                seed=seed,
                macro21=f1.mean(),
                macro_local=f1[:3].mean(),
                accuracy=m["correct"] / 302,
                **m,
            )
        )
    assert len(hashes) == 1
    pd.DataFrame(metrics).to_csv(out / "bc_iso.csv", index=False)
    table.to_csv(out / "bc_iso_objects.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
