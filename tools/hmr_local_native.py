"""Secondary control. Replace the class but retain native post-NMS YOLO confidence."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_detector import load_frozen
from hmr_local_study import SEEDS
from hmr_score import cached, match, scores


def native(b, d):
    _, _, rows = cached(b / "proposals")
    np.save(d / "native_cls.npy", np.concatenate([r["cls"] for r in rows]))


def replay(d):
    refs = pd.read_csv(d / "base_proposals.csv")
    order = (
        pd.read_csv(d / "assignment.csv")
        .merge(
            pd.read_csv(d / "patterns.csv")[["image", "gt", "id"]],
            on=["image", "gt"],
            validate="1:1",
        )
        .set_index(["image", "order"])
    )
    labels = pd.read_csv(d / "det_labels.csv.gz")
    names = pd.read_csv(d / "checks.csv")
    assert len(names) == 3
    orig, inds = load_frozen(d, 0)
    with np.load(d / "frozen.npz") as f:
        pos = np.cumsum(f["conf_length"])[:-1]
        conf = np.split(f["conf"], pos)
    cls = np.split(np.load(d / "native_cls.npy"), pos)
    keys = pd.read_csv(d / "assignment.csv").image.drop_duplicates().to_list()
    assert len(keys) == len(orig) == 420
    ids = np.cumsum([int(x.sum()) for x in inds])[:-1]
    np.testing.assert_array_equal(
        refs.image, np.repeat(keys, [int(x.sum()) for x in inds])
    )
    for j, r in enumerate(orig):
        r["cls"] = cls[j]
        r["conf"] = conf[j]
    links = {pair: i for i, pair in enumerate(zip(refs.image, refs.proposal))}
    pairs = []
    for key, r in zip(keys, orig, strict=True):
        matches = match(r["box"], r["conf"], 0.25, 0.5)
        for j, c in enumerate(r["gt"]):
            k = matches.get(j, -1)
            val = order.loc[(key, j)]
            assert int(val.class_id) == c
            pairs.append(
                [
                    key,
                    int(val["gt"]),
                    int(val.id),
                    c,
                    links[(key, k)] if k >= 0 else -1,
                    int(r["cls"][k]) if k >= 0 else 21,
                ]
            )
        for k in sorted(set(np.flatnonzero(r["conf"] >= 0.25)) - set(matches.values())):
            pairs.append([key, -1, -1, 21, links[(key, k)], int(r["cls"][k])])
    tab = pd.DataFrame(pairs, columns=["image", "gt", "id", "class_id", "roi", "yolo"])
    table = []
    frames = []
    for s in SEEDS:
        t = tab.copy()
        t["seed"] = s
        for method in ["yolo", "base", "all_G", "all_GI", "all_GID", "all_GID640"]:
            rows = [dict(r, cls=r["cls"].copy()) for r in orig]
            if method != "yolo":
                new = (refs if method == "base" else labels)[
                    f"{method}_s{s}"
                ].to_numpy()
                t[method] = np.where(t.roi < 0, 21, new[t.roi])
                for r, sel, lab in zip(rows, inds, np.split(new, ids), strict=True):
                    r["cls"][sel] = lab
            st, cm, _, ap = scores(rows)
            cm2 = np.zeros_like(cm)
            np.add.at(cm2, (t.class_id, t[method]), 1)
            np.testing.assert_array_equal(cm, cm2)
            table.append(
                dict(
                    seed=s,
                    model=method,
                    **st,
                    **{f"ap{j}": p for j, p in enumerate(ap)},
                )
            )
        frames.append(t)
    pd.concat(frames).to_csv(d / "fixed_BC_pred.csv.gz", index=False)
    pd.DataFrame(table).to_csv(d / "ap_fixed.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        native(Path(sys.argv[2]), Path(sys.argv[1]))
    replay(Path(sys.argv[1]))
