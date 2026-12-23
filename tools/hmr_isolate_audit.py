"""Independent classification check, single-block deletion, and pattern-balanced recall."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_stats import cm_for, counts
from sklearn.metrics import f1_score

NAMES = ("S", "SG", "SL", "SGL", "S_color", "SL_color", "SG37", "SGU")


def macro_check(y, p):
    scores = f1_score(y, p, labels=np.arange(18), average=None, zero_division=0)
    return [
        scores.mean(),
        scores[:2].mean(),
        int(((y == p) & (y < 18)).sum()),
        int(((y == p) & (y < 2)).sum()),
    ]


def summarize(d, out):
    q = pd.read_csv(d / "patterns.csv")
    photos = pd.read_csv(d / "photo_blocks.csv")
    t = pd.read_csv(d / "fixed_BC_pred.csv.gz").query("seed==0").reset_index(drop=True)
    t = t.merge(photos[["image", "block90"]], on="image", validate="m:1")
    ix = t.id.to_numpy() >= 0
    meta = q.loc[t.loc[ix, "id"], ["image", "gt", "class_id"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        meta, t.loc[ix, ["image", "gt", "class_id"]].reset_index(drop=True)
    )
    t["cluster90"] = t.id.map(q.set_index("id").cluster90).fillna(-1).astype(int)
    drop = set(q.loc[q.cluster90.isin([1109, 1112]), "image"])
    assert len(drop) == 20 and set(t.loc[t.block90 == 3, "image"]) == drop
    obs = t[["image", "id", "roi", "class_id", "cluster90", "block90"]].copy()
    with np.load(out / "core_0.npz") as a:
        for k in NAMES:
            v = a["det_BC__" + k]
            obs[k] = np.where(t.roi >= 0, v[t.roi.clip(lower=0)], 21)
    outliers = []
    patterns = []
    breakdown = []
    for k in NAMES:
        total = cm_for(t.class_id.to_numpy(), obs[k].to_numpy())
        for block, z in obs.groupby("block90"):
            y = z.class_id.to_numpy()
            c = cm_for(y, z[k].to_numpy())
            v = counts(total - c)
            outliers.append(
                {
                    "model": k,
                    "block": block,
                    "photos": z.image.nunique(),
                    "gt18": c[:18].sum(),
                    "holes": c[:2].sum(),
                    "tp18": c.diagonal()[:18].sum(),
                    "tp_holes": c.diagonal()[:2].sum(),
                    "macro_without": v["macro18"],
                    "holes_without": v["mean_f1_holes"],
                }
            )
        for scope, sub in [
            ("all", obs),
            ("without20", obs[obs.block90 != 3]),
            ("only20", obs[obs.block90 == 3]),
        ]:
            for cl in [0, 1]:
                z = sub[sub.class_id == cl]
                pred = z[k]
                entry = {"model": k, "subset": scope, "cls": cl}
                v = (pred == cl).groupby(z.cluster90).mean()
                for pat, x in v.items():
                    patterns.append(
                        dict(
                            **entry,
                            pattern=pat,
                            n=int((z.cluster90 == pat).sum()),
                            recall=x,
                        )
                    )
                breakdown.append(
                    dict(
                        **entry,
                        gt=len(z),
                        correct=(pred == cl).sum(),
                        wrong_subtype=(pred == 1 - cl).sum(),
                        other=((pred > 1) & (pred < 21)).sum(),
                        miss=(pred == 21).sum(),
                        patterns=len(v),
                        recall=(pred == cl).mean(),
                        recall_per_pattern=v.mean(),
                    )
                )
    for name, rows in [
        ("leave_block_out", outliers),
        ("visual_patterns", patterns),
        ("hole_breakdown", breakdown),
    ]:
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    obs.to_csv(
        out / "det_objects.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    wide = pd.DataFrame(outliers).pivot(index="block", columns="model", values="tp18")
    delta = wide.SGL - wide.SG
    print(
        "Blocks, positive/tied/negative, net corrections",
        len(wide),
        int((delta > 0).sum()),
        int((delta == 0).sum()),
        int((delta < 0).sum()),
        delta.sum(),
    )
    assert len(wide) == 54 and delta.sum() == 25 and delta.loc[3] == 18
    if not (out / "runs.csv").exists():
        return
    # Recompute all unfiltered metrics, including repeated MLP readouts and CV folds.
    refs = pd.read_csv(out / "runs.csv").query('subset=="all"')
    cols = ["macro18", "mean_f1_holes", "correct", "correct_holes"]
    checked = 0
    for f in ["core_0", "resolution_0", "mlp_0", "mlp_1", "mlp_2"]:
        neural = f.startswith("mlp")
        with np.load(out / (f + ".npz")) as z:
            for tag in z:
                task, model = tag.split("__")
                rep = int(f[-1]) if neural else 0
                p = z[tag]
                if task.startswith("cv"):
                    rep += (int(task[2:]) - 261223) * (3 if neural else 1)
                    task = "blocked"
                    y = q.class_id.to_numpy()
                elif task == "det_BC":
                    y = t.class_id.to_numpy()
                    p = np.where(t.roi >= 0, p[t.roi.clip(lower=0)], 21)
                else:
                    y = q.loc[q.group == task[-1], "class_id"].to_numpy()
                row = refs.loc[
                    (refs["head"] == ("mlp" if neural else "ridge"))
                    & (refs.task == task)
                    & (refs.model == model)
                    & (refs.rep == rep)
                ]
                assert len(row) == 1
                np.testing.assert_allclose(
                    macro_check(y, p),
                    row[cols].iloc[0].to_numpy(float),
                    rtol=0,
                    atol=1e-10,
                )
                checked += 1
    assert checked == len(refs)
    print("Metric rows independently verified", checked)


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
