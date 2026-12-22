"""Object metrics, oracle tasks, paired image bootstrap and pattern sensitivity."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_local_study import ARMS, SEEDS


def cm_for(y, p):
    c = np.zeros((22, 22), int)
    np.add.at(c, (y, p), 1)
    return c


def ratios(x, y):
    return np.divide(x, y, out=np.full(np.broadcast(x, y).shape, np.nan), where=y > 0)


def counts(c):
    y = c.sum(1)[:18]
    pred = c.sum(0)[:18]
    tp = c.diagonal()[:18]
    f = ratios(2 * tp, y + pred)
    hh = c[:2, :2].sum()
    return {
        "macro18": f.mean(),
        "n": y.sum(),
        "correct": tp.sum(),
        "unmatched": c[21].sum(),
        "missing": c[:18, 21].sum(),
        "mean_f1_holes": f[:2].mean(),
        "f1_multi": f[0],
        "f1_one": f[1],
        "f1_broken": f[11],
        "true_holes": y[:2].sum(),
        "pred_holes": pred[:2].sum(),
        "correct_holes": tp[:2].sum(),
        "multi_ok": tp[0],
        "one_ok": tp[1],
        "broken_ok": tp[11],
        "spotted_ok": tp[2],
        "holes_to_broken": c[:2, 11].sum(),
        "broken_to_holes": c[11, :2].sum(),
        "holes_miss": c[:2, 21].sum(),
        "other_to_holes": c[2:, :2].sum() - c[11, :2].sum(),
        "merged_tp": hh,
        "merged_p": hh / max(pred[:2].sum(), 1),
        "merged_r": hh / y[:2].sum(),
        "merged_f1": 2 * hh / (y[:2].sum() + pred[:2].sum()),
        "balanced_recall_holes": (tp[:2] / y[:2]).mean(),
        "wrong_subtype": hh - tp[:2].sum(),
    }


def paired(y, p, base):
    fixed = (p == y) & (base != y)
    harmed = (p != y) & (base == y)
    assert not ((y == 21) & (p == 21)).any()
    return {
        k + "_" + n: sum(hit & take)
        for k, hit in [("gain", fixed), ("loss", harmed)]
        for n, take in [
            ("all18", y < 18),
            ("holes", y < 2),
            ("broken", y == 11),
            ("other15", (y > 1) & (y < 18) & (y != 11)),
        ]
    }


def measures(t, models):
    rows = []
    for s, p in t.groupby("seed"):
        y = p.class_id.to_numpy()
        for k in models:
            pred = p[k].to_numpy()
            v = counts(cm_for(y, pred))
            rows.append(
                dict(seed=s, model=k, **v, **paired(y, pred, p.base.to_numpy()))
            )
    return pd.DataFrame(rows)


def image_features(ims, y, p, n):
    # TP, denominator (GT+prediction), and count after merging both hole codes.
    t = np.zeros((n, 37), float)
    a = (y == p) & (y < 18)
    np.add.at(t, (ims[a], y[a]), 1)
    for x in (y, p):
        a = x < 18
        np.add.at(t, (ims[a], x[a] + 18), 1)
    np.add.at(t[:, 36], ims[(y < 2) & (p < 2)], 1)
    return t


def reduce_metrics(x):
    tp = x[..., :18]
    den = x[..., 18:36]
    f = ratios(2 * tp, den)
    return {
        "macro18": f.mean(-1),
        "mean_f1_holes": f[..., :2].mean(-1),
        "merged_f1": ratios(2 * x[..., 36], den[..., :2].sum(-1)),
        "f1_multi": f[..., 0],
        "f1_one": f[..., 1],
        "f1_broken": f[..., 11],
    }


def effects(t, models, n_boot=5000):
    names = sorted(t.image.unique())
    n = len(names)
    ix = {name: i for i, name in enumerate(names)}
    array = []
    for s in SEEDS:
        sub = t[t.seed == s]
        im = sub.image.map(ix).to_numpy()
        y = sub.class_id.to_numpy()
        array.append([image_features(im, y, sub[m].to_numpy(), n) for m in models])
    a = np.array(array).transpose(2, 0, 1, 3).copy()
    rng = np.random.default_rng(261223)
    all_est = reduce_metrics(a.sum(0))
    bs = []
    for i in range(0, n_boot, 200):
        weights = rng.multinomial(n, np.ones(n) / n, size=min(200, n_boot - i)).astype(
            float
        )
        x = (weights @ a.reshape(n, -1)).reshape(-1, *a.shape[1:])
        bs.append({k: v.mean(1) for k, v in reduce_metrics(x).items()})
    todo = [(m, "base") for m in models if m not in ["base", "yolo"]]
    todo += [
        (f"{m}_{a}", f"{m}_{b}")
        for m in ["all", "special"]
        for a, b in [("GI", "G"), ("GID", "GI"), ("GID", "GID640")]
        if f"{m}_{a}" in models
    ]
    if "yolo" in models:
        todo += [(m, "yolo") for m in ("base", "all_GID")]
    out = []
    for k, x in all_est.items():
        boot = np.concatenate([item[k] for item in bs])
        for m, ref in todo:
            j, l = models.index(m), models.index(ref)
            d = 100 * (x[:, j] - x[:, l])
            db = 100 * (boot[:, j] - boot[:, l])
            low, high = np.nanpercentile(db, [2.5, 97.5])
            out.append(
                {
                    "model": m,
                    "reference": ref,
                    "metric": k,
                    "delta_pp": d.mean(),
                    "seed_min": d.min(),
                    "seed_max": d.max(),
                    "ci_low": low,
                    "ci_high": high,
                    "valid": np.isfinite(db).sum(),
                }
            )
    return pd.DataFrame(out)


def oracle(t):
    res = []
    for s, z in t.groupby("seed"):
        for mode in ARMS:
            h = z[z.class_id < 2]
            hb = z[z.class_id.isin([0, 1, 11])]
            c = cm_for(h.class_id, h["two_" + mode])[:2, :2]
            hc = cm_for(hb.class_id, hb["three_" + mode])
            mc = cm_for((hb.class_id < 2).astype(int), hb["merged_" + mode])[:2, :2]
            out = {
                "seed": s,
                "arm": mode,
                "n_holes": c.sum(),
                "ok": c.trace(),
                "balanced2": (c.diagonal() / c.sum(1)).mean(),
                "recall_multi": c[0, 0] / c[0].sum(),
                "recall_one": c[1, 1] / c[1].sum(),
                "balanced_hole_vs_broken": (mc.diagonal() / mc.sum(1)).mean(),
                "three_exact_holes": hc.trace() - hc[11, 11],
                "three_exact_broken": hc[11, 11],
            }
            res.append(out)
    return pd.DataFrame(res)


def subsets(q, d, group):
    z = q[q.group == group]
    x = pd.read_csv(d / "overlap.csv.gz")
    conflict = x[(x.mask_iou >= 0.8) & x.conflict]
    repeated = z[z.class_id == 0].cluster90.value_counts().nlargest(2).index
    dup = q.groupby("cluster90").group.nunique()
    return {
        "all": set(),
        "no_conflict": set(conflict.image),
        "no_overlap": set(x[x.mask_iou >= 0.8].image),
        "no_between": set(z[z.cluster90.isin(dup[dup > 1].index)].image),
        "no_top2_multi": set(z[z.cluster90.isin(repeated)].image),
        "no_repeated_holes": set(
            z[
                (z.class_id < 2)
                & z.cluster90.isin(
                    z[z.class_id < 2]
                    .cluster90.value_counts()
                    .loc[lambda u: u > 1]
                    .index
                )
            ].image
        ),
    }


def pattern_recall(t, models, meta):
    x = t[t.class_id.isin([0, 1, 11])].merge(
        meta[["id", "cluster80", "cluster90", "cluster95"]], on="id", validate="m:1"
    )
    z = x[models].eq(x.class_id, axis=0)
    x[models] = z.astype(float)
    res = []
    groups = []
    for c in ["cluster80", "cluster90", "cluster95"]:
        agg = x.groupby(["class_id", c])[models].mean()
        tab = agg.groupby(level=0).mean().stack().reset_index()
        tab.columns = ["class_id", "model", "recall"]
        tab["similarity"] = int(c[-2:]) / 100
        tab["clusters"] = tab.class_id.map(agg.groupby(level=0).size())
        res.append(tab)
        if c == "cluster90":
            cl = x.groupby(["class_id", c])
            single = cl[models].sum() / 3
            single["objects"] = cl.size() / 3
            single["photos"] = cl.image.nunique()
            groups.append(single.reset_index())
    return pd.concat(res), pd.concat(groups)


def run(d):
    outputs = {}
    meta = pd.read_csv(d / "patterns.csv")

    def put(name, table):
        table.insert(0, "task", task)
        outputs.setdefault(name, []).append(table)

    for task in ("gt_BC", "gt_CB", "det_BC", "fixed_BC"):
        t = pd.read_csv(d / f"{task}_pred.csv.gz")
        models = [
            k for k in t if k in ["base", "yolo"] or k.startswith(("all_", "special_"))
        ]
        if task.startswith("gt"):
            put("oracle", oracle(t))
        tab = measures(t, models)
        if task.endswith("BC") and not task.startswith("gt"):
            ap = pd.read_csv(d / ("ap_fixed.csv" if task == "fixed_BC" else "ap.csv"))
            for k in ["correct", "macro_f1", "unmatched"]:
                a = ap.set_index(["model", "seed"])[k].sort_index()
                b = tab.set_index(["model", "seed"])[
                    "macro18" if k == "macro_f1" else k
                ].sort_index()
                np.testing.assert_allclose(a, b, atol=1e-10)
            tab = tab.merge(
                ap[["model", "seed", "mask18", "ap0", "ap1", "ap11"]],
                on=["model", "seed"],
                validate="1:1",
            )
        put("seeds", tab)
        put("intervals", effects(t, models))
        a, b = pattern_recall(t, models, meta)
        put("pattern_recall", a)
        put("by_pattern", b)
        for label, exclude in subsets(meta, d, task[-1]).items():
            z = t[~t.image.isin(exclude)]
            v = (
                measures(z, models)
                .drop(columns="seed")
                .groupby("model")
                .mean()
                .reset_index()
            )
            v["sensitivity"] = label
            v["photos"] = z.image.nunique()
            put("subsets", v)
        print(task, flush=True)
    for k, v in outputs.items():
        a = pd.concat(v, ignore_index=True)
        a.to_csv(d / f"{k}.csv", index=False)
        if k == "seeds":
            a.drop(columns="seed").groupby(
                ["task", "model"]
            ).mean().reset_index().to_csv(d / "means.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
