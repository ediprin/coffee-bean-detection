"""Paired GT-crop evaluation with 21 competing labels and 18 primary classes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_abc_audit import required
from hmr_abc_features import EXPECTED, NAMES, VIEWS, digest
from hmr_abc_fit import SEEDS, SETS, configure, dataset, load_views, partition
from hmr_abc_prepare import CONTRACT

CATEGORIES = ("official", "restricted", "purged")
PAIRS = (("SCALE", "NATIVE"), ("LOW", "NATIVE"), ("SCALE", "LOW"))
KEYS = ["fold", "set", "role", "view", "mode"]
GZIP = {"method": "gzip", "mtime": 0}


def heads_for(t, x, folder, fold):
    with np.load(folder / fold / "heads.npz", allow_pickle=False) as data:
        required(
            str(data["contract"]) == CONTRACT
            and str(data["fold"]) == fold
            and str(data["encoder"]) == EXPECTED,
            "Invalid checkpoint",
        )
        np.testing.assert_array_equal(
            data["training_groups"], [g for g in NAMES if g != fold]
        )
        heads = {}
        for category in SETS:
            ids = partition(t, fold, category, "train")
            np.testing.assert_array_equal(ids, data[category + "_train"])
            np.testing.assert_array_equal(
                np.bincount(t.iloc[ids].class_id, minlength=21),
                data[category + "_counts"],
            )
            required(
                str(data[category + "_features"]) == digest(x[ids]),
                "Training feature mismatch",
            )
            for mode in VIEWS:
                for seed in SEEDS:
                    k = f"{category}_{mode}_s{seed}"
                    w, b = data[k + "_w"], data[k + "_b"]
                    required(
                        w.shape == (21, 768)
                        and b.shape == (21,)
                        and np.isfinite(w).all()
                        and np.isfinite(b).all(),
                        "Invalid weights",
                    )
                    heads[category, mode, seed] = (w, b)
    return heads


def counts(y, pred):
    required(
        y.ndim == 1
        and pred.shape == y.shape
        and np.isin(y, range(21)).all()
        and np.isin(pred, range(21)).all(),
        "Invalid classes or dimensions",
    )
    c = np.bincount(y.astype(np.int64) * 21 + pred, minlength=441).reshape(21, 21)
    support = c.sum(1)
    tp = c.diagonal()
    predicted = c.sum(0)
    den = support + predicted
    f = np.divide(2 * tp, den, out=np.full(21, np.nan), where=den > 0)

    def macro(a, b):
        # Omit labels missing in GT for variation-only subsets, with explicit support.
        active = support[a:b] > 0
        return f[a:b][active].mean() if active.any() else np.nan

    m = {
        "n21": len(y),
        "n18": support[:18].sum(),
        "supported18": sum(support[:18] > 0),
        "correct18": tp[:18].sum(),
        "correct21": tp.sum(),
        "macro18": macro(0, 18),
        "macro21": macro(0, 21),
        "local": macro(0, 3),
        "holes": macro(0, 2),
        "normal": f[10] if support[10] else np.nan,
        "correct_local": tp[:3].sum(),
        "correct_holes": tp[:2].sum(),
        "correct_normal": tp[10],
        "multi_to_single": c[0, 1],
        "single_to_multi": c[1, 0],
    }
    m["accuracy18"] = m["correct18"] / m["n18"] if m["n18"] else np.nan
    return m, [
        {
            "id": int(i),
            "gt": int(support[i]),
            "tp": int(tp[i]),
            "fp": int(predicted[i] - tp[i]),
            "fn": int(support[i] - tp[i]),
            "f1": f[i],
        }
        for i in range(21)
    ]


def contrast(y, new, base, ma, mb):
    a, b = y == new, y == base
    mask = y < 18
    plus = int((mask & a & ~b).sum())
    minus = int((mask & b & ~a).sum())
    required(plus - minus == ma["correct18"] - mb["correct18"], "Broken pairing")
    return {
        "gain": plus,
        "loss": minus,
        "net": plus - minus,
        "changed18": int(((new != base) & mask).sum()),
        **{
            k + "_pp": 100 * (ma[k] - mb[k])
            for k in ("macro18", "accuracy18", "local", "holes", "normal")
        },
    }


def summarize(metrics, pairs):
    means = (
        metrics.groupby(KEYS, as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["seed"])
    )
    key = ["set", "role", "view", "mode"]
    folds = means.groupby(key, as_index=False).mean(numeric_only=True)
    keys = KEYS[:-1] + ["comparison"]
    pp = pairs.groupby(keys, sort=True)
    changes = pp.mean(numeric_only=True).drop(columns=["seed"])
    changes["positive_seeds"] = pp.macro18_pp.apply(lambda v: int((v > 0).sum()))
    changes["min_pp"] = pp.macro18_pp.min()
    changes["max_pp"] = pp.macro18_pp.max()
    changes["fold_pass"] = (
        (changes.net > 0) & (changes.macro18_pp > 0) & (changes.positive_seeds >= 2)
    )
    changes = changes.reset_index()
    required((pp.size() == len(SEEDS)).all(), "Missing seed")
    native = changes[(changes["view"] == "NATIVE") & (changes.role == "test")]
    rule = {}
    for (cat, pair), s in native.groupby(["set", "comparison"]):
        required(sorted(s.fold) == sorted(NAMES), "Missing fold")
        rule.setdefault(cat, {})[pair] = {
            "mean_delta_pp": float(s.macro18_pp.mean()),
            "mean_delta_correct": float(s.net.mean()),
            "passed": s.fold[s.fold_pass].tolist(),
            "consistent": bool(s.fold_pass.all()),
        }
    return means, folds, changes, rule


def evaluate(audit, features, fit, out):
    t = dataset(audit)
    x = load_views(audit, features, t, list(NAMES))
    yall = t.class_id.to_numpy()
    metrics, classes, details, pairs, parts = [], [], [], [], []
    for fold in NAMES:
        heads = heads_for(t, x, fit, fold)
        for cat in CATEGORIES:
            model = "purged" if cat == "purged" else "official"
            for role in ["val", "test"]:
                ids = partition(
                    t, fold, "official" if cat == "official" else "purged", role
                )
                y = yall[ids]
                var = t.variation.to_numpy()[ids]
                # Restricted uses exactly the same model and predictions as official.
                full = partition(t, fold, model, role)
                sel = np.searchsorted(full, ids)
                np.testing.assert_array_equal(full[sel], ids)
                for j, view in enumerate(VIEWS):
                    row = {"fold": fold, "set": cat, "role": role, "view": view}
                    frame = pd.DataFrame(
                        {**row, "object_id": ids, "y": y, "variation": var}
                    )
                    for seed in SEEDS:
                        p, m = {}, {}
                        for mode in VIEWS:
                            key = {**row, "seed": seed, "mode": mode}
                            w, b = heads[model, mode, seed]
                            p[mode] = (x[full, j] @ w.T + b).argmax(1)[sel]
                            frame[f"{mode}_s{seed}"] = p[mode]
                            m[mode], per = counts(y, p[mode])
                            required(min(r["gt"] for r in per) > 0, "Incomplete role")
                            metrics.append({**key, **m[mode]})
                            classes.extend({**key, **r} for r in per)
                            if role == "test":
                                for v in sorted(set(var)):
                                    ok = var == v
                                    details.append(
                                        {
                                            **key,
                                            "variation": v,
                                            **counts(y[ok], p[mode][ok])[0],
                                        }
                                    )
                        for a, b in PAIRS:
                            pairs.append(
                                {
                                    **row,
                                    "seed": seed,
                                    "comparison": a + "-" + b,
                                    **contrast(y, p[a], p[b], m[a], m[b]),
                                }
                            )
                    if cat != "restricted":
                        parts.append(frame)
    metrics, pairs = pd.DataFrame(metrics), pd.DataFrame(pairs)
    preds = pd.concat(parts, ignore_index=True)
    once = preds.query("role=='test' and set=='official' and view=='NATIVE'").object_id
    np.testing.assert_array_equal(np.sort(once), np.arange(len(t)))
    means, folds, diffs, rule = summarize(metrics, pairs)
    out.mkdir(exist_ok=False, parents=True)
    for dest, frame in [
        ("metrics", metrics),
        ("means", means),
        ("equal_folds", folds),
        ("paired", pairs),
        ("contrasts", diffs),
        ("variations", pd.DataFrame(details)),
    ]:
        frame.to_csv(out / (dest + ".csv"), index=False, float_format="%.12g")
    for dest, frame in [("predictions", preds), ("classes", pd.DataFrame(classes))]:
        frame.to_csv(
            out / (dest + ".csv.gz"),
            index=False,
            float_format="%.12g",
            compression=GZIP,
        )
    (out / "decision.json").write_text(json.dumps(rule, indent=2) + "\n")
    print(json.dumps(rule["official"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "features", "fit", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    configure()
    evaluate(a.audit, a.features, a.fit, a.out)
