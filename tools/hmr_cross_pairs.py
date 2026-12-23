"""Paired cluster reweighting with paired classifier seeds (one detector seed per cell)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_cross_eval import HASHES, native, tag
from hmr_integrate_contrasts import reweight


def pairs(full):
    arms = [("none", "native"), ("masked", "fixed"), ("masked", "lin55")]
    if full:
        arms.extend([("raw", "fixed"), ("raw", "lin55")])
    for view, rule in arms:

        def t(k, view=view, rule=rule):
            return tag(k, view, rule)

        for name, k, ref in [
            ("Haar_on_RGB", "haar", "rgb"),
            ("MASK2_on_RGB", "mask2", "rgb"),
            ("Haar_on_MASK2", "haar_mask2", "mask2"),
            ("MASK2_on_Haar", "haar_mask2", "haar"),
            ("joint_on_RGB", "haar_mask2", "rgb"),
        ]:
            yield name, t(k), t(ref)
        if rule == "native":
            continue
        for k in HASHES:
            yield "ROI_on_native", t(k), native(k)
            if rule == "lin55":
                yield "fusion_on_fixed", t(k), tag(k, view, "fixed")
            if view == "raw":
                yield "attenuation_on_raw", tag(k, "masked", rule), t(k)
    yield "HM_ROI_on_native_Haar", tag("haar_mask2"), native("haar")


def compute(out):
    df = pd.read_csv(out / "seeds.csv")
    full = "raw" in set(df["view"])
    m = pd.read_csv(out / "means.csv").set_index("model")
    obj = pd.read_csv(out / "objects.csv")
    y = obj.class_id.to_numpy()
    photo = pd.read_csv(out / "photos.csv")
    ix, units = pd.factorize(photo.block, sort=True)
    assert len(units) == 71 and photo.image.tolist() == obj.image.unique().tolist()
    w = np.random.default_rng(261223).exponential(size=(5000, len(units)))[:, ix]
    omit = (np.arange(len(units))[:, None] != ix).astype(float)
    estimates = {}
    truths = {}
    stats = ["macro_f1", "macro_local", "macro_holes"]
    other = [
        "mask18",
        "macro21",
        "mask21",
        "correct",
        "correct_holes",
        "correct_local",
        "correct_unshared",
        "unmatched",
        "found",
        "correct_B",
        "correct_C",
    ]
    with np.load(out / "statistics.npz", allow_pickle=False) as z:
        for label, group in df.groupby("model"):
            keys = group.sort_values("seed").key.tolist()
            assert len(keys) == (1 if label.endswith("__native") else 3)
            counts = [z[k + "_stats"] for k in keys]
            vals = []
            for weights in [np.ones((1, len(ix))), w, omit]:
                vals.append(np.mean([reweight(a, weights) for a in counts], axis=0))
            np.testing.assert_allclose(vals[0][0], m.loc[label, stats].to_numpy(float))
            estimates[label] = vals
            truths[label] = obj[keys].to_numpy().T == y[None, :]
    rows = []
    for name, a, b in pairs(full):
        x = m.loc[a]
        ref = m.loc[b]
        t = {
            "contrast": name,
            "model": a,
            "ref": b,
            "view": x["view"],
            "rule": x.rule,
            "detector": x.detector,
        }
        for f in stats + other:
            t["delta_" + f] = float(
                (x[f] - ref[f])
                * (100 if f in stats + ["mask18", "macro21", "mask21"] else 1)
            )
        for j, key in enumerate(stats):
            draws = 100 * (estimates[a][1][:, j] - estimates[b][1][:, j])
            loo = 100 * (estimates[a][2][:, j] - estimates[b][2][:, j])
            t[key + "_lo"], t[key + "_hi"] = np.quantile(draws, [0.025, 0.975])
            t[key + "_loo_min"], t[key + "_loo_max"] = min(loo), max(loo)
        za = df.loc[df.model == a].sort_values("seed")
        zb = df.loc[df.model == b].sort_values("seed")
        for key in ["macro_f1", "mask18"]:
            delta = 100 * (za[key].to_numpy() - zb[key].to_numpy())
            t[key + "_pairedseed_min"] = delta.min()
            t[key + "_pairedseed_max"] = delta.max()
        for s, subset in [
            ("main", y < 18),
            ("local", y < 3),
            ("holes", y < 2),
            ("unshared", (y < 18) & ~obj.shared.to_numpy()),
        ]:
            for kind, changed in [
                ("gained", truths[a] & ~truths[b]),
                ("lost", truths[b] & ~truths[a]),
            ]:
                t[s + "_" + kind] = changed[:, subset].sum(1).mean()
                t[s + "_" + kind + "_all"] = changed[:, subset].all(0).sum()
        assert np.isclose(t["main_gained"] - t["main_lost"], t["delta_correct"])
        rows.append(t)
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
    cl = pd.read_csv(out / "classes.csv")
    per = (
        cl.groupby(["model", "id", "name"])[
            ["gt", "tp", "pred", "fp", "fn", "missed", "f1", "mask_ap"]
        ]
        .mean()
        .reset_index()
    )
    per.to_csv(out / "classes_mean.csv", index=False)
    effects = []
    for (view, rule), part in m.groupby(["view", "rule"]):
        for k in ["macro_f1", "mask18", "macro_local", "correct", "correct_local"]:
            r, h, u, l = part.set_index("detector").loc[list(HASHES), k].to_numpy()
            scale = 1 if k.startswith("correct") else 100
            effects.append(
                {
                    "view": view,
                    "rule": rule,
                    "metric": k,
                    "haar": scale * (h - r + l - u) / 2,
                    "mask2": scale * (u - r + l - h) / 2,
                    "interaction": scale * (l - h - u + r),
                }
            )
    pd.DataFrame(effects).to_csv(out / "factorial.csv", index=False)


if __name__ == "__main__":
    compute(Path(sys.argv[1]))
