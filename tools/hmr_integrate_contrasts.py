"""Paired gains, reversals and descriptive block reweighting. Not multi-seed uncertainty."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_integrate_capture import HASHES


def tag(k, arm=None, rule="fixed", view="raw", study="full"):
    if arm is None:
        return k + "__native__none__none__native"
    return f"{k}__{study}__{view}__{arm}__{rule}"


def comparisons():
    for cond in [
        (),
        ("SCL",),
        ("SCL", "lin55"),
        ("SCL", "fixed", "masked"),
        ("SCL", "lin55", "masked"),
        ("SCL", "fixed", "raw", "purged"),
        ("SCL", "lin55", "raw", "purged"),
    ]:
        for name, k, a in [
            ("Haar_without_MASK2", "haar", "rgb"),
            ("Haar_with_MASK2", "haar_mask2", "mask2"),
            ("MASK2_without_Haar", "mask2", "rgb"),
            ("MASK2_with_Haar", "haar_mask2", "haar"),
            ("both_vs_RGB", "haar_mask2", "rgb"),
        ]:
            yield name, tag(k, *cond), tag(a, *cond)
    for k in HASHES:
        for view in ["raw", "masked"]:
            for r in ["fixed", "lin55"]:
                for study in ["full", "purged"]:
                    z = tag(k, "SCL", r, view, study)
                    yield "vs_native", z, tag(k)
                    yield "add_local", z, tag(k, "SC", r, view, study)
                    yield "vs_semantic", z, tag(k, "S", r, view, study)
                    if study == "full":
                        yield "add_color", z, tag(k, "SL", r, view)
                        yield "add_geometry", tag(k, "SGL", r, view), z
                        yield (
                            "color_without_local",
                            tag(k, "SC", r, view),
                            tag(k, "S", r, view),
                        )
                    else:
                        yield "purge", z, tag(k, "SCL", r, view)
                    if view == "masked":
                        yield "attenuate_background", z, tag(k, "SCL", r, "raw", study)
                    if r == "lin55":
                        yield "mix_scores", z, tag(k, "SCL", "fixed", view, study)
    for r in ["fixed", "lin55"]:
        yield "end_to_end_vs_RGB", tag("haar_mask2", "SCL", r), tag("rgb")
        yield "end_to_end_vs_Haar", tag("haar_mask2", "SCL", r), tag("haar")


def reweight(data, w):
    z = (w @ data.reshape(len(data), -1)).reshape(len(w), 3, 18)
    f = 2 * z[:, 0] / (z[:, 1] + z[:, 2])
    return np.stack([f.mean(1), f[:, :3].mean(1), f[:, :2].mean(1)], axis=1)


def run(out):
    m = pd.read_csv(out / "metrics.csv").set_index("tag")
    o = pd.read_csv(out / "objects.csv.gz")
    ph = pd.read_csv(out / "photos.csv")
    ix, blocks = pd.factorize(ph.block, sort=True)
    assert len(ph) == 119 and len(blocks) == 71
    rng = np.random.default_rng(261223)
    weights = rng.exponential(size=(5000, len(blocks)))[:, ix]
    loo = (np.arange(len(blocks))[:, None] != ix).astype(float)
    metrics = ["macro_f1", "macro_local", "macro_holes"]
    lookup = {}
    with np.load(out / "statistics.npz") as all_stats:
        for name, v in m.iterrows():
            z = all_stats[name + "_stats"]
            np.testing.assert_allclose(
                reweight(z, np.ones((1, len(z))))[0],
                v[metrics].astype(float).to_numpy(),
            )
            lookup[name] = (reweight(z, weights), reweight(z, loo))
    rows = []
    q = o.class_id.to_numpy()
    conditions = {
        "main": q < 18,
        "holes": q < 2,
        "local": q < 3,
        "beans": q < 12,
        "skin": (q >= 12) & (q < 18),
        "unshared": (q < 18) & (~o.shared.to_numpy()),
        "shared": (q < 18) & o.shared.to_numpy(),
        "all": q < 21,
    }
    for label, new, ref in comparisons():
        x, y = m.loc[new], m.loc[ref]
        delta = {
            "contrast": label,
            "model": new,
            "ref": ref,
            "detector": x.detector,
            "study": x.study,
            "view": x["view"],
            "rule": x.rule,
        }
        for key in metrics + [
            "mask18",
            "macro21",
            "mask21",
            "agn_mask",
            "macro_skin",
            "macro_beans",
        ]:
            delta["pp_" + key] = 100 * (x[key] - y[key])
        a, b = o[new].to_numpy() == q, o[ref].to_numpy() == q
        for key, subset in conditions.items():
            delta[key + "_win"] = np.count_nonzero(subset & a & ~b)
            delta[key + "_loss"] = np.count_nonzero(subset & ~a & b)
        assert delta["main_win"] - delta["main_loss"] == x.correct - y.correct
        for j, key in enumerate(metrics):
            z = 100 * (lookup[new][0][:, j] - lookup[ref][0][:, j])
            low, high = np.quantile(z, [0.025, 0.975])
            left = 100 * (lookup[new][1][:, j] - lookup[ref][1][:, j])
            delta.update(
                {
                    key + "_lo": low,
                    key + "_hi": high,
                    key + "_loo_min": min(left),
                    key + "_loo_max": max(left),
                }
            )
        rows.append(delta)
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
    # Descriptive 2-by-2 contrasts across trained detector configurations.
    data = []
    for (study, view, arm, rule), g in m.groupby(["study", "view", "arm", "rule"]):
        for key in [
            "macro_f1",
            "mask18",
            "agn_mask",
            "macro_local",
            "macro_holes",
            "correct",
            "correct_local",
        ]:
            r, h, v, b = g.set_index("detector").loc[list(HASHES), key].to_numpy()
            scale = 1 if key.startswith("correct") else 100
            data.append(
                {
                    "study": study,
                    "view": view,
                    "arm": arm,
                    "rule": rule,
                    "metric": key,
                    "Haar": scale * ((b - v) + (h - r)) / 2,
                    "MASK2": scale * ((b - h) + (v - r)) / 2,
                    "interaction": scale * ((b - v) - (h - r)),
                    "joint": scale * (b - r),
                }
            )
    pd.DataFrame(data).to_csv(out / "factorial.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
