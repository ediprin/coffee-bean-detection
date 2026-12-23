"""Recalculate the archived detail control and verify the original run on all photos."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_cross_group_eval import ROI_V2_SHAS, T1_HAAR_SHA
from hmr_integrate_contrasts import reweight


def run(d, out):
    src = d / "resolution"
    hashes = json.loads((src / "sha256.json").read_text())
    ix = json.loads((src / "detectors.json").read_text())["hm_iso"]
    assert (
        ix["detector"] == T1_HAAR_SHA == hashes["best.pt"]
        and ix["policy"] == "ISO"
        and ix["size"] == 640
    )
    records = []
    diffs = []
    for seed in range(3):
        assert hashes[f"roi{seed}.pt"] == ROI_V2_SHAS[seed]
        with np.load(out / f"bc_iso_frozen_s{seed}.npz") as z:
            stats = z["BASE_stats"]
            cm = z["BASE_cm"]
            b = z["blocks"]
        with np.load(d / "bc_iso" / f"roi{seed}.npz") as z:
            keys = z["keys"]
        _, ids = np.unique(b, return_inverse=True)
        assert len(keys) == 119 and len(np.unique(ids)) == 71
        w = np.random.default_rng(271223).exponential(size=(5000, 71))[:, ids]
        for arm in ("orig", "low"):
            with np.load(src / f"{arm}_55_s{seed}.npz") as z:
                np.testing.assert_array_equal(keys, z["images"])
                if arm == "orig":
                    np.testing.assert_array_equal(stats, z["stats"])
                    np.testing.assert_array_equal(cm, z["confusion"])
                x = z["stats"]
                np.testing.assert_array_equal(x[:, 2], stats[:, 2])
                a = reweight(x, np.ones((1, len(x))))[0]
                diag = x.sum(0)[0]
                assert diag.sum() == np.diag(z["confusion"])[:18].sum()
                records.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "macro_f1": a[0],
                        "macro_local": a[1],
                        "macro_holes": a[2],
                        "correct": diag.sum(),
                        "normal": diag[10],
                        "local": diag[:3].sum(),
                        "holes": diag[:2].sum(),
                        "mask18": z["mask_ap"][:18].mean(),
                    }
                )
                if arm == "low":
                    diffs.append(100 * (reweight(x, w) - reweight(stats, w)))
    values = pd.DataFrame(records)
    values.to_csv(out / "resolution.csv", index=False)
    delta = values.query('arm=="low"').set_index("seed").drop(
        columns="arm"
    ) - values.query('arm=="orig"').set_index("seed").drop(columns="arm")
    summ = []
    for j, k in enumerate(["macro_f1", "macro_local", "macro_holes"]):
        lo, hi = np.quantile(np.mean(diffs, axis=0)[:, j], [0.025, 0.975])
        summ.append(
            {
                "metric": k,
                "delta": 100 * delta[k].mean(),
                "seed_min": 100 * delta[k].min(),
                "seed_max": 100 * delta[k].max(),
                "lo": lo,
                "hi": hi,
            }
        )
    pd.DataFrame(summ).to_csv(out / "resolution_contrasts.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
