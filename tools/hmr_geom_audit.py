"""Independently verify training controls and compare raw probabilities per candidate."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_geom_model import ARMS


def run(out, seeds=range(3)):
    rows = []
    for seed in seeds:
        logs = pd.read_csv(out / f"train_s{seed}.csv")
        assert set(logs.arm) == set(ARMS) and set(logs.seed) == {seed}
        assert set(logs.epoch) == set(range(1, 26)) and len(logs) == 25 * len(ARMS)
        assert not logs.duplicated(["arm", "epoch"]).any()
        assert logs.init.nunique() == 1
        assert (
            logs.groupby("epoch")[["order", "dropout_rng", "lr"]]
            .nunique()
            .eq(1)
            .all()
            .all()
        )
        assert logs.order.nunique() == logs.dropout_rng.nunique() == 25
        assert np.isfinite(logs.loss).all()
        with np.load(out / f"heads_s{seed}.npz", allow_pickle=False) as heads:
            w = {
                a: np.concatenate(
                    [
                        heads[k].flatten()
                        for k in sorted(heads.files)
                        if k.startswith(a + "__")
                    ]
                )
                for a in ARMS
            }
        assert all(np.isfinite(x).all() and len(x) == len(w["REL"]) for x in w.values())
        assert len({x.tobytes() for x in w.values()}) == len(ARMS)
        for name in ["bc_iso", "group_a"]:
            pth = out / f"{name}_refit_s{seed}"
            metrics = pd.read_csv(str(pth) + "_metrics.csv").set_index("arm")
            with np.load(str(pth) + ".npz", allow_pickle=False) as pred:
                base = pred["REL_prob"]
                for arm in ARMS[1:]:
                    p = pred[arm + "_prob"]
                    assert p.shape == base.shape and p.shape[1] == 21
                    assert np.isfinite(p).all() and p.min() >= 0
                    np.testing.assert_allclose(p.sum(1), 1, rtol=1e-6)
                    diff = np.abs(p - base)
                    tv = 0.5 * diff.sum(1)
                    flips = int((p.argmax(1) != base.argmax(1)).sum())
                    assert flips == metrics.loc[arm, "roi_flips"]
                    assert tv.max() > 0 and np.isclose(
                        tv.mean(), metrics.loc[arm, "tv_mean"]
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "split": name,
                            "common_init": logs.init.iloc[0],
                            "paired_epochs": 25,
                            "weight_max_abs": np.abs(w[arm] - w["REL"]).max(),
                            "n": len(p),
                            "prob_max_abs": diff.max(),
                            "tv_mean": tv.mean(),
                            "roi_flips": flips,
                        }
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "parameter_checks.csv", index=False)
    print(
        "Checked parameter differences and decision changes for",
        len(rows),
        "comparisons.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
