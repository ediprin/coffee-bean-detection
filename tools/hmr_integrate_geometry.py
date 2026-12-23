"""Separate mask fidelity from class scores on the intersection of located instances."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from auliya_complementarity_audit import match
from hmr_integrate_capture import HASHES
from hmr_integrate_eval import get_rows
from hmr_integrate_fit import members


def summarize(tab, out):
    cases = tab[tab.class_id < 18].copy()
    common = cases.dropna(subset=[k + "_mask" for k in HASHES])
    rows = []
    v, b = pd.factorize(common.block, sort=True)
    rng = np.random.default_rng(261223)
    w = rng.exponential(size=(5000, len(b)))[:, v]
    for label, required in [("18", 18), ("local", 3), ("holes", 2)]:
        keep = (common.class_id < required).to_numpy()
        mask_weights = w[:, keep] / w[:, keep].sum(1, keepdims=True)
        for key in ["box", "mask"]:
            for k in HASHES:
                x = common[k + "_" + key].to_numpy()[keep]
                row = {
                    "group": label,
                    "measure": key,
                    "model": k,
                    "n": len(x),
                    "mean": x.mean(),
                    "median": np.median(x),
                    "at90": (x >= 0.9).sum(),
                    "at95": (x >= 0.95).sum(),
                }
                for ref in ["rgb", "haar", "mask2"]:
                    y = common[ref + "_" + key].to_numpy()[keep]
                    lo, hi = np.quantile(100 * (mask_weights @ (x - y)), [0.025, 0.975])
                    row.update(
                        {
                            ref + "_pp": 100 * (x - y).mean(),
                            ref + "_lo": lo,
                            ref + "_hi": hi,
                            ref + "_win": (x > y).sum(),
                            ref + "_loss": (x < y).sum(),
                        }
                    )
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "geometry_summary.csv", index=False)
    tab.to_csv(out / "geometry.csv", index=False)


def run(d, out):
    _, v = members(d)
    tab = v[["image", "gt", "order", "class_id", "block"]].copy()
    positions = v.groupby("image").indices
    for k in HASHES:
        _, rows = get_rows(d, k)
        for kind in ["mask", "box"]:
            values = np.full(len(v), np.nan)
            for r in rows:
                ix = positions[str(r["key"])]
                for a, b in match(r["box"], r["conf"], 0.25, 0.50).items():
                    values[ix[a]] = r[kind][a, b]
            tab[k + "_" + kind] = values
    summarize(tab, out)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
