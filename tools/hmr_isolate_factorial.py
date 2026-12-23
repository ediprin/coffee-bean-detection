"""Marginal changes over the four matched settings of the other two branches."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def code(tokens):
    v = "".join(tokens)
    return "SGL" if v == "hhh" else "res_" + v


def factorial(summary):
    rows = []
    for (task, scope), t in summary[summary["head"] == "ridge"].groupby(
        ["task", "subset"]
    ):
        t = t.set_index("model")
        for j, branch in enumerate("SGL"):
            for metric in ["macro18", "mean_f1_holes"]:
                pairs = []
                for other in itertools.product("hl", repeat=2):
                    high = code(other[:j] + ("h",) + other[j:])
                    low = code(other[:j] + ("l",) + other[j:])
                    delta = 100 * (t.loc[high, metric] - t.loc[low, metric])
                    pairs.append(delta)
                rows.append(
                    {
                        "task": task,
                        "subset": scope,
                        "branch": branch,
                        "metric": metric,
                        "mean_pp": np.mean(pairs),
                        "wins": sum(x > 0 for x in pairs),
                        **dict(
                            zip(
                                ("hh_pp", "hl_pp", "lh_pp", "ll_pp"), pairs, strict=True
                            )
                        ),
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    x = Path(sys.argv[1])
    df = factorial(pd.read_csv(x / "summary.csv"))
    df.to_csv(sys.argv[2], index=False)
