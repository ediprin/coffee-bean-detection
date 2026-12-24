"""Reproduce the list of B+C visual blocks spanning the two acquisition groups."""

import argparse
from pathlib import Path

import pandas as pd
from hmr_abc_audit import BLOCK_SHA, checked_file, required


def flagged(t):
    required(not t.duplicated(["image", "gt"]).any(), "Duplicate annotation")
    required(t.groupby("image").block.nunique().eq(1).all(), "Multiple blocks")
    cross = t.groupby("block").group.transform("nunique").gt(1)
    return t.loc[
        cross, ["block", "image", "group", "gt", "class_id", "cluster90"]
    ].sort_values(["block", "image", "gt"])


def run(reference, out):
    f = reference / "membership.csv"
    checked_file(f, BLOCK_SHA)
    t = flagged(pd.read_csv(f))
    required(
        len(t) == 18 and t.image.nunique() == 4 and set(t.block) == {16, 108},
        "Unexpected B/C overlap",
    )
    t.to_csv(out, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.reference, a.out)
