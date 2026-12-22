"""Regenerate the numerical results without images or neural checkpoints in a new folder."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

INPUTS = [
    "B.csv.gz",
    "B640.csv.gz",
    "C.csv.gz",
    "C640.csv.gz",
    "P.csv.gz",
    "P640.csv.gz",
    "spokes_B.npz",
    "spokes_C.npz",
    "spokes_P.npz",
    "base_proposals.csv",
    "frozen.npz",
    "native_cls.npy",
    "checks.csv",
    "gt_BC.csv",
    "gt_CB.csv",
    "assignment.csv",
    "patterns.csv",
    "overlap.csv.gz",
    "det_pairs.csv",
    "neighbors.csv.gz",
]
OUTPUTS = [
    "gt_BC_pred.csv.gz",
    "gt_CB_pred.csv.gz",
    "det_BC_pred.csv.gz",
    "det_labels.csv.gz",
    "ap.csv",
    "ap_fixed.csv",
    "fixed_BC_pred.csv.gz",
    "subsets.csv",
    "intervals.csv",
    "pattern_recall.csv",
    "by_pattern.csv",
    "oracle.csv",
    "means.csv",
    "seeds.csv",
    "blocks.csv",
    "photo_blocks.csv",
    "leave_one_block.csv",
    "control_means.csv",
    "control_seeds.csv",
    "control_intervals.csv",
    "order_means.csv",
    "order_intervals.csv",
    "order_seeds.csv",
    "cv_membership.csv",
    "cv_folds.csv",
    "cv_predictions.csv.gz",
    "cv_scores.csv",
    "cv_means.csv",
    "cv5_membership.csv.gz",
    "cv5_predictions.csv.gz",
    "cv5_scores.csv",
    "cv5_summary.csv",
] + [
    f"{task}_{tag}.csv.gz"
    for tag in ["order", "control"]
    for task in ["det_BC", "gt_BC", "gt_CB", "fixed_BC"]
]


def run(source, d):
    d.mkdir(exist_ok=False, parents=True)
    for name in INPUTS:
        shutil.copyfile(source / name, d / name)
    tools = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=os.pathsep.join([str(tools), str(tools.parent / "src")]),
    )

    def execute(name, *args):
        subprocess.run(
            [sys.executable, tools / f"hmr_local_{name}.py", *args], env=env, check=True
        )

    execute("study", d, "gt_BC", "gt_CB", "det_BC")
    execute("detector", "ap", d)
    execute("native", d)
    execute("stats", d)
    execute("blocks", d)
    execute("control", d)
    execute("order", d)
    execute("cv", d)
    execute("cv_repeat", d)
    execute("verify", d)
    for name in OUTPUTS:
        new = pd.read_csv(d / name)
        old = pd.read_csv(source / name)
        pd.testing.assert_frame_equal(new, old, rtol=1e-8, atol=1e-9)
    print(
        "Verified",
        len(OUTPUTS),
        "result tables against fresh fits and scoring.",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    run(a.source.resolve(), a.destination.resolve())
