"""Replay all interventions, refit paired heads and compare to the shipped reference."""

import argparse
from pathlib import Path

import hmr_geom_audit as audit
import hmr_geom_binary as binary
import hmr_geom_eval as compare
import hmr_geom_fusion as fusion
import hmr_geom_match as matched
import hmr_geom_normal as normal
import hmr_geom_rank as rank
import hmr_geom_resolution as archive
import hmr_geom_summary as aggregation
import numpy as np
import pandas as pd
import torch


def verify(out, ref):
    a = {p.name for p in out.iterdir() if p.is_file()}
    b = {p.name for p in ref.iterdir() if p.is_file()}
    if a != b:
        raise ValueError(f"Unexpected file difference {sorted(a ^ b)}")
    for filename in sorted(a):
        if filename.endswith(".csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(out / filename),
                pd.read_csv(ref / filename),
                atol=1e-6,
                rtol=1e-6,
                check_exact=False,
            )
        elif filename.endswith(".npz"):
            with (
                np.load(out / filename, allow_pickle=False) as x,
                np.load(ref / filename, allow_pickle=False) as y,
            ):
                if set(x.files) != set(y.files):
                    raise ValueError("Array keys mismatch")
                for k in x.files:
                    if x[k].dtype.kind in ("i", "b", "u", "U"):
                        np.testing.assert_array_equal(x[k], y[k])
                    else:
                        np.testing.assert_allclose(x[k], y[k], atol=1e-6, rtol=1e-6)
        else:
            raise ValueError(filename)
    print(
        "Verified",
        len(a),
        "result files, including decisions, fitted heads and confusion matrices.",
        flush=True,
    )


def run(d, out):
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=False, parents=True)
    matched.run(d, out)
    for split in compare.SPLITS:
        compare.frozen_run(d, out, split, range(3))
    archive.run(d, out)
    rank.run(d, out)
    normal.run(d, out)
    fusion.run(d, out)
    binary.run(d, out, range(3))
    binary.summary(out)
    compare.refit_run(d, out, range(3))
    aggregation.run(out, full=True)
    audit.run(out)
    print("Completed all geometry and confidence controls.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", type=Path)
    args = p.parse_args()
    run(args.inputs, args.output)
    if args.verify:
        verify(args.output, args.verify)
