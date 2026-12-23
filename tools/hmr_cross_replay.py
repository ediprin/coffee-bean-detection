"""Rebuild all reported tables from saved predictions. CPU only, no image downloads."""

import argparse
from pathlib import Path

import hmr_cross_errors as errors
import hmr_cross_eval as val
import hmr_cross_group_eval as test
import hmr_cross_iso as iso
import hmr_cross_pairs as pairs
import hmr_cross_small_eval as small
import numpy as np
import pandas as pd
import torch


def compare(out, ref):
    files = {p.name for p in ref.iterdir() if p.is_file()}
    if files != {p.name for p in out.iterdir() if p.is_file()}:
        raise ValueError("Reference and replay file lists differ")
    for f in sorted(files):
        if f.endswith(".csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(out / f), pd.read_csv(ref / f), atol=1e-7, rtol=1e-7
            )
        elif f.endswith(".npz"):
            with (
                np.load(out / f, allow_pickle=False) as a,
                np.load(ref / f, allow_pickle=False) as b,
            ):
                if set(a.files) != set(b.files):
                    raise ValueError("Matrix list differs")
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
        else:
            raise ValueError("Unrecognized reference file")
    print(
        "Verified",
        len(files),
        "tables and matrix files, including per-object decisions.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", type=Path)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    if a.output.exists():
        raise FileExistsError("Choose a fresh replay folder")
    torch.set_num_threads(1)
    val.run(a.inputs, a.output)
    pairs.compute(a.output)
    small.run(a.inputs, a.output)
    iso.run(a.inputs, a.output)
    test.run(a.inputs, a.output)
    errors.run(a.output)
    if a.verify:
        compare(a.output, a.verify)


if __name__ == "__main__":
    main()
