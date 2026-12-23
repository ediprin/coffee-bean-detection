"""Replay the integration study without coffee images or downloads. Run with Python 3.12."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hmr_integrate_align import verify
from hmr_integrate_contrasts import run as contrast
from hmr_integrate_control import run as control
from hmr_integrate_eval import evaluate
from hmr_integrate_fit import fit
from hmr_integrate_geometry import run as geometry
from hmr_integrate_roi import replay as roi


def compare(out, ref):
    for name in [
        "metrics",
        "contrasts",
        "classes",
        "geometry_summary",
        "geometry",
        "calibration",
        "folds",
        "factorial",
        "photos",
        "control",
        "roi_mean",
        "roi_seeds",
        "roi_contrasts",
        "roi_predictions",
        "objects",
    ]:
        filename = name + (".csv.gz" if name == "objects" else ".csv")
        a = pd.read_csv(out / filename)
        b = pd.read_csv(ref / filename)
        pd.testing.assert_frame_equal(a, b, atol=1e-7, rtol=1e-7)
    for name in [
        "logits",
        "statistics",
        "roi_statistics",
        "heads/full_raw_SCL",
        "heads/full_masked_SCL",
    ]:
        with (
            np.load(out / f"{name}.npz", allow_pickle=False) as a,
            np.load(ref / f"{name}.npz", allow_pickle=False) as b,
        ):
            assert set(a) == set(b)
            for k in a.files:
                np.testing.assert_allclose(a[k], b[k], rtol=1e-7, atol=1e-7)
    print(
        "Verified all tables, objects, logits, fitted heads, confusion matrices and image statistics."
    )


def replay(d, out, skip_control=False):
    torch.set_num_threads(1)
    verify(d / "provenance")
    out.mkdir(parents=True, exist_ok=True)
    geometry(d, out)
    fit(d, out)
    evaluate(d, out)
    contrast(out)
    if not skip_control:
        control(d, out)
        roi(d, out)
    check = pd.read_csv(out / "metrics.csv")
    assert (
        len(check) == 132 and check.tag.nunique() == 132 and (check.total == 302).all()
    )
    print(
        check[
            (check.rule == "native")
            | (
                (check.arm == "SCL")
                & (check.study == "full")
                & (check["view"] == "raw")
            )
        ][["detector", "rule", "macro_f1", "correct", "correct_local", "mask18"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", type=Path)
    p.add_argument("--skip-control", action="store_true")
    a = p.parse_args()
    if a.verify and a.output.resolve() == a.verify.resolve():
        p.error("Use separate reference and output folders")
    replay(a.inputs, a.output, a.skip_control)
    if a.verify:
        compare(a.output, a.verify)
