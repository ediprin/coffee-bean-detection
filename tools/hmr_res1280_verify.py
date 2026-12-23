"""Replay paired evaluation using restored 640 scores and the archived 1280 predictions.

No images, checkpoints or GPU are needed. For Group A also require equality of
every individual prediction in the recovery archives and the packed input.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from hmr_res1280_checkpoint import DETECTOR, N, restore
from hmr_res1280_eval import run as evaluate
from hmr_res1280_scale import run as scale

SIZES = {"bc_iso": (119, 376, 302, "scale_bc"), "group_a": (N, 1352, 1160, "scale_a")}
METRICS = {
    "classes.csv",
    "contrasts.csv",
    "groups.csv",
    "means.csv",
    "objects.csv",
    "paired.csv",
    "seeds.csv",
    "stats.npz",
}
DIAGNOSTICS = {
    "directions.csv",
    "husk_sizes.csv",
    "label_matrix.csv",
    "object_shifts.csv",
    "train_sizes.csv",
}
ROW_KEYS = ("key", "gt", "gt_boxes", "box", "mask", "cls", "conf")


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_manifest(root, name):
    lines = (root / "inputs" / f"{name}.sha256").read_text().splitlines()
    want = [f"inputs/{name}/{x}" for x in ("meta.json", "rows.npz")]
    if sorted(lines) != sorted(f"{sha(root / p)}  {p}" for p in want):
        raise ValueError(f"Input checksum mismatch for {name}")


def compare_folder(actual, published, names):
    for folder in (actual, published):
        if {p.name for p in folder.iterdir()} != names:
            raise ValueError(f"Unexpected file list in {folder}")
    for filename in sorted(names):
        a, b = actual / filename, published / filename
        if filename.endswith(".csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(a), pd.read_csv(b), rtol=1e-6, atol=1e-6, check_exact=False
            )
        else:
            with (
                np.load(a, allow_pickle=False) as x,
                np.load(b, allow_pickle=False) as y,
            ):
                if not x.files or sorted(x.files) != sorted(y.files):
                    raise ValueError("Metric arrays differ")
                for key in x.files:
                    np.testing.assert_array_equal(x[key], y[key], strict=True)


def check_rows(rows_path, meta, raw=None):
    count = meta["count"]
    with np.load(rows_path, allow_pickle=False) as z:
        if sorted(z.files) != sorted(
            f"{i}_{k}" for i in range(count) for k in ROW_KEYS
        ):
            raise ValueError("Missing or extra prediction records")
        if raw is not None:
            for i in range(count):
                with np.load(raw / f"{i:05}.npz", allow_pickle=False) as r:
                    np.testing.assert_array_equal(r["input_hw"], meta["shapes"][i])
                    for key in ROW_KEYS:
                        np.testing.assert_array_equal(
                            r[key], z[f"{i}_{key}"], strict=True
                        )


def replay(reference, root, out, name):
    n, gt, main, folder = SIZES[name]
    check_manifest(root, name)
    inputs = root / "inputs"
    meta = json.loads((inputs / name / "meta.json").read_text())
    if meta["count"] != n or meta["detector"] != DETECTOR:
        raise ValueError("Wrong sample size or weights")
    if name == "group_a":
        with TemporaryDirectory(dir=out) as scratch:
            restored = Path(scratch) / "parts"
            count = restore(
                root / "checkpoints", inputs / "order_group_a.csv", restored
            )
            if count != n:
                raise ValueError("Incomplete recovery archives")
            check_rows(inputs / name / "rows.npz", meta, restored)
    else:
        check_rows(inputs / name / "rows.npz", meta)
    evaluate(reference, inputs, name, out / name)
    objects = pd.read_csv(out / name / "objects.csv")
    if (objects.image.nunique(), len(objects), int((objects.class_id < 18).sum())) != (
        n,
        gt,
        main,
    ):
        raise ValueError("Wrong evaluation cohort")
    scale(reference / "train.csv", out / name / "objects.csv", out / folder)
    compare_folder(out / name, root / "results" / name, METRICS)
    compare_folder(out / folder, root / "results" / folder, DIAGNOSTICS)
    print(
        "Verified",
        name,
        n,
        "photos,",
        gt,
        "annotations,",
        main,
        "main objects,",
        len(METRICS) + len(DIAGNOSTICS),
        "result files.",
        flush=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["reference", "study", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--splits", nargs="+", choices=list(SIZES), default=list(SIZES))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    for split in a.splits:
        replay(a.reference, a.study, a.out, split)
