"""Bridge from the optional B+C source archive to the image-free replay format."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmr_integrate_align import verify
from hmr_local_cv import shared_blocks


def stage(root, inputs):
    base = root / "integration"
    d = base / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    for file in [
        *inputs.glob("provenance/*.json"),
        *inputs.glob("provenance/*.csv"),
        inputs / "design.md",
    ]:
        dest = d / file.relative_to(inputs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if file.resolve() != dest.resolve():
            shutil.copyfile(file, dest)
    verify(d / "provenance")
    p = pd.read_csv(inputs / "membership.csv")
    assert np.array_equal(shared_blocks(p), p.block)
    p["id"] = np.arange(len(p))
    m = root / "fusion_inputs"
    m.mkdir(exist_ok=True)
    p[["id", "group", "image", "gt", "class_id", "cluster90"]].to_csv(
        m / "patterns.csv", index=False
    )
    p[["id", "image", "class_id", "cluster90", "block"]].to_csv(
        m / "cv5_membership.csv.gz", index=False
    )


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
