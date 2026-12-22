"""Fit from saved representations, without network access, then compare predictions and scores."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def replay(d, src, o):
    o.mkdir(parents=True, exist_ok=False)
    tools = Path(__file__).resolve().parent
    for file in [
        "encoder.json",
        "B_embedding.npy",
        "C_embedding.npy",
        "P_embedding.npy",
    ]:
        shutil.copyfile(src / file, o / file)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join([str(tools.parent / "src"), str(tools)]),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        YOLO_CONFIG_DIR=str(o / "ultra"),
    )

    def call(name, *args):
        return [sys.executable, str(tools / f"hmr_convnext_{name}.py"), *map(str, args)]

    def parallel(cmds):
        jobs = [subprocess.Popen(args, env=env) for args in cmds]
        results = [job.wait() for job in jobs]
        if any(results):
            raise RuntimeError(results)

    parallel([call("models", d, o, k, "all") for k in range(3)])
    subprocess.run(call("eval", d, o, "all"), env=env, check=True)
    subprocess.run(call("misses", d, o), env=env, check=True)
    parallel(
        [
            call("stats", d, o),
            call("predict", "export", d, o, d / "pilot_contract.json"),
            *[call("permute", d, o, i, j) for i, j in [(0, 11), (11, 21), (21, 31)]],
        ]
    )
    subprocess.run(call("permute", o), env=env, check=True)
    n = 0
    for orig in sorted(src.glob("*.csv*")):
        if orig.name == "inference_check.csv":
            continue
        pd.testing.assert_frame_equal(
            pd.read_csv(orig), pd.read_csv(o / orig.name), atol=1e-9, rtol=1e-8
        )
        n += 1
    files = [*src.glob("*.npz"), src / "heads/ridge_B.npz"]
    for orig in files:
        with np.load(orig) as a, np.load(o / orig.relative_to(src)) as b:
            assert set(a.files) == set(b.files)
            for key in a.files:
                if a[key].dtype.kind == "f":
                    np.testing.assert_allclose(a[key], b[key], atol=1e-9, rtol=1e-8)
                else:
                    np.testing.assert_array_equal(a[key], b[key])
    print("Verified", n, "tables and", len(files), "NPZ archives.")


if __name__ == "__main__":
    replay(*(Path(k).resolve() for k in sys.argv[1:]))
