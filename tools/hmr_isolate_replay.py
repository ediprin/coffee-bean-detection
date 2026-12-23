"""Re-fit the prespecified arms using stored features and compare the independent run."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def replay(reference, low, expected, out):
    out.mkdir(parents=True, exist_ok=False)
    tools = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join([str(tools.parent / "src"), str(tools)]),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        YOLO_CONFIG_DIR=str(out / "ultra"),
    )

    def run(what, *args):
        subprocess.run(
            [
                sys.executable,
                str(tools / ("hmr_isolate_" + what + ".py")),
                *map(str, args),
            ],
            check=True,
            env=env,
        )

    def fit(phase):
        run("fit", reference, low, out, phase)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(fit, ("mlp", "core", "shuffle", "resolution")))
    run("eval", reference, out)
    run("audit", reference / "inputs", out)
    tables = sorted(expected.glob("*.csv*"))
    predictions = sorted(expected.glob("*.npz"))
    assert tables and len(predictions) == 6
    for src in tables:
        pd.testing.assert_frame_equal(
            pd.read_csv(src), pd.read_csv(out / src.name), atol=1e-10, rtol=1e-9
        )
    for src in predictions:
        with (
            np.load(src, allow_pickle=False) as a,
            np.load(out / src.name, allow_pickle=False) as b,
        ):
            assert set(a.files) == set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
    for k, v in json.loads((expected / "agnostic.json").read_text()).items():
        np.testing.assert_allclose(
            json.loads((out / "agnostic.json").read_text())[k], v, rtol=0, atol=1e-10
        )
    print(
        "Replay verified",
        len(tables),
        "tables and",
        len(predictions),
        "prediction files, plus class-agnostic AP.",
    )


if __name__ == "__main__":
    replay(*(Path(x).resolve() for x in sys.argv[1:]))
