"""Extra check of the older endpoint: change only agnostic_nms in the common validation grid."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from hmr_capture import capture
from hmr_integrate_capture import HASHES, check
from hmr_replay import GT, prepare
from hmr_score import cached, scores


def archive(root):
    base = root / "integration"
    data, gt = prepare(root)
    assert gt == json.loads(GT.read_text())
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for key in HASHES:
        f = base / "control" / key
        capture(
            data,
            check(key, base),
            f,
            "cpu",
            "NONE",
            640,
            False,
            gt,
            grid=2,
            agnostic=False,
        )
        meta, _, rows = cached(f)
        np.savez_compressed(
            base / "inputs" / ("control_" + key + ".npz"),
            meta=json.dumps(meta),
            **{f"{i}_{k}": x for i, r in enumerate(rows) for k, x in r.items()},
        )


def run(d, out):
    data = []
    with (d / "provenance/verifyr.json").open() as f:
        assert json.load(f)["arm"] == "RGB"
    for k, short in zip(HASHES, ["r", "h", "m", "hm"], strict=True):
        with np.load(d / ("control_" + k + ".npz"), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            assert (
                meta["detector"] == HASHES[k]
                and not meta["agnostic_nms"]
                and meta["count"] == 119
            )
            rows = [
                {f: z[f"{i}_{f}"] for f in ["key", "gt", "box", "mask", "conf", "cls"]}
                for i in range(119)
            ]
        with np.load(d / (k + "_rows.npz"), allow_pickle=False) as other:
            for i, r in enumerate(rows):
                assert str(r["key"]) == str(other[f"{i}_key"])
                np.testing.assert_array_equal(r["gt"], other[f"{i}_gt"])
        m = scores(rows)[0]
        assert abs(m["mask18"] - meta["metrics"]["mask_map50_95_18"]) < 0.001
        historical = json.loads((d / "provenance" / f"verify{short}.json").read_text())[
            "metrics"
        ]["mask_map50_95_18"]
        data.append(
            dict(detector=k, historical_mask18=historical, **m, **scores(rows, True))
        )
    import pandas as pd

    pd.DataFrame(data).to_csv(out / "control.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        archive(Path(sys.argv[2]))
    else:
        run(*map(Path, sys.argv[1:]))
