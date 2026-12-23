"""Fixed-detector 1280 inference for the previously audited Fold A photographs."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from auliya_group_a_oneshot_eval import T1_HAAR_SHA
from hmr_capture import capture
from hmr_replay import _sha256, audit
from hmr_res1280_iso import cached_fields
from hmr_score import cached, scores

from coffee_detector.experiments.prepare_auliya_group_a_test import (
    validate_group_a_test,
)


def run(data_dir, weights, split_file, name, root, resume=None, reuse=False):
    if not __debug__ or _sha256(weights) != T1_HAAR_SHA:
        raise ValueError("Check runtime or detector hash")
    is_a = name == "group_a"
    paths = None
    if is_a:
        data, _ = validate_group_a_test(data_dir)
        paths = {
            str((data.parent / line).resolve()): str(Path(line))
            for line in (data.parent / "test.txt").read_text().splitlines()
        }
    else:
        data = data_dir / "data.yaml"
    pipe, _ = audit.load_pipeline()
    assert pipe.POLICIES["ISO"] == (0.12, 0, 0.5)
    images = paths if is_a else pipe.paths_for(data, "val")
    split = pd.read_csv(split_file)
    tab = split.loc[split.split == ("test" if is_a else "val")]
    digests = tab.groupby("image").digest.first().to_dict()
    assert len(images) == len(digests) == (1351 if is_a else 119)
    for path, key in images.items():
        if _sha256(Path(path)) != digests[key]:
            raise ValueError("Photograph differs " + key)
    root.mkdir(parents=True, exist_ok=True)
    cache = root / ("cache_" + name)
    with cached_fields(pipe) if reuse else nullcontext():
        capture(
            data,
            weights,
            cache,
            "cpu",
            "ISO",
            1280,
            False,
            grid=2,
            test_paths=paths,
            agnostic=True,
            batch_size=4,
            record_gt_boxes=True,
            resume=resume,
        )
    index, files, rows = cached(cache)
    assert len(rows) == len(images)
    dims = []
    for f, r in zip(files, rows, strict=True):
        ident = str(r["key"])
        tab_y = tab.loc[tab.image == ident].sort_values("gt_index")
        np.testing.assert_array_equal(
            np.sort(r["gt"]), np.sort(tab_y.class_id.to_numpy())
        )
        with np.load(f, allow_pickle=False) as z:
            dims.append(z["input_hw"])
            r["gt_boxes"] = z["gt_boxes"]
    m, *_ = scores(rows)
    assert abs(m["mask18"] - index["metrics"]["mask_map50_95_18"]) < 0.001
    dest = root / "inputs" / name
    dest.mkdir(exist_ok=False, parents=True)
    index["iso_mask_cache"] = reuse
    index["manifest"] = _sha256(split_file)
    index["shapes"] = np.array(dims).tolist()
    (dest / "meta.json").write_text(json.dumps(index, indent=2) + "\n")
    np.savez_compressed(
        dest / "rows.npz",
        **{f"{i}_{k}": v for i, r in enumerate(rows) for k, v in r.items()},
    )
    print(
        "COMPLETED",
        name,
        len(rows),
        m["correct"],
        m["macro_f1"],
        m["mask18"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("name", choices=("group_a", "bc_iso"))
    p.add_argument("out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--count", type=int)
    p.add_argument("--reuse-masks", action="store_true")
    args = p.parse_args()
    if (args.count is None) != (args.resume_from is None):
        p.error("Give both resume arguments together")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    run(
        args.data.resolve(),
        args.weights,
        args.manifest,
        args.name,
        args.out.resolve(),
        (args.resume_from, args.count) if args.resume_from else None,
        args.reuse_masks,
    )
