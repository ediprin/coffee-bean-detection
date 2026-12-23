"""Replay frozen Group A top1 and ROI predictions using the corrected mapping."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from auliya_group_a_oneshot_eval import ROI_V2_SHAS, T1_HAAR_SHA
from hmr_capture import capture
from hmr_replay import GT, _sha256, audit
from hmr_score import cached, infer

from coffee_detector.auliya_roi_classifier import ROIFineGrainedClassifier
from coffee_detector.experiments.prepare_auliya_group_a_test import (
    validate_group_a_test,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("checkpoints", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay-previously-tested-group-a", action="store_true")
    mode.add_argument("--validation-data", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    root = a.root.resolve()
    is_test = a.replay_previously_tested_group_a
    name = "group_a" if is_test else "bc_iso"
    if is_test:
        data, contract = validate_group_a_test(root / "official")
    else:
        data, contract = (
            a.validation_data.resolve(),
            {"role": "validation", "gt_sha256": _sha256(GT)},
        )
    target = root / "inputs" / name
    target.mkdir(exist_ok=False, parents=True)
    t1 = a.checkpoints / "t1.pt"
    ck = {s: a.checkpoints / f"roi{s}.pt" for s in ROI_V2_SHAS}
    if _sha256(t1) != T1_HAAR_SHA or any(
        _sha256(ck[s]) != v for s, v in ROI_V2_SHAS.items()
    ):
        raise ValueError("Checkpoint mismatch")
    pipe, _ = audit.load_pipeline()
    if pipe.POLICIES["ISO"] != (0.12, 0, 0.5):
        raise ValueError("Policy mismatch")
    paths = None
    if is_test:
        paths = {
            str((data.parent / line).resolve()): str(Path(line))
            for line in (data.parent / "test.txt").read_text().splitlines()
        }
        if len(paths) != 1351:
            raise ValueError("Wrong split")
    cache = root / ("cache_" + name)
    capture(
        data,
        t1,
        cache,
        "cpu",
        "ISO",
        640,
        True,
        grid=2,
        test_paths=paths,
        fingerprints=None if is_test else json.loads(GT.read_text()),
    )
    index, files, rows = cached(cache)
    (target / "meta.json").write_text(
        json.dumps(
            {"index": index, "contract": contract, "roi_hashes": ROI_V2_SHAS}, indent=2
        )
    )
    np.savez_compressed(
        target / "rows.npz",
        **{f"{i}_{k}": v for i, r in enumerate(rows) for k, v in r.items()},
    )
    keys = np.asarray([str(r["key"]) for r in rows])
    lengths = np.asarray([len(r["s1"]) for r in rows])
    sha = hashlib.sha256()
    for f in files:
        with np.load(f) as z:
            sha.update(z["orig"].tobytes())
            sha.update(z["relative"].tobytes())
    for seed, path in ck.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["seed"] != seed or state["bg_alpha"] != 0.35:
            raise ValueError("ROI configuration")
        model = ROIFineGrainedClassifier(pretrained=False).eval()
        model.load_state_dict(state["model"])
        parts = []
        for i in range(0, len(files), 128):
            q, ms = infer(files[i : i + 128], model, "orig", "relative", "cpu")
            parts.extend(q)
            print("ROI", seed, len(parts), round(ms, 2), flush=True)
        probs = np.concatenate(parts)
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        np.savez_compressed(
            target / f"roi{seed}.npz",
            keys=keys,
            lengths=lengths,
            checkpoint=ROI_V2_SHAS[seed],
            probs=probs,
            crop_sha256=sha.hexdigest(),
        )


if __name__ == "__main__":
    main()
