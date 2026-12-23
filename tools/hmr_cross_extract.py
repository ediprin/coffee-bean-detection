"""Verify proposal content, then extract ROI v2 probabilities with unchanged weights."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from hmr_integrate_align import verify
from hmr_integrate_capture import HASHES
from hmr_integrate_eval import get_rows
from hmr_integrate_roi import model_hash
from hmr_replay import _sha256
from hmr_score import cached, infer

from coffee_detector.auliya_roi_classifier import ROIFineGrainedClassifier


def extract(base, dest, views):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    verify(dest / "provenance")
    for view in views:
        assert view in ["orig", "raw"]
        for key in HASHES:
            index, paths, rows = cached(base / "cache" / key)
            ix, ref = get_rows(dest, key)
            assert index == ix
            sha = hashlib.sha256()
            for p, r, a in zip(paths, rows, ref, strict=True):
                for f in a:
                    np.testing.assert_array_equal(a[f], r[f])
                with np.load(p, allow_pickle=False) as z:
                    assert z[view].shape == (len(r["s1"]), 224, 224, 3)
                    sha.update(z[view].tobytes())
            with np.load(
                base / "inputs" / f"{key}_{view}.npz", allow_pickle=False
            ) as z:
                assert str(z["input_sha256"]) == sha.hexdigest()
            keys = np.array([str(r["key"]) for r in rows])
            lengths = np.array([len(r["s1"]) for r in rows])
            for seed in range(3):
                path = dest / f"{key}_{view}_s{seed}.npz"
                if path.exists():
                    with np.load(path) as z:
                        assert (
                            z["checkpoint"] == model_hash(seed)
                            and str(z["crop_sha256"]) == sha.hexdigest()
                        )
                        np.testing.assert_array_equal(z["keys"], keys)
                        np.testing.assert_array_equal(z["lengths"], lengths)
                    continue
                ck = base / f"roi{seed}.pt"
                assert _sha256(ck) == model_hash(seed)
                if key == "haar_mask2":
                    with np.load(base / "inputs" / f"roi_{view}_s{seed}.npz") as z:
                        np.testing.assert_array_equal(z["keys"], keys)
                        np.testing.assert_array_equal(z["lengths"], lengths)
                        assert str(z["checkpoint"]) == model_hash(seed)
                        probs = z["probs"]
                    ms = 0
                else:
                    model = ROIFineGrainedClassifier(pretrained=False).eval()
                    state = torch.load(ck, map_location="cpu", weights_only=True)
                    assert state["seed"] == seed and state["bg_alpha"] == 0.35
                    model.load_state_dict(state["model"])
                    chunks, ms = infer(paths, model, view, "relative", "cpu")
                    probs = np.concatenate(chunks)
                assert probs.shape == (lengths.sum(), 21)
                np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
                np.savez_compressed(
                    path,
                    probs=probs,
                    checkpoint=model_hash(seed),
                    keys=keys,
                    lengths=lengths,
                    crop_sha256=sha.hexdigest(),
                )
                print(view, key, seed, len(probs), round(ms, 2), flush=True)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
