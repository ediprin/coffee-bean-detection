"""Reproduce the four historical Fold A detectors at a common evaluation grid."""

import json
import sys
from pathlib import Path

import cv2
import torch
from hmr_capture import capture
from hmr_replay import GT, _sha256, prepare

HASHES = {
    "rgb": "dbee92959b1d6ddb0011108382ead91aba59448dfe6f1722a9ce8d4931874953",
    "haar": "001eb28676f992384ea9bcee84a32c8b8b55bb7b010fd74bc47f13a0a77cd5d6",
    "mask2": "0f6ce3060632d81de84c4022041a53c7526086481317bd5a51b9aab79c2edcbb",
    "haar_mask2": "454670887bb0ee7a941d43af92cda3f31279aa384bbbd682a4c71b6de2be1dcb",
}


def check(arm, base):
    ck = base / (arm + ".pt")
    if _sha256(ck) != HASHES[arm]:
        raise ValueError(f"Unexpected detector checkpoint for {arm}")
    return ck


def main(root, base, runs):
    data, gt = prepare(root)
    assert gt == json.loads(GT.read_text()) and len(gt) == 119
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for k in runs:
        arm = "rgb" if k == "rgb1280" else k
        ck = check(arm, base)
        capture(
            data,
            ck,
            base / "cache" / k,
            "cpu",
            "NONE",
            1280 if k == "rgb1280" else 640,
            k != "rgb1280",
            gt,
            grid=2,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:])
