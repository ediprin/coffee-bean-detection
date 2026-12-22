"""Reconstruct 640 RGB without mask suppression for the fourth factorial condition."""

import sys
from pathlib import Path

import cv2
import numpy as np
from hmr_bc_train import pixels

from coffee_detector.auliya_roi_classifier import crop_mask_guided_roi_rgb


def build(b, *, full_size=False):
    cv2.setNumThreads(1)
    chunks = []
    for k, path in enumerate(sorted((b / "proposals").glob("*.npz"))):
        with np.load(path) as z:
            key = str(z["key"])
            rgb = cv2.cvtColor(cv2.imread(str(b / "dev" / key)), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            ih, iw = z["input_hw"]
            gain = 640 / max(h, w)
            nh, nw = round(h * gain), round(w * gain)
            px, py = (iw - nw) // 2, (ih - nh) // 2
            boxes = z["boxes"][z["conf"] >= 0.05].copy()
            boxes[:, 0::2] = ((boxes[:, 0::2] - int(px)) / gain).clip(0, w)
            boxes[:, 1::2] = ((boxes[:, 1::2] - int(py)) / gain).clip(0, h)
            if not len(boxes):
                continue

            def crop(im, boxes=boxes):
                return np.stack(
                    [crop_mask_guided_roi_rgb(im, tuple(x.tolist())) for x in boxes]
                )

            if not np.array_equal(crop(rgb), z["raw"]):
                raise ValueError(f"Unmatched box transformation at {key}")
            low = cv2.resize(cv2.resize(rgb, (nw, nh)), (w, h))
            chunks.append(crop(low) if full_size else pixels(crop(low)))
            if k % 100 == 0:
                print(k, flush=True)
    combined = np.concatenate(chunks)
    print(combined.shape)
    if full_size:
        return combined
    np.save(b / "lowraw_proposals.npy", combined)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
