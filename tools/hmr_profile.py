"""Forward-only CPU cost at one thread. Excludes I/O, ISO, ROI extraction and decoding."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from hmr_replay import _sha256, v2
from thop import profile
from ultralytics import YOLO

from coffee_detector.auliya_roi_classifier import ROIFineGrainedClassifier


@torch.inference_mode()
def bench(model, inputs):
    model.eval()
    macs = profile(model, inputs=inputs, verbose=False)[0]
    for _ in range(2):
        model(*inputs)
    times = []
    for _ in range(12):
        start = perf_counter()
        model(*inputs)
        times.append((perf_counter() - start) * 1000)
    return {
        "parameters": sum(x.numel() for x in model.parameters()),
        "estimated_GFLOPs": macs * 2e-9,
        "median_ms": float(np.median(times)),
        "p90_ms": float(np.percentile(times, 90)),
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    torch.set_num_threads(1)
    torch.manual_seed(0)
    report = {}
    for key in ("r", "best"):
        sha = (
            v2.T1_HAAR_SHA
            if key == "best"
            else json.loads((root / "verifyr.json").read_text())["checkpoint_sha256"]
        )
        if _sha256(root / (key + ".pt")) != sha:
            raise RuntimeError("Unexpected detector")
        model = (
            YOLO(str(root / (key + ".pt")), task="segment")
            .model.eval()
            .fuse(verbose=False)
        )
        for size in [640, 1280] if key == "r" else [640]:
            report[f"{key}_{size}"] = bench(model, (torch.rand(1, 3, size, size),))
    net = ROIFineGrainedClassifier(pretrained=False)
    net.load_state_dict(
        torch.load(root / "roi0.pt", map_location="cpu", weights_only=False)["model"]
    )
    for n in (1, 4):
        report[f"ROI_{n}"] = bench(net, (torch.rand(n, 3, 224, 224), torch.rand(n, 4)))
    (root / "report/profile.json").write_text(json.dumps(report, indent=2))
    print(report)
