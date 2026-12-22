"""Replicate the archived RGB protocol independently under Ultralytics 8.4.96."""

import hashlib
import json
import sys
from pathlib import Path

import ultralytics
from ultralytics import YOLO

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    ref = json.loads((root / "validation_result.json").read_text())
    if (
        ultralytics.__version__ != ref["ultralytics_version"]
        or hashlib.sha256((root / "last.pt").read_bytes()).hexdigest()
        != ref["checkpoint_sha256"]
    ):
        raise ValueError("Version or weights do not match the historical protocol")
    net = YOLO(str(root / "last.pt"), task="segment")
    results = net.val(
        data=str(root / "dev/data.yaml"),
        split="val",
        imgsz=640,
        batch=8,
        device="cpu",
        workers=0,
        plots=False,
        project=str(root),
        name="native",
    )
    mask = results.seg.all_ap.mean(1)
    assert list(results.seg.ap_class_index) == list(range(21))
    record = {
        "version": ultralytics.__version__,
        "mask18": float(mask[:18].mean()),
        "mask21": float(mask.mean()),
        "class_ap": mask.tolist(),
        "ref": ref["metrics"]["mask_map50_95_18"],
    }
    (root / "native.json").write_text(json.dumps(record, indent=2))
    print(record)
