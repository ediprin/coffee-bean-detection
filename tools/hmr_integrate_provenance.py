"""Compare frozen model tensors, separately from the SHA of each serialized file."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from auliya_agnostic_nms_audit import T1_HAAR_SHA
from hmr_integrate_capture import HASHES
from hmr_replay import _sha256
from ultralytics import YOLO


def compare(base):
    records = {}
    states = []
    for key, expected in [("haar_mask2", HASHES["haar_mask2"]), ("t1", T1_HAAR_SHA)]:
        p = base / (key + ".pt")
        assert _sha256(p) == expected
        model = YOLO(str(p), task="segment").model
        state = model.state_dict()
        states.append(state)
        digest = hashlib.sha256()
        for name, t in sorted(state.items()):
            digest.update(name.encode() + b"\0")
            digest.update(f"{t.dtype}:{t.shape}".encode() + b"\0")
            digest.update(t.cpu().contiguous().numpy().tobytes())
        records[key] = {
            "file_sha256": expected,
            "model_cls": type(model).__name__,
            "arm": model.frequency_arm,
            "n_tensors": len(state),
            "state_sha256": digest.hexdigest(),
        }
    x, y = states
    assert x.keys() == y.keys()
    diff = [k for k in x if x[k].dtype != y[k].dtype or not torch.equal(x[k], y[k])]
    records["different_tensors"] = len(diff)
    records["different_names"] = diff
    print(str(records)[:670])
    (base / "inputs/provenance/state_comparison.json").write_text(
        json.dumps(records, indent=2)
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
