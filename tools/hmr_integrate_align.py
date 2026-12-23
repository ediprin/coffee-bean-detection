"""Verify each detector's training contract and rebuild its GT order by IoU."""

import json
import sys
from pathlib import Path

import pandas as pd
from hmr_bc_overlap import locate
from hmr_integrate_capture import HASHES


def verify(d):
    schedules = []
    for k, short in zip(HASHES, ["r", "h", "m", "hm"], strict=True):
        rec = json.loads((d / f"verify{short}.json").read_text())
        name = "RGB_MASK2" if k == "mask2" else k.upper()
        assert rec["arm"] == name and rec["checkpoint_sha256"] == HASHES[k]
        assert rec["evaluation_split"] == "val" and not rec["test_images_accessed"]
        contract = rec["run_contract"]
        assert (
            contract["arm"] == name
            and contract["fold"] == "A"
            and contract["model"] == "yolo26s-seg.pt"
        )
        sch = contract["schedule"].copy()
        assert sch.pop("mask_ratio", 4) == (2 if "mask2" in k else 4)
        assert rec["completed_epochs"] == sch["epochs"] == 80 and sch["seed"] == 0
        schedules.append(
            [
                sch,
                contract["development_contract_sha256"],
                contract["pretrained_sha256"],
            ]
        )
    assert all(s == schedules[0] for s in schedules)
    assert contract["haar_reference_checkpoint_sha256"] == HASHES["haar"]


def main(root):
    base = root / "integration"
    dest = base / "inputs"
    verify(dest / "provenance")
    all_orders = []
    for key in HASHES:
        d = base / ("mapping_" + key)
        d.mkdir(exist_ok=True)
        a = locate(root, d, "integration/cache/" + key)
        keys = ["image", "gt", "class_id", "order"]
        b = a[keys].sort_values(["image", "gt"]).reset_index(drop=True)
        all_orders.append(b)
        b["error_" + key] = a.sort_values(["image", "gt"]).max_error.to_numpy()
        b["next_" + key] = a.sort_values(["image", "gt"]).next_error.to_numpy()
    result = all_orders[0]
    for b in all_orders[1:]:
        pd.testing.assert_frame_equal(result[keys], b[keys])
        result = result.merge(b, on=keys, validate="1:1")
    assert len(result) == 376
    result.to_csv(dest / "order.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
