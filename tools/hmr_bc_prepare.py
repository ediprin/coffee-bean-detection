"""Build B and C slices of the *pilot* before fitting any ROI model."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
from auliya_roi_v2_train_and_eval import _label_for_image
from hmr_capture import capture
from hmr_replay import PILOT_SHA256, _sha256, prepare

from coffee_detector.auliya_roi_classifier import (
    compute_geom_features,
    compute_intrinsic_mask_geom_features,
    crop_mask_guided_roi_rgb,
    extract_gt_instances_from_label,
)

B_RGB = "85b9b459fcd5079de3c27f8b897a4bd0c7160efa96bea25957c5eadd4d617ed3"
MODES = ("orig", "low", "raw", "lowraw")


def stage(root):
    bc = root / "bc"
    bc.mkdir(exist_ok=True)
    assert _sha256(root / "pilot.zip") == PILOT_SHA256
    data, _ = prepare(root)
    with ZipFile(root / "pilot.zip") as z:
        contract = json.loads(z.read("development/development_contract.json"))
    if contract["groups"] != {"train": "B", "val": "C", "held_out": "A"}:
        raise ValueError("Unexpected pilot design")
    members = json.loads((data.parent / "groups.json").read_text())
    out = bc / "dev"
    out.mkdir(exist_ok=True)
    for r in ("train", "val"):
        files = sorted(k for k, v in members.items() if v == r)
        if len(files) != contract["images"][r]:
            raise ValueError("Wrong membership")
        for f in files:
            for src in (data.parent / f, _label_for_image(data.parent / f)):
                dst = out / src.relative_to(data.parent)
                dst.parent.mkdir(exist_ok=True, parents=True)
                if not dst.exists():
                    dst.hardlink_to(src)
                if not dst.samefile(src):
                    raise ValueError("Stale source")
        (out / (r + ".txt")).write_text("".join("./" + f + "\n" for f in files))
    (out / "data.yaml").write_text(data.read_text())
    (bc / "pilot_contract.json").write_text(json.dumps(contract, indent=2))
    return out / "data.yaml"


def extract(pair):
    root, group, key, role = pair
    path = root / key
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    rate = 640 / max(w, h)
    low = cv2.resize(
        cv2.resize(
            img, (round(w * rate), round(h * rate)), interpolation=cv2.INTER_LINEAR
        ),
        (w, h),
    )
    out = []
    for j, (c, box, poly) in enumerate(
        extract_gt_instances_from_label(_label_for_image(path), w, h)
    ):
        rel = compute_geom_features(box, w, h)
        shape = compute_intrinsic_mask_geom_features(box, polygon_xy=poly)
        crops = np.stack(
            [
                crop_mask_guided_roi_rgb(
                    src, box, polygon_xy=poly if mask else None, bg_alpha=0.35
                )
                for mask in (True, False)
                for src in (img, low)
            ]
        )
        long = max(box[2] - box[0], box[3] - box[1])
        out.append(([group, key, role, j, c, long, rate * long, *rel, *shape], crops))
    return out


def crops(root):
    bc = root / "bc"
    dev = bc / "dev"
    contract = json.loads((bc / "pilot_contract.json").read_text())
    valid = {i[2:] for i in (root / "dev/val.txt").read_text().splitlines()}
    cv2.setNumThreads(1)
    for role, group in [("train", "B"), ("val", "C")]:
        members = [s[2:] for s in (dev / (role + ".txt")).read_text().splitlines()]
        jobs = [(dev, group, k, "val" if k in valid else "train") for k in members]
        gt = contract["polygon_instances_by_class"][role]
        arrays = np.lib.format.open_memmap(
            bc / (group + ".npy"),
            dtype="uint8",
            mode="w+",
            shape=(sum(gt.values()), 4, 224, 224, 3),
        )
        rows = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            for i, items in enumerate(pool.map(extract, jobs)):
                for meta, images in items:
                    arrays[len(rows)] = images
                    rows.append(meta)
                if i % 100 == 0:
                    print(group, i, len(rows), flush=True)
        arrays.flush()
        del arrays
        table = pd.DataFrame(
            rows,
            columns=[
                "group",
                "image",
                "fold_a_role",
                "gt",
                "class_id",
                "long_px",
                "long_640",
                *[f"rel_{p}" for p in range(4)],
                *[f"shape_{p}" for p in range(4)],
            ],
        )
        if table.class_id.value_counts().sort_index().tolist() != [
            gt[str(k)] for k in range(21)
        ]:
            raise ValueError("Mismatched class totals")
        table.to_csv(bc / (group + ".csv"), index=False)
        print(group, len(table), table.long_px.median(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("step", choices=["stage", "detect", "crops", "control", "end2end"])
    a = p.parse_args()
    root = a.root.resolve()
    if a.step == "stage":
        stage(root)
    elif a.step in ("detect", "control", "end2end"):
        work = root / "bc"
        if (
            _sha256(work / "last.pt") != B_RGB
            or json.loads((work / "validation_result.json").read_text())[
                "checkpoint_sha256"
            ]
            != B_RGB
        ):
            raise ValueError("Incorrect pilot checkpoint")
        capture(
            work / "dev/data.yaml",
            work / "last.pt",
            work / ("proposals" if a.step == "detect" else a.step),
            "cpu",
            "NONE",
            640,
            a.step == "detect",
            grid=4,
            agnostic=a.step == "detect",
            nms=False if a.step == "end2end" else None,
        )
    else:
        crops(root)
