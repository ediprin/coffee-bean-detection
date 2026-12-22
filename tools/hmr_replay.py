"""Offline CPU/GPU replay of Fold A validation using the signed-off B/C pilot archive."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import auliya_agnostic_nms_audit as audit
import auliya_roi_v2_train_and_eval as v2
import yaml

from coffee_detector.auliya_roi_classifier import ROI_EVAL_DIR
from coffee_detector.experiments.prepare_auliya_official_fold import (
    PILOT_SHA256,
    _dataset,
    _sha256,
)

REPO = Path(__file__).resolve().parents[1]
GT = (
    REPO
    / "docs/evidence/auliya-experiments-2026-12-16/auliya-frequency-angular-response-surface-v1/20261215T142522426878Z/gt_fingerprints.json"
)
OLD = REPO / "docs/evidence/auliya-two-stage-roi-v2"


def prepare(folder):
    """Recover membership, not the order of the official training list. No Group A."""
    archive = folder / "pilot.zip"
    if _sha256(archive) != PILOT_SHA256:
        raise ValueError("Wrong B/C archive")
    root = folder / "dev"
    gt = json.loads(GT.read_text())
    paths = {}
    with ZipFile(archive) as z:
        labels = json.loads(z.read("development/development_contract.json"))["names"]
        for member in z.namelist():
            parts = member.split("/")
            if (
                len(parts) != 4
                or parts[0] != "development"
                or parts[2] not in ("images", "labels")
            ):
                continue
            split, name = parts[3].split("__", 1)
            dest = root / "source" / split / parts[2] / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists() or dest.read_bytes() != z.read(member):
                dest.write_bytes(z.read(member))
            if parts[2] == "images":
                paths[dest.relative_to(root).as_posix()] = parts[1]
    if len(paths) != 795 or len(gt) != 119 or not set(gt) <= paths.keys():
        raise ValueError("B/C inventory mismatch")
    for role, keys in [("val", set(gt)), ("train", paths.keys() - set(gt))]:
        (root / f"{role}.txt").write_text(
            "".join("./" + k + "\n" for k in sorted(keys))
        )
    (root / "data.yaml").write_text(yaml.safe_dump(_dataset(labels), sort_keys=False))
    (root / "groups.json").write_text(json.dumps(paths, indent=2))
    return root / "data.yaml", gt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, help="pilot.zip, best.pt and roi{0,1,2}.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = p.parse_args()
    folder = args.folder.resolve()
    data, gt = prepare(folder)
    pipeline, _ = audit.load_pipeline()
    for seed in args.seeds:
        roi = folder / f"roi{seed}.pt"
        previous = json.loads(
            (
                OLD / f"seed_{seed}" / v2.ROI_V2_ARM / "evaluation_grid2/summary.json"
            ).read_text()
        )
        if _sha256(roi) != previous["roi_v2_ckpt_sha256"]:
            raise ValueError("Wrong archived classifier")
        dest = folder / "aligned" / f"seed_{seed}" / v2.ROI_V2_ARM / ROI_EVAL_DIR
        result = v2.evaluate_roi_v2(
            pipeline,
            audit,
            folder / "best.pt",
            roi,
            data,
            pipeline.paths_for(data, "val"),
            gt,
            args.device,
            dest,
            seed,
        )
        for key in ("mask_map50_95_18", "box_map50_95_21"):
            delta = (
                result["values"]["STAGE1_TOP1"][key]
                - previous["values"]["STAGE1_TOP1"][key]
            )
            print("Stage 1 drift (pp)", key, 100 * delta)
            if abs(delta) > 0.001:
                raise RuntimeError(
                    "Stage 1 shifted by >0.1 pp, investigate before comparing"
                )


if __name__ == "__main__":
    main()
