"""Materialize only the physical Group A held-out test split (1,351 images) for one-shot evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import yaml

from coffee_detector.analysis.auliya_robusta_preflight import (
    CLASS_COUNT,
    METADATA_SHA256,
    _archive_members,
    _label_name,
    _load_folds,
    _load_manifest,
    _read_text,
    _sha256,
)
from coffee_detector.experiments.prepare_auliya_official_fold import GROUP_A_COUNT
from coffee_detector.experiments.prepare_auliya_robusta_frequency import ARCHIVE_SHA256

GROUP_A_PREP_PROTOCOL = "auliya-group-a-oneshot-test-prep-v1"
CONTRACT_FILENAME = "group_a_contract.json"


def _dataset_yaml(names: list[str]) -> dict:
    # Ultralytics check_det_dataset requires train and val keys even when split="test".
    return {"train": "test.txt", "val": "test.txt", "test": "test.txt", "nc": len(names), "names": names}


def prepare_group_a_test(
    metadata_zip: Path,
    images_zip: Path,
    output: Path,
    *,
    expected_metadata_sha256: str = METADATA_SHA256,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_count: int = GROUP_A_COUNT,
) -> dict:
    """Extract only Group A test images and labels under the verified official fold-A contract."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory for Group A test staging: {output}")
    meta_sha = _sha256(metadata_zip)
    img_sha = _sha256(images_zip)
    if meta_sha != expected_metadata_sha256 or img_sha != expected_archive_sha256:
        raise ValueError("Metadata or full Roboflow v2 image archive SHA-256 mismatch")

    with ZipFile(metadata_zip) as metadata, ZipFile(images_zip) as images:
        manifest = _load_manifest(metadata)
        official = _load_folds(metadata, manifest)["A"]
        test_images = official["test"]
        if len(test_images) != expected_count:
            raise ValueError(f"Expected {expected_count} Group A images, got {len(test_images)}")
        dev_pool = set(official["train"]) | set(official["val"])
        if set(test_images) & dev_pool:
            raise ValueError("Group A test images overlap Fold A train/val pool")
        if any(manifest[img]["group"] != "A" for img in test_images):
            raise ValueError("Non-Group-A image found in official fold-A test list")

        names = yaml.safe_load(_read_text(metadata, "splits/data_v4_ujiA.yaml"))["names"]
        img_yaml_names = yaml.safe_load(_read_text(images, "data.yaml"))["names"]
        if len(names) != CLASS_COUNT or img_yaml_names != names:
            raise ValueError("Class list mismatch between metadata and image archive")

        entries = _archive_members(images)
        missing = [k for img in test_images for k in (img, _label_name(img)) if k not in entries]
        if missing:
            raise ValueError(f"Missing {len(missing)} required Group A entries in archive (first: {missing[0]})")

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".auliya-group-a-", dir=output.parent) as temp:
            stage = Path(temp) / "group_a_test"
            stage.mkdir()
            listed_paths: list[str] = []
            for image in test_images:
                parts = PurePosixPath(image).parts
                if len(parts) != 3 or any(p in {"..", "."} for p in parts):
                    raise ValueError(f"Invalid image path in fold-A test list: {image}")
                lbl = _label_name(image)
                for key in (image, lbl):
                    target = stage / "source" / key
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with images.open(entries[key]) as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                listed_paths.append(f"./source/{image}")

            test_txt = stage / "test.txt"
            test_txt.write_text("\n".join(listed_paths) + "\n", encoding="utf-8", newline="\n")
            (stage / "data.yaml").write_text(
                yaml.safe_dump(_dataset_yaml(names), sort_keys=False),
                encoding="utf-8",
            )
            contract = {
                "protocol": GROUP_A_PREP_PROTOCOL,
                "held_out_group": "A",
                "held_out_count": len(test_images),
                "names": names,
                "metadata_sha256": meta_sha,
                "images_archive_sha256": img_sha,
                "test_split_sha256": _sha256(test_txt),
            }
            (stage / CONTRACT_FILENAME).write_text(
                json.dumps(contract, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            validate_group_a_test(
                stage,
                expected_metadata_sha256=expected_metadata_sha256,
                expected_archive_sha256=expected_archive_sha256,
                expected_count=expected_count,
            )
            stage.rename(output)
    return contract


def validate_group_a_test(
    root: Path,
    *,
    expected_metadata_sha256: str = METADATA_SHA256,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_count: int = GROUP_A_COUNT,
) -> tuple[Path, dict]:
    """Validate staged Group A test directory and return (data_yaml_path, contract)."""
    root = root.resolve()
    contract = json.loads((root / CONTRACT_FILENAME).read_text(encoding="utf-8"))
    names = contract["names"]
    data = root / "data.yaml"
    test_txt = root / "test.txt"
    if (
        contract.get("protocol") != GROUP_A_PREP_PROTOCOL
        or contract.get("held_out_group") != "A"
        or contract.get("held_out_count") != expected_count
        or contract.get("metadata_sha256") != expected_metadata_sha256
        or contract.get("images_archive_sha256") != expected_archive_sha256
        or len(names) != CLASS_COUNT
        or len(set(names)) != CLASS_COUNT
        or yaml.safe_load(data.read_text(encoding="utf-8")) != _dataset_yaml(names)
        or (root / "train.txt").exists()
        or (root / "val.txt").exists()
    ):
        raise ValueError("Invalid Group A test contract or leaked train/val listing")

    if _sha256(test_txt) != contract.get("test_split_sha256"):
        raise ValueError("Group A test.txt SHA-256 mismatch")

    paths = [line.strip() for line in test_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(paths) != expected_count:
        raise ValueError(f"Expected {expected_count} paths in test.txt, got {len(paths)}")

    images = set()
    labels = set()
    for p in paths:
        original = p.removeprefix("./source/")
        parts = PurePosixPath(original).parts
        if len(parts) != 3 or parts[1] != "images" or PurePosixPath(original).suffix.lower() != ".jpg":
            raise ValueError(f"Invalid Group A image entry: {p}")
        images.add(root / "source" / original)
        labels.add(root / "source" / _label_name(original))

    if len(images) != expected_count or set((root / "source").rglob("*.jpg")) != images:
        raise ValueError("Group A staged .jpg inventory does not match test.txt")
    staged_labels = set((root / "source").rglob("*.txt"))
    if staged_labels != labels:
        raise ValueError("Group A staged .txt label inventory does not match test.txt")
    for fp in images | labels:
        if not fp.is_file() or fp.resolve() != fp.absolute():
            raise ValueError(f"Missing or external file in Group A stage: {fp}")
    return data, contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_group_a_test(args.metadata, args.images_zip, args.output), indent=2))


if __name__ == "__main__":
    main()
