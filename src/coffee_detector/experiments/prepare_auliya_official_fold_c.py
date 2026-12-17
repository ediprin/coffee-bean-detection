"""Materialize official Fold C development (A+B: 1,468 train / 258 val) or held-out Group C (420 test)."""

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
from coffee_detector.experiments.prepare_auliya_robusta_frequency import ARCHIVE_SHA256

FOLD_C_DEV_PROTOCOL = "auliya-official-fold-c-dev-v1"
GROUP_C_TEST_PROTOCOL = "auliya-group-c-oneshot-test-prep-v1"
FOLD_C_DEV_COUNTS = {"train": 1468, "val": 258}
GROUP_C_COUNT = 420
DEV_CONTRACT_FILENAME = "official_fold_c_contract.json"
TEST_CONTRACT_FILENAME = "group_c_contract.json"


def _dev_dataset_yaml(names: list[str]) -> dict:
    return {"train": "train.txt", "val": "val.txt", "nc": len(names), "names": names}


def _test_dataset_yaml(names: list[str]) -> dict:
    return {"train": "test.txt", "val": "test.txt", "test": "test.txt", "nc": len(names), "names": names}


def prepare_official_fold_c_dev(
    metadata_zip: Path,
    images_zip: Path,
    output: Path,
    *,
    expected_metadata_sha256: str = METADATA_SHA256,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_counts: dict[str, int] | None = None,
) -> dict:
    """Extract only Fold C train/val development images (from Groups A+B); exclude Group C."""
    counts = expected_counts or FOLD_C_DEV_COUNTS
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory for Fold C dev: {output}")
    meta_sha = _sha256(metadata_zip)
    img_sha = _sha256(images_zip)
    if meta_sha != expected_metadata_sha256 or img_sha != expected_archive_sha256:
        raise ValueError("Metadata or image archive SHA-256 mismatch")

    with ZipFile(metadata_zip) as metadata, ZipFile(images_zip) as images:
        manifest = _load_manifest(metadata)
        official = _load_folds(metadata, manifest)["C"]
        if {r: len(official[r]) for r in ("train", "val")} != counts:
            raise ValueError(f"Unexpected Fold C dev split counts: { {r: len(official[r]) for r in ('train', 'val')} }")
        if any(manifest[img]["group"] == "C" for r in ("train", "val") for img in official[r]):
            raise ValueError("Group C test image leaked into Fold C dev split")
        if set(official["train"]) & set(official["val"]):
            raise ValueError("Fold C train/val overlap")

        names = yaml.safe_load(_read_text(metadata, "splits/data_v4_ujiC.yaml"))["names"]
        img_yaml_names = yaml.safe_load(_read_text(images, "data.yaml"))["names"]
        if len(names) != CLASS_COUNT or img_yaml_names != names:
            raise ValueError("Class list mismatch between metadata and image archive")

        entries = _archive_members(images)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".auliya-fold-c-dev-", dir=output.parent) as temp:
            stage = Path(temp) / "fold_c_dev"
            stage.mkdir()
            for role in ("train", "val"):
                listed: list[str] = []
                for image in official[role]:
                    parts = PurePosixPath(image).parts
                    if len(parts) != 3 or any(p in {"..", "."} for p in parts):
                        raise ValueError(f"Invalid Fold C path: {image}")
                    for key in (image, _label_name(image)):
                        target = stage / "source" / key
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with images.open(entries[key]) as src, target.open("xb") as dst:
                            shutil.copyfileobj(src, dst)
                    listed.append(f"./source/{image}")
                (stage / f"{role}.txt").write_text("\n".join(listed) + "\n", encoding="utf-8", newline="\n")

            (stage / "data.yaml").write_text(yaml.safe_dump(_dev_dataset_yaml(names), sort_keys=False), encoding="utf-8")
            contract = {
                "protocol": FOLD_C_DEV_PROTOCOL,
                "fold": "C",
                "held_out_group": "C",
                "held_out_count": len(official["test"]),
                "held_out_contents_read": False,
                "images": counts,
                "names": names,
                "metadata_sha256": meta_sha,
                "images_archive_sha256": img_sha,
                "split_sha256": {r: _sha256(stage / f"{r}.txt") for r in ("train", "val")},
            }
            (stage / DEV_CONTRACT_FILENAME).write_text(
                json.dumps(contract, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            validate_official_fold_c_dev(
                stage,
                expected_metadata_sha256=expected_metadata_sha256,
                expected_archive_sha256=expected_archive_sha256,
                expected_counts=counts,
            )
            stage.rename(output)
    return contract


def validate_official_fold_c_dev(
    root: Path,
    *,
    expected_metadata_sha256: str = METADATA_SHA256,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_counts: dict[str, int] | None = None,
) -> tuple[Path, dict]:
    """Validate Fold C dev train/val directory without any Group C test leakage."""
    counts = expected_counts or FOLD_C_DEV_COUNTS
    root = root.resolve()
    contract = json.loads((root / DEV_CONTRACT_FILENAME).read_text(encoding="utf-8"))
    names = contract["names"]
    data = root / "data.yaml"
    if (
        contract.get("protocol") != FOLD_C_DEV_PROTOCOL
        or contract.get("fold") != "C"
        or contract.get("held_out_group") != "C"
        or contract.get("held_out_contents_read") is not False
        or contract.get("images") != counts
        or contract.get("metadata_sha256") != expected_metadata_sha256
        or contract.get("images_archive_sha256") != expected_archive_sha256
        or len(names) != CLASS_COUNT
        or len(set(names)) != CLASS_COUNT
        or yaml.safe_load(data.read_text(encoding="utf-8")) != _dev_dataset_yaml(names)
        or (root / "test.txt").exists()
        or (root / "test").exists()
    ):
        raise ValueError("Invalid Fold C dev contract or test leakage detected")

    images, labels = set(), set()
    for role, amount in counts.items():
        listing = root / f"{role}.txt"
        if _sha256(listing) != contract["split_sha256"][role]:
            raise ValueError(f"Fold C {role}.txt SHA-256 mismatch")
        paths = [line.strip() for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(paths) != amount:
            raise ValueError(f"Fold C {role}.txt count mismatch: {len(paths)} vs {amount}")
        for p in paths:
            original = p.removeprefix("./source/")
            parts = PurePosixPath(original).parts
            if len(parts) != 3 or parts[1] != "images" or PurePosixPath(original).suffix.lower() != ".jpg":
                raise ValueError(f"Invalid Fold C path: {p}")
            images.add(root / "source" / original)
            labels.add(root / "source" / _label_name(original))

    if len(images) != sum(counts.values()) or set((root / "source").rglob("*.jpg")) != images:
        raise ValueError("Fold C dev .jpg inventory mismatch")
    if set((root / "source").rglob("*.txt")) != labels:
        raise ValueError("Fold C dev .txt inventory mismatch")
    for fp in images | labels:
        if not fp.is_file() or fp.resolve() != fp.absolute():
            raise ValueError(f"Missing or external file in Fold C dev: {fp}")
    return data, contract


def prepare_group_c_test(
    metadata_zip: Path,
    images_zip: Path,
    output: Path,
    *,
    expected_metadata_sha256: str = METADATA_SHA256,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_count: int = GROUP_C_COUNT,
) -> dict:
    """Extract only physical Group C test images (V5, 420 images) for final one-shot evaluation."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory for Group C test staging: {output}")
    meta_sha = _sha256(metadata_zip)
    img_sha = _sha256(images_zip)
    if meta_sha != expected_metadata_sha256 or img_sha != expected_archive_sha256:
        raise ValueError("Metadata or full image archive SHA-256 mismatch")

    with ZipFile(metadata_zip) as metadata, ZipFile(images_zip) as images:
        manifest = _load_manifest(metadata)
        official = _load_folds(metadata, manifest)["C"]
        test_images = official["test"]
        if len(test_images) != expected_count:
            raise ValueError(f"Expected {expected_count} Group C images, got {len(test_images)}")
        if any(manifest[img]["group"] != "C" for img in test_images):
            raise ValueError("Non-Group-C image found in official fold-C test list")
        if set(test_images) & (set(official["train"]) | set(official["val"])):
            raise ValueError("Group C test overlaps Fold C dev")

        names = yaml.safe_load(_read_text(metadata, "splits/data_v4_ujiC.yaml"))["names"]
        img_yaml_names = yaml.safe_load(_read_text(images, "data.yaml"))["names"]
        if len(names) != CLASS_COUNT or img_yaml_names != names:
            raise ValueError("Class list mismatch")

        entries = _archive_members(images)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".auliya-group-c-", dir=output.parent) as temp:
            stage = Path(temp) / "group_c_test"
            stage.mkdir()
            listed: list[str] = []
            for image in test_images:
                for key in (image, _label_name(image)):
                    target = stage / "source" / key
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with images.open(entries[key]) as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                listed.append(f"./source/{image}")
            test_txt = stage / "test.txt"
            test_txt.write_text("\n".join(listed) + "\n", encoding="utf-8", newline="\n")
            (stage / "data.yaml").write_text(yaml.safe_dump(_test_dataset_yaml(names), sort_keys=False), encoding="utf-8")
            contract = {
                "protocol": GROUP_C_TEST_PROTOCOL,
                "fold": "C",
                "held_out_group": "C",
                "held_out_count": len(test_images),
                "names": names,
                "metadata_sha256": meta_sha,
                "images_archive_sha256": img_sha,
                "test_split_sha256": _sha256(test_txt),
            }
            (stage / TEST_CONTRACT_FILENAME).write_text(
                json.dumps(contract, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            validate_group_c_test(
                stage,
                expected_metadata_sha256=expected_metadata_sha256,
                expected_archive_sha256=expected_archive_sha256,
                expected_count=expected_count,
            )
            stage.rename(output)
    return contract


def validate_group_c_test(
    root: Path,
    *,
    expected_metadata_sha256: str = METADATA_SHA256,
    expected_archive_sha256: str = ARCHIVE_SHA256,
    expected_count: int = GROUP_C_COUNT,
) -> tuple[Path, dict]:
    """Validate staged Group C test directory."""
    root = root.resolve()
    contract = json.loads((root / TEST_CONTRACT_FILENAME).read_text(encoding="utf-8"))
    names = contract["names"]
    data = root / "data.yaml"
    test_txt = root / "test.txt"
    if (
        contract.get("protocol") != GROUP_C_TEST_PROTOCOL
        or contract.get("fold") != "C"
        or contract.get("held_out_group") != "C"
        or contract.get("held_out_count") != expected_count
        or contract.get("metadata_sha256") != expected_metadata_sha256
        or contract.get("images_archive_sha256") != expected_archive_sha256
        or len(names) != CLASS_COUNT
        or len(set(names)) != CLASS_COUNT
        or yaml.safe_load(data.read_text(encoding="utf-8")) != _test_dataset_yaml(names)
        or (root / "train.txt").exists()
        or (root / "val.txt").exists()
    ):
        raise ValueError("Invalid Group C test contract")
    if _sha256(test_txt) != contract.get("test_split_sha256"):
        raise ValueError("Group C test.txt SHA-256 mismatch")

    paths = [line.strip() for line in test_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(paths) != expected_count:
        raise ValueError(f"Expected {expected_count} Group C paths, got {len(paths)}")
    images, labels = set(), set()
    for p in paths:
        original = p.removeprefix("./source/")
        images.add(root / "source" / original)
        labels.add(root / "source" / _label_name(original))
    if len(images) != expected_count or set((root / "source").rglob("*.jpg")) != images:
        raise ValueError("Group C .jpg inventory mismatch")
    if set((root / "source").rglob("*.txt")) != labels:
        raise ValueError("Group C .txt inventory mismatch")
    return data, contract


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dev", "test"), default="dev")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fn = prepare_official_fold_c_dev if args.mode == "dev" else prepare_group_c_test
    print(json.dumps(fn(args.metadata, args.images_zip, args.output), indent=2))


if __name__ == "__main__":
    main()
