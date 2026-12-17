import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from coffee_detector.experiments.prepare_auliya_group_a_test import (
    GROUP_A_PREP_PROTOCOL,
    prepare_group_a_test,
    validate_group_a_test,
)
import auliya_group_a_oneshot_eval as ga_eval


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_dummy_jpg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(120, 90, 60)).save(buf, format="JPEG")
    return buf.getvalue()


def _build_synthetic_archives(tmp_path: Path):
    names = [f"cls_{i}" for i in range(21)]
    meta_zip = tmp_path / "meta.zip"
    img_zip = tmp_path / "images.zip"
    jpg_bytes = _make_dummy_jpg_bytes()

    manifest_rows = [
        "file,split,kelompok,var,n",
        "b1.txt,train,B,V3,1",
        "c1.txt,valid,C,V5,1",
        "a1.txt,train,A,V1,1",
        "a2.txt,test,A,V2,1",
    ]
    with ZipFile(meta_zip, "w") as mz:
        mz.writestr("metadata/split_manifest_v4.csv", "\n".join(manifest_rows) + "\n")
        mz.writestr("splits/data_v4_ujiA.yaml", yaml.safe_dump({"names": names}))
        mz.writestr("splits/v4_ujiA_train.txt", "./train/images/b1.jpg\n")
        mz.writestr("splits/v4_ujiA_val.txt", "./valid/images/c1.jpg\n")
        mz.writestr("splits/v4_ujiA_test.txt", "./train/images/a1.jpg\n./test/images/a2.jpg\n")
        for g, tr, va, te in [
            ("B", "./train/images/a1.jpg\n./test/images/a2.jpg\n", "./valid/images/c1.jpg\n", "./train/images/b1.jpg\n"),
            ("C", "./train/images/a1.jpg\n./test/images/a2.jpg\n", "./train/images/b1.jpg\n", "./valid/images/c1.jpg\n"),
        ]:
            mz.writestr(f"splits/v4_uji{g}_train.txt", tr)
            mz.writestr(f"splits/v4_uji{g}_val.txt", va)
            mz.writestr(f"splits/v4_uji{g}_test.txt", te)

    poly_line = "0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n"
    with ZipFile(img_zip, "w") as iz:
        iz.writestr("data.yaml", yaml.safe_dump({"names": names}))
        for img_rel, lbl_rel in [
            ("train/images/b1.jpg", "train/labels/b1.txt"),
            ("valid/images/c1.jpg", "valid/labels/c1.txt"),
            ("train/images/a1.jpg", "train/labels/a1.txt"),
            ("test/images/a2.jpg", "test/labels/a2.txt"),
        ]:
            iz.writestr(img_rel, jpg_bytes)
            iz.writestr(lbl_rel, poly_line)

    return meta_zip, img_zip


def test_prepare_and_validate_group_a_extracts_only_group_a(tmp_path):
    meta_zip, img_zip = _build_synthetic_archives(tmp_path)
    out = tmp_path / "group_a_staged"
    contract = prepare_group_a_test(
        meta_zip,
        img_zip,
        out,
        expected_metadata_sha256=_sha256(meta_zip),
        expected_archive_sha256=_sha256(img_zip),
        expected_count=2,
    )
    assert contract["protocol"] == GROUP_A_PREP_PROTOCOL
    assert contract["held_out_group"] == "A"
    assert contract["held_out_count"] == 2
    assert (out / "source/train/images/a1.jpg").is_file()
    assert (out / "source/test/images/a2.jpg").is_file()
    # Development B/C files must never be extracted into Group A stage
    assert not (out / "source/train/images/b1.jpg").exists()
    assert not (out / "source/valid/images/c1.jpg").exists()

    data_yaml, validated = validate_group_a_test(
        out,
        expected_metadata_sha256=_sha256(meta_zip),
        expected_archive_sha256=_sha256(img_zip),
        expected_count=2,
    )
    assert data_yaml == (out / "data.yaml").resolve()
    assert validated["held_out_count"] == 2

    # Tampering test.txt must fail validation
    (out / "test.txt").write_text("./source/train/images/a1.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        validate_group_a_test(
            out,
            expected_metadata_sha256=_sha256(meta_zip),
            expected_archive_sha256=_sha256(img_zip),
            expected_count=2,
        )


def test_verify_frozen_checkpoints_checks_exact_shas(tmp_path, monkeypatch):
    haar = tmp_path / "best.pt"
    haar.write_bytes(b"haar-bytes")
    roi_root = tmp_path / "roi_v2"
    fake_shas = {}
    for seed in (0, 1, 2):
        ckpt = roi_root / f"seed_{seed}" / ga_eval.ROI_V2_ARM / "best_roi_v2.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(f"seed-{seed}-bytes".encode())
        fake_shas[seed] = _sha256(ckpt)

    monkeypatch.setattr(ga_eval, "T1_HAAR_SHA", _sha256(haar))
    monkeypatch.setattr(ga_eval, "ROI_V2_SHAS", fake_shas)
    out = ga_eval.verify_frozen_checkpoints(haar, roi_root)
    assert set(out) == {0, 1, 2}

    (roi_root / "seed_1" / ga_eval.ROI_V2_ARM / "best_roi_v2.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="seed 1 SHA-256 mismatch"):
        ga_eval.verify_frozen_checkpoints(haar, roi_root)


def test_compute_seed_summary_rows_computes_mean_and_std():
    rows = [
        {"condition": "STAGE1_TOP1", "fusion_rule": "none", "agnostic_nms": True, "mask_map50_95_18": 0.80, "correct_all": 100},
        {"condition": "V2_SEED0_LIN55", "fusion_rule": "lin_55", "agnostic_nms": True, "mask_map50_95_18": 0.85, "correct_all": 110},
        {"condition": "V2_SEED1_LIN55", "fusion_rule": "lin_55", "agnostic_nms": True, "mask_map50_95_18": 0.87, "correct_all": 112},
        {"condition": "V2_SEED2_LIN55", "fusion_rule": "lin_55", "agnostic_nms": True, "mask_map50_95_18": 0.89, "correct_all": 114},
    ]
    summary = ga_eval.compute_seed_summary_rows(rows)
    assert [r["condition"] for r in summary] == ["V2_SEEDS_MEAN", "V2_SEEDS_STD"]
    assert pytest.approx(summary[0]["mask_map50_95_18"]) == 0.87
    assert pytest.approx(summary[1]["mask_map50_95_18"]) == 0.02
    assert pytest.approx(summary[0]["correct_all"]) == 112.0
    assert pytest.approx(summary[1]["correct_all"]) == 2.0
