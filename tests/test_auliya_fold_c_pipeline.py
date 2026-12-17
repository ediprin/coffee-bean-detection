import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from coffee_detector.auliya_roi_classifier import (
    INTRINSIC_GEOM_DIM,
    ROIFineGrainedClassifier,
    compute_intrinsic_mask_geom_features,
    crop_mask_guided_roi_rgb,
)
from coffee_detector.experiments.prepare_auliya_official_fold_c import (
    prepare_group_c_test,
    prepare_official_fold_c_dev,
    validate_group_c_test,
    validate_official_fold_c_dev,
)
import auliya_fold_c_stage2_train_and_eval as fc_s2
import auliya_group_c_oneshot_eval as gc_eval


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_dummy_jpg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(110, 80, 50)).save(buf, format="JPEG")
    return buf.getvalue()


def _build_synthetic_fold_c_archives(tmp_path: Path):
    names = [f"cls_{i}" for i in range(21)]
    meta_zip = tmp_path / "meta.zip"
    img_zip = tmp_path / "images.zip"
    jpg_bytes = _make_dummy_jpg_bytes()

    manifest_rows = [
        "file,split,kelompok,var,n",
        "a1.txt,train,A,V1,1",
        "b1.txt,valid,B,V3,1",
        "c1.txt,test,C,V5,1",
    ]
    with ZipFile(meta_zip, "w") as mz:
        mz.writestr("metadata/split_manifest_v4.csv", "\n".join(manifest_rows) + "\n")
        for g in ("A", "B", "C"):
            mz.writestr(f"splits/data_v4_uji{g}.yaml", yaml.safe_dump({"names": names}))
        mz.writestr("splits/v4_ujiA_train.txt", "./valid/images/b1.jpg\n")
        mz.writestr("splits/v4_ujiA_val.txt", "./test/images/c1.jpg\n")
        mz.writestr("splits/v4_ujiA_test.txt", "./train/images/a1.jpg\n")
        mz.writestr("splits/v4_ujiB_train.txt", "./train/images/a1.jpg\n")
        mz.writestr("splits/v4_ujiB_val.txt", "./test/images/c1.jpg\n")
        mz.writestr("splits/v4_ujiB_test.txt", "./valid/images/b1.jpg\n")
        mz.writestr("splits/v4_ujiC_train.txt", "./train/images/a1.jpg\n")
        mz.writestr("splits/v4_ujiC_val.txt", "./valid/images/b1.jpg\n")
        mz.writestr("splits/v4_ujiC_test.txt", "./test/images/c1.jpg\n")

    poly_line = "0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n"
    with ZipFile(img_zip, "w") as iz:
        iz.writestr("data.yaml", yaml.safe_dump({"names": names}))
        for img_rel, lbl_rel in [
            ("train/images/a1.jpg", "train/labels/a1.txt"),
            ("valid/images/b1.jpg", "valid/labels/b1.txt"),
            ("test/images/c1.jpg", "test/labels/c1.txt"),
        ]:
            iz.writestr(img_rel, jpg_bytes)
            iz.writestr(lbl_rel, poly_line)
    return meta_zip, img_zip


def test_intrinsic_mask_geom_features_is_zoom_and_rotation_invariant():
    poly = np.array([[100, 100], [300, 100], [340, 180], [260, 240], [100, 220]], dtype=np.float32)
    box = (float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max()))
    g_base = compute_intrinsic_mask_geom_features(box, polygon_xy=poly)

    # 3.5x camera zoom + shift
    poly_zoom = poly * 3.5 + np.array([250.0, 400.0], dtype=np.float32)
    box_zoom = (
        float(poly_zoom[:, 0].min()),
        float(poly_zoom[:, 1].min()),
        float(poly_zoom[:, 0].max()),
        float(poly_zoom[:, 1].max()),
    )
    g_zoom = compute_intrinsic_mask_geom_features(box_zoom, polygon_xy=poly_zoom)
    assert np.allclose(g_base, g_zoom, atol=1e-5)

    # 90-degree rotation
    poly_rot = np.column_stack((-poly[:, 1], poly[:, 0]))
    box_rot = (
        float(poly_rot[:, 0].min()),
        float(poly_rot[:, 1].min()),
        float(poly_rot[:, 0].max()),
        float(poly_rot[:, 1].max()),
    )
    g_rot = compute_intrinsic_mask_geom_features(box_rot, polygon_xy=poly_rot)
    assert np.allclose(g_base, g_rot, atol=1e-5)

    # Raster mask consistency
    mask = np.zeros((320, 400), dtype=np.float32)
    cv2.fillPoly(mask, [poly.astype(np.int32)], 1.0)
    g_mask = compute_intrinsic_mask_geom_features(box, letterbox_mask=mask, letterbox_box_xyxy=box)
    assert g_mask.shape == (INTRINSIC_GEOM_DIM,)
    assert np.allclose(g_base, g_mask, atol=0.12)


def test_prepare_and_validate_fold_c_dev_and_test_isolation(tmp_path):
    meta_zip, img_zip = _build_synthetic_fold_c_archives(tmp_path)
    m_sha, i_sha = _sha256(meta_zip), _sha256(img_zip)

    dev_out = tmp_path / "fold_c_dev"
    dev_contract = prepare_official_fold_c_dev(
        meta_zip,
        img_zip,
        dev_out,
        expected_metadata_sha256=m_sha,
        expected_archive_sha256=i_sha,
        expected_counts={"train": 1, "val": 1},
    )
    assert dev_contract["held_out_group"] == "C"
    assert (dev_out / "source/train/images/a1.jpg").is_file()
    assert (dev_out / "source/valid/images/b1.jpg").is_file()
    assert not (dev_out / "source/test/images/c1.jpg").exists()

    data_dev, _ = validate_official_fold_c_dev(
        dev_out,
        expected_metadata_sha256=m_sha,
        expected_archive_sha256=i_sha,
        expected_counts={"train": 1, "val": 1},
    )
    assert data_dev == (dev_out / "data.yaml").resolve()

    test_out = tmp_path / "group_c_test"
    test_contract = prepare_group_c_test(
        meta_zip,
        img_zip,
        test_out,
        expected_metadata_sha256=m_sha,
        expected_archive_sha256=i_sha,
        expected_count=1,
    )
    assert test_contract["held_out_count"] == 1
    assert (test_out / "source/test/images/c1.jpg").is_file()
    assert not (test_out / "source/train/images/a1.jpg").exists()
    validate_group_c_test(
        test_out,
        expected_metadata_sha256=m_sha,
        expected_archive_sha256=i_sha,
        expected_count=1,
    )


def test_scale_invariant_dataset_and_model_forward_backward():
    crops = np.full((3, 256, 256, 3), 120, dtype=np.uint8)
    geoms = np.zeros((3, INTRINSIC_GEOM_DIM), dtype=np.float32)
    labels = np.array([0, 5, 10], dtype=np.int64)
    ds_tr = fc_s2.ScaleInvariantROICropDataset(crops, geoms, labels, train=True)
    x, g, y = ds_tr[0]
    assert x.shape == (3, 224, 224) and g.shape == (INTRINSIC_GEOM_DIM,) and y == 0

    model = ROIFineGrainedClassifier(num_classes=21, pretrained=False, geom_dim=INTRINSIC_GEOM_DIM)
    out = model(torch.stack([ds_tr[0][0], ds_tr[1][0]]), torch.stack([ds_tr[0][1], ds_tr[1][1]]))
    assert out.shape == (2, 21)
    out.sum().backward()
    assert model.geom_mlp[1].weight.grad is not None


def test_resolve_verified_fold_c_checkpoints(tmp_path):
    s1_dir = tmp_path / "s1"
    (s1_dir / "weights").mkdir(parents=True)
    s1_ckpt = s1_dir / "weights/best.pt"
    s1_ckpt.write_bytes(b"s1-weights")
    s1_sha = _sha256(s1_ckpt)
    (s1_dir / "validation_result.json").write_text(
        json.dumps({"test_images_accessed": False, "checkpoint_sha256": s1_sha, "selected_top1_policy": "ISO"}),
        encoding="utf-8",
    )

    v3_root = tmp_path / "v3"
    for s in (0, 1, 2):
        arm = v3_root / f"seed_{s}" / gc_eval.ROI_V3_ARM
        (arm / gc_eval.ROI_EVAL_DIR).mkdir(parents=True)
        ckpt = arm / "best_roi_v3.pt"
        ckpt.write_bytes(f"v3-seed-{s}".encode())
        (arm / gc_eval.ROI_EVAL_DIR / "summary.json").write_text(
            json.dumps(
                {
                    "test_images_accessed": False,
                    "roi_mask_mapping": gc_eval.ROI_MASK_MAPPING,
                    "seed": s,
                    "policy": "ISO",
                    "bg_alpha": gc_eval.BG_ALPHA,
                    "stage1_ckpt_sha256": s1_sha,
                    "roi_v3_ckpt_sha256": _sha256(ckpt),
                    "best_val_rule": "lin_70",
                }
            ),
            encoding="utf-8",
        )

    out_ckpt, out_sha, policy, ckpts, best_rule = gc_eval.resolve_verified_fold_c_checkpoints(s1_dir, v3_root)
    assert out_ckpt == s1_ckpt and out_sha == s1_sha and policy == "ISO" and best_rule == "lin_70"
    assert set(ckpts) == {0, 1, 2}

    # Legacy or mixed-version validation summaries must not be used to freeze Group C.
    summary = arm / gc_eval.ROI_EVAL_DIR / "summary.json"
    payload = json.loads(summary.read_text())
    for key, wrong in (("roi_mask_mapping", None), ("policy", "NONE"), ("bg_alpha", 1.0), ("seed", 0)):
        summary.write_text(json.dumps({**payload, key: wrong}))
        with pytest.raises(ValueError, match="Seed 2"):
            gc_eval.resolve_verified_fold_c_checkpoints(s1_dir, v3_root)
