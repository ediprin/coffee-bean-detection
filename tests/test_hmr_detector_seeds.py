"""Seed checks must not silently substitute training runs or use Group A."""

import json
from pathlib import Path

import pytest
import torch
from hmr_detector_seeds import (
    ARM,
    GT,
    T1_HAAR_SHA,
    _sha256,
    audit,
    check_arguments,
    preflight_seed,
    source_hash,
    verify_checkpoint,
)


@pytest.fixture(scope="module")
def pipe():
    return audit.load_pipeline()[0]


def test_report_matches_pipeline_and_training_data(pipe):
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/evidence/auliya-1280-2026-12-24/seed_audit.json"
    )
    data = json.loads(path.read_text())
    assert data["source_sha"] == source_hash()
    assert data["development_contract"] == pipe.CONTRACT_SHA
    assert data["gt_sha256"] == _sha256(GT)
    assert data["checkpoint_seed0"] == T1_HAAR_SHA
    assert (
        data["trained_by_audit"] is False and data["test_images_read_by_audit"] is False
    )
    assert data["development_photos"] == {"train": 676, "validation": 119}
    fields = check_arguments(pipe, data["verified_seed0_schedule"], 0, ARM, "NONE")
    for seed in data["planned_detector_seeds"]:
        assert pipe.schedule(seed) == {**fields, "seed": seed}


@pytest.mark.parametrize(
    "field,value",
    [("imgsz", 1280), ("seed", 2), ("mask_ratio", 4), ("multi_scale", 0.5)],
)
def test_schedule_changes_fail(pipe, field, value):
    with pytest.raises(ValueError, match="fields"):
        check_arguments(pipe, {**pipe.schedule(1), field: value}, 1, ARM, "NONE")


def test_iso_is_inference_only_here(pipe):
    with pytest.raises(ValueError, match="transform"):
        check_arguments(pipe, pipe.schedule(0), 0, ARM, "ISO")


def test_unverified_weights_never_loaded(pipe, tmp_path, monkeypatch):
    bad = tmp_path / "wrong.pt"
    bad.write_bytes(b"wrong file")
    monkeypatch.setattr(
        torch, "load", lambda *a, **k: pytest.fail("Unverified weights loaded")
    )
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        verify_checkpoint(bad, T1_HAAR_SHA, pipe, 0)


def test_fit_requires_new_seed_and_cuda(pipe, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError):
        preflight_seed(pipe, 0)
    with pytest.raises(RuntimeError, match="CUDA"):
        preflight_seed(pipe, 1)
