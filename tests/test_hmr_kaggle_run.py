"""Check the real input protocol, state machine and downloads without external traffic."""

import hashlib
from types import SimpleNamespace

import pytest
from hmr_kaggle_data import inventory
from hmr_kaggle_run import required_file, restore_work, tasks
from hmr_kaggle_transfer import atomic, note, package


def test_manifest_and_schedule():
    keys = inventory()
    assert len(keys) == 4292 and sum(g == "A" for _, g in keys.values()) == 2702
    assert tasks() == [
        ("detector", 0),
        ("roi", 0),
        ("detector", 1),
        ("roi", 1),
        ("detector", 2),
        ("roi", 2),
        ("evaluation", 0),
        ("evaluation", 1),
        ("evaluation", 2),
    ]


def test_do_not_load_unverified_pretrained_weights(tmp_path):
    src = tmp_path / "inputs"
    src.mkdir()
    file = src / "demo.pt"
    file.write_bytes(b"wrong")
    args = (
        file.name,
        hashlib.sha256(b"right").hexdigest(),
        [],
        src,
        tmp_path / "torch",
    )
    with pytest.raises(RuntimeError, match="Internet"):
        required_file(*args)
    file.write_bytes(b"right")
    assert required_file(*args).read_bytes() == b"right"


def test_holdout_status_and_resume_guard(tmp_path):
    info = {
        "torch": "fixture",
        "torchvision": "fixture",
        "ultralytics": "fixture",
        "schedule": [{}],
        "fold": "A",
        "runner_sha256": "test",
    }
    work = tmp_path / "run"
    atomic(work / "A/runtime.json", note(info))
    package(work, "A", tmp_path / "prior", "PAUSED", "before_detector_0")
    args = SimpleNamespace(
        work=tmp_path / "new", out=tmp_path / "out", resume=tmp_path / "prior", fold="A"
    )
    assert restore_work(args, info) == set()
    args.work = tmp_path / "bad"
    with pytest.raises(ValueError, match="Resume"):
        restore_work(args, {**info, "runner_sha256": "different"})
