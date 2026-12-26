"""Synthetic bytes test transport, never model quality."""

import json
from zipfile import ZipFile

import pytest
from hmr_kaggle_transfer import (
    FIELDS,
    SEEDS,
    atomic,
    bundle_name,
    checkpoint_map,
    digest,
    note,
    package,
    prefix,
    restore,
    table,
)


def partial(tmp_path):
    w = tmp_path / "work"
    atomic(w / "A/runtime.json", note({"test": True}))
    d = w / "A/detector_0"
    job = {"fold": "A", "component": "detector", "seed": 0}
    atomic(d / "job.json", note(job))
    atomic(d / "run/weights/best.pt", b"test-best")
    atomic(d / "run/weights/last.pt", b"test-last")
    atomic(d / "run/results.csv", b"epoch,x\n1,0.98")
    atomic(d / "other.txt", b"exclude")
    atomic(d / "run/train.jpg", b"no photos")
    return w


def test_round_trip_and_reports_only(tmp_path):
    work = partial(tmp_path)
    out = tmp_path / "output"
    meta = package(work, "A", out, "PAUSED", "detector_0")
    assert len(meta["files"]) == 7 and len(list(out.iterdir())) == 3
    with ZipFile(out / bundle_name("A")) as z:
        assert not any(p.endswith((".jpg", ".pt", "other.txt")) for p in z.namelist())
    dest = tmp_path / "mirror"
    restore(out, "A", dest, layout="gpu")
    assert (dest / "A/detector_0/run/weights/last.pt").read_bytes() == b"test-last"
    drive = tmp_path / "drive"
    restore(out, "A", drive, full=True)
    assert (
        drive / prefix("A") / "seed_0/T1_HAAR/weights/best.pt"
    ).read_bytes() == b"test-best"
    (out / bundle_name("A", "MODEL", 0)).unlink()
    _, missing = restore(out, "A", tmp_path / "partial")
    assert missing == [bundle_name("A", "MODEL", 0)]
    with pytest.raises(ValueError, match="kurang"):
        restore(out, "A", tmp_path / "fail", layout="gpu")
    with pytest.raises(ValueError, match="Incomplete fold"):
        package(work, "A", out, "COMPLETE", "invalid")


def test_corrupt_or_mixed_output_rejected(tmp_path):
    work = partial(tmp_path)
    out = tmp_path / "output"
    package(work, "A", out, "PAUSED", "detector_0")
    file = out / bundle_name("A", "MODEL", 0)
    with ZipFile(file) as z:
        path = z.namelist()[0]
    with ZipFile(file, "w") as z:
        z.writestr(path, b"test-fake")
    with pytest.raises(ValueError, match="Digest"):
        restore(out, "A", tmp_path / "failed", full=True)
    assert not (tmp_path / "failed").exists()
    with ZipFile(file, "a") as z:
        z.writestr("../outside", b"bad")
    with pytest.raises(ValueError, match="Unexpected ZIP"):
        restore(out, "A", tmp_path / "failed", full=True)
    assert not (tmp_path / "outside").exists()
    with pytest.raises(ValueError):
        restore(out, "B", tmp_path / "failed", layout="gpu")


def test_unzipped_input_and_stale_best(tmp_path):
    w = partial(tmp_path)
    out = tmp_path / "output"
    package(w, "A", out, "PAUSED", "detector_0")
    unpack = tmp_path / "unpack"
    for z in out.glob("*.zip"):
        with ZipFile(z) as src:
            for key in src.namelist():
                atomic(unpack / key, src.read(key))
    restore(unpack, "A", tmp_path / "mirror", layout="gpu")
    d = w / "A/detector_0"
    atomic(
        d / "complete.json",
        note({"job": json.loads((d / "job.json").read_text()), "sha256": "bad"}),
    )
    with pytest.raises(ValueError, match="Best changed"):
        checkpoint_map(w, "A")


def test_full_fold_layout(tmp_path):
    w = partial(tmp_path)
    out = tmp_path / "output"
    weights = {}
    for s in SEEDS:
        for kind, name in [
            ("detector", "run/weights/best.pt"),
            ("roi", "best_roi_v2.pt"),
        ]:
            d = w / "A" / f"{kind}_{s}"
            job = {"fold": "A", "component": kind, "seed": s}
            atomic(d / "job.json", note(job))
            atomic(d / name, note(job))
            h = digest(d / name)
            weights[kind, s] = h
            atomic(d / "complete.json", note({"job": job, "sha256": h}))
    for s in SEEDS:
        d = w / "A" / f"evaluation_{s}"
        atomic(
            d / "complete.json",
            note(
                {
                    "fold": "A",
                    "detector_seed": s,
                    "detector": weights["detector", s],
                    "roi_by_seed": {r: weights["roi", r] for r in SEEDS},
                }
            ),
        )
        rows = []
        for policy in ["YOLO", "ROI", "MIX", "LABEL"]:
            for r in [-1] if policy == "YOLO" else SEEDS:
                row = dict.fromkeys(FIELDS, 0)
                row.update(
                    policy=policy,
                    fold="A",
                    total=1160,
                    correct=1160,
                    seed=r,
                    detector_seed=s,
                )
                rows.append(row)
        atomic(d / "results/metrics.csv", table(rows))
    meta = package(w, "A", out, "COMPLETE", "finished")
    assert len(meta["done"]) == 9
    restore(out, "A", tmp_path / "drive", full=True)
    assert len((w / "A/summary.csv").read_text().splitlines()) == 5
    assert len((w / "A/per_detector.csv").read_text().splitlines()) == 13
