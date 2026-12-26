"""Validate both notebook editions and optionally exercise real YOLO resume on CPU."""

import base64
import hashlib
import json
import os
import shutil
import zlib
from pathlib import Path

import pytest
from hmr_kaggle_notebook import HASH, URL, build
from hmr_kaggle_pack import ARCHIVE, ROOT, freeze


def test_notebook_editions_use_same_snapshot(tmp_path):
    new = tmp_path / "test.zip"
    freeze(new)
    assert new.read_bytes() == ARCHIVE.read_bytes()
    assert hashlib.sha256(new.read_bytes()).hexdigest() == HASH
    lightweight = build(False)
    assert lightweight == json.loads(
        (ROOT / "notebooks/Auliya_ABC_Kaggle.ipynb").read_text()
    )
    assert URL in "".join(lightweight["cells"][4]["source"])
    full = build(True)
    assert len(full["cells"]) == 10
    for left, right in zip(full["cells"], lightweight["cells"], strict=True):
        if left["id"] != "sumber":
            assert left == right
    source = "".join(full["cells"][4]["source"]).split("if hashlib.sha256(payload)")[0]
    encoded = source.split('"""')[1]
    assert zlib.decompress(base64.b64decode(encoded)) == new.read_bytes()


@pytest.mark.skipif(
    "KAGGLE_TEST_DEVELOPMENT" not in os.environ,
    reason="Optional local 12-image CPU smoke test",
)
def test_small_cpu_detector_resume(tmp_path, monkeypatch):
    # Deliberately use a throw-away random initialization, two epochs and 128px.
    # No official training marker or performance measurement is produced.
    import hmr_kaggle_train as k
    import torch
    from ultralytics import YOLO

    d = Path(os.environ["KAGGLE_TEST_DEVELOPMENT"])
    dest = tmp_path / "dev"
    dest.mkdir()
    shutil.copyfile(d / "data.yaml", dest / "data.yaml")
    p = k.checked_pipeline()
    paths = {}
    for key in ["train", "val"]:
        names = (d / (key + ".txt")).read_text().splitlines()[:6]
        assert len(names) == 6
        for n in names:
            image = Path(n)
            label = Path(n.replace("/images/", "/labels/")).with_suffix(".txt")
            for f in (image, label):
                assert f.parts[0] == "source" and ".." not in f.parts
                (dest / f).parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(d / f, dest / f)
        (dest / (key + ".txt")).write_text("\n".join(names) + "\n")
        paths[key] = p.paths_for(dest / "data.yaml", key)
    weights = tmp_path / "scratch.pt"
    YOLO("yolo26s-seg.yaml", task="segment").save(str(weights))
    cfg = {
        **p.schedule(0),
        "epochs": 2,
        "batch": 2,
        "workers": 0,
        "imgsz": 128,
        "amp": False,
        "warmup_epochs": 0.0,
        "close_mosaic": 0,
        "verbose": False,
    }

    def base_only(path):
        assert path == weights

    def verify(path, h, pipe, seed):
        assert path.is_relative_to(tmp_path)
        ckpt = torch.load(path, weights_only=False, map_location="cpu")
        assert (
            ckpt["train_args"]["mask_ratio"] == 2 and ckpt["train_args"]["imgsz"] == 128
        )
        assert (
            type(ckpt["ema"] if ckpt["ema"] is not None else ckpt["model"]).__name__
            == "HaarMask2Model"
        )

    monkeypatch.setattr(p, "_ensure_runtime", base_only)
    monkeypatch.setattr(k, "verify_checkpoint", verify)

    def halt(i):
        assert i == 1
        raise k.Pause

    args = (
        p,
        tmp_path / "detector_0",
        dest / "data.yaml",
        paths,
        {"training": cfg, "seed": 0},
        "cpu",
        weights,
    )
    with pytest.raises(k.Pause):
        k.train_detector(*args, halt)
    assert k.train_detector(*args, lambda n: None).exists()
    assert len((tmp_path / "detector_0/run/results.csv").read_text().splitlines()) == 3
