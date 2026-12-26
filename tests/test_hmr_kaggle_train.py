"""Test resume with CPU fixtures and the original v2 criterion. Never pretend these are experimental results."""

import random
from types import SimpleNamespace

import hmr_kaggle_train as train
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(8, 21))

    def forward(self, x, g):
        return self.head(torch.cat([x, g], 1))


def fit_small(out, callback, seed=0):
    torch.manual_seed(51)
    np.random.seed(51)
    random.seed(51)
    ds = TensorDataset(torch.randn(42, 4), torch.randn(42, 4), torch.arange(42) % 21)
    loaders = [DataLoader(ds, batch_size=8, shuffle=s) for s in [True, False]]
    job = {"seed": seed, "training": {"epochs": 4, "bg_alpha": 0.35}}
    train.roi_epochs(
        Tiny(), *loaders, torch.ones(21), torch.device("cpu"), out, job, callback
    )


def test_cpu_pause_resume_exact(tmp_path):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()

    def pause(n):
        if n == 2:
            raise train.Pause

    try:
        fit_small(a, lambda n: None)
        with pytest.raises(train.Pause):
            fit_small(b, pause)
        with pytest.raises(ValueError, match="Wrong ROI"):
            fit_small(b, pause, 1)
        seen = []
        fit_small(b, seen.append)
        assert seen == [3]
        assert (a / "roi_v2_training_log.csv").read_bytes() == (
            b / "roi_v2_training_log.csv"
        ).read_bytes()
        for name in ("best_roi_v2.pt", "last_roi_v2.pt"):
            v, w = (
                torch.load(p / name, map_location="cpu", weights_only=True)
                for p in (a, b)
            )
            for k, value in v["model"].items():
                torch.testing.assert_close(value, w["model"][k], atol=0, rtol=0)
    finally:
        torch.set_num_threads(old)


def test_yolo_resume_uses_last_and_keeps_schedule(tmp_path, monkeypatch):
    checked = []
    out = tmp_path / "detector_2"
    best = out / "run/weights/best.pt"
    last = out / "run/weights/last.pt"
    best.parent.mkdir(parents=True)
    weights = tmp_path / "base.pt"
    schedule = {
        "seed": 2,
        "epochs": 80,
        "imgsz": 640,
        "mask_ratio": 2,
        "multi_scale": 0.0,
    }

    class Dummy:
        def __init__(self, source, task):
            self.ckpt = {"epoch": 3, "optimizer": {"step": 1}}
            self.trainer = SimpleNamespace(
                last=last,
                best=best,
                args=SimpleNamespace(**schedule),
                epoch=4,
                stop=False,
            )
            checked.append(source)

        def add_callback(self, event, cb):
            assert event == "on_model_save"
            self.cb = cb

        def train(self, **kw):
            assert all(kw[k] == v for k, v in schedule.items())
            assert kw["resume"] == (str(last) if last.exists() else False)
            best.write_bytes(b"placeholder")
            last.write_bytes(b"placeholder")
            self.cb(self.trainer)

    monkeypatch.setattr(train, "YOLO", Dummy)
    monkeypatch.setattr(train, "verify_checkpoint", lambda *args: None)
    pipe = SimpleNamespace(
        _ensure_runtime=lambda path: None, trainer_class=lambda *args: None
    )
    job = {"training": schedule, "seed": 2}
    steps = []
    for _ in range(2):
        train.train_detector(
            pipe,
            out,
            tmp_path / "data.yaml",
            {"train": {}, "val": {}},
            job,
            "0",
            weights,
            steps.append,
        )
    assert checked == [str(weights), str(last)]
    assert steps == [5, 5]
