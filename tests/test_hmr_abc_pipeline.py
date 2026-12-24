"""Contract and arithmetic checks for the cross-fold confirmation path."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hmr_abc_author import combine
from hmr_abc_detector_eval import policies
from hmr_abc_gpu import checked_pipeline, checkpoint, gpu, task
from hmr_abc_weights import macro, stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence/auliya-abc-2026-12-24"


def test_holdout_data_not_read_by_preflight():
    j = json.loads((ROOT / "verification/preflight.json").read_text())
    pipe = checked_pipeline()
    assert not j["test_photos_read"] and not j["trained"]
    assert [a["fold"] for a in j["folds"]] == list("ABC")
    for fold in j["folds"]:
        assert len(fold["jobs"]) == 6
        for job in fold["jobs"]:
            assert job == task(pipe, fold["fold"], job["seed"], job["component"])
    with pytest.raises(RuntimeError):
        gpu(-1)


def test_cannot_evaluate_using_another_fold_or_seed(tmp_path):
    pipe = checked_pipeline()
    params = SimpleNamespace(fold="B", work=tmp_path)
    dest = tmp_path / "B/roi_0"
    dest.mkdir(parents=True)
    for f, s in [("A", 0), ("B", 1), ("C", 2)]:
        job = task(pipe, f, s, "roi")
        (dest / "job.json").write_text(json.dumps(job))
        (dest / "complete.json").write_text(
            json.dumps({"job": job, "test_photos_read": False})
        )
        with pytest.raises(ValueError, match="origin"):
            checkpoint(params, pipe, "roi", 0)


def test_detector_eligibility_and_score_controls():
    p = np.zeros((1, 21))
    p[0, 7] = 1
    yolo = np.zeros_like(p)
    yolo[0, 2] = 0.91
    row = {"cls": np.array([2, 1]), "conf": np.array([0.91, 0.03]), "s1": yolo}
    table = dict(policies([row], p))
    assert set(table) == {"LABEL", "ROI", "MIX"}
    assert table["LABEL"][0]["conf"][0] == 0.91
    assert table["ROI"][0]["conf"][0] == 1
    assert table["MIX"][0]["conf"][0] == pytest.approx(0.55)
    for value in table.values():
        np.testing.assert_array_equal(value[0]["cls"], [7, 1])
        assert value[0]["conf"][1] == 0.03
    np.testing.assert_array_equal(row["cls"], [2, 1])
    with pytest.raises(ValueError):
        list(policies([row], np.zeros((2, 21))))


def test_weighting_agrees_with_independent_calculation():
    rng = np.random.default_rng(2412)
    y = np.arange(105) % 21
    pred = rng.integers(0, 21, size=105)
    group = np.arange(len(y)) // 5
    weights = rng.exponential(size=(5, 21))
    expected = [
        f1_score(
            y, pred, labels=list(range(18)), average="macro", sample_weight=w[group]
        )
        for w in weights
    ]
    np.testing.assert_allclose(macro(stats(y, pred, group), weights), expected)


def test_only_grouped_author_results_are_included():
    paired = pd.read_csv(ROOT / "source/author_runs.csv").rename(
        columns={"fold": "uji"}
    )
    original = paired.drop(columns="mask_map5095_agnostic")
    other = (
        paired.drop(columns=["mask_map5095_18", "mask_map5095_21"])
        .rename(columns={"mask_map5095_agnostic": "mask_map5095"})
        .assign(taksonomi_latih=21)
    )
    detail, _ = combine(original, pd.concat([other, other.assign(uji="acak")]))
    assert len(detail) == 18
    with pytest.raises(ValueError):
        combine(original, other.iloc[1:])
