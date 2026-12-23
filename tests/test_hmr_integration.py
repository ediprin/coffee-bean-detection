"""Guard the main decision, grouped inference and alignment logic."""

import numpy as np
import pandas as pd
import pytest
from hmr_integrate_capture import check
from hmr_integrate_contrasts import comparisons, reweight, tag
from hmr_integrate_eval import variants
from hmr_integrate_fit import loss, ridge, temperature
from hmr_integrate_geometry import summarize


def test_reject_unexpected_checkpoint(tmp_path):
    (tmp_path / "rgb.pt").write_bytes(b"not a model")
    with pytest.raises(ValueError):
        check("rgb", tmp_path)


def test_keep_geometry_and_align_only_selected_rows():
    r = {
        "cls": np.array([2, 1, 3]),
        "conf": np.array([0.04, 0.83, 0.12]),
        "s1": np.eye(21)[[1, 3]] * np.array([[0.83], [0.12]]),
        "box": np.ones((1, 3)),
        "mask": np.ones((1, 3)),
    }
    df = pd.DataFrame(
        [["full", "raw", "SCL", 0.1]], columns=["study", "view", "arm", "temperature"]
    )
    z = np.eye(21)[[4, 5]]
    native, fix, mix = list(variants("rgb", [r], df, {"rgb_full_raw_SCL": z}))
    assert native[1][0]["cls"].tolist() == [2, 1, 3]
    assert fix[1][0]["cls"].tolist() == [2, 4, 5]
    for f in ["conf", "box", "mask"]:
        assert fix[1][0][f] is r[f]
    assert mix[1][0]["cls"].tolist() == [2, 4, 5]
    assert mix[1][0]["conf"][0] == 0.04 and mix[1][0]["conf"][2] > 0.25


def test_temp_decreases_training_loss():
    y = np.arange(21)
    z = np.eye(21)
    assert loss(z, y, temperature(z, y)) < loss(z, y, 1)


def test_withheld_features_do_not_change_fit(tmp_path):
    rng = np.random.default_rng(20)
    y = np.tile(np.arange(21), 3)
    x = (rng.normal(size=(65, 768)), rng.normal(size=(65, 89)))
    keep = np.arange(89) >= 10
    ax = np.arange(len(y))
    dst = np.arange(len(y), 65)
    ridge(x, y, ax, dst, keep, tmp_path / "first.npz")
    x[0][dst] += 18
    x[1][dst] += 25
    ridge(x, y, ax, dst, keep, tmp_path / "last.npz")
    with np.load(tmp_path / "first.npz") as a, np.load(tmp_path / "last.npz") as b:
        for k in a.files:
            np.testing.assert_array_equal(a[k], b[k])
        assert np.count_nonzero(a["beta"][768:778]) == 0


def test_shared_weights_reproduce_macro():
    data = np.ones((2, 3, 18))
    data[1, 0, :] = 0
    z = reweight(data, np.array([[1, 1], [4, 1], [0, 1]]))
    np.testing.assert_allclose(z, [[0.5] * 3, [0.8] * 3, [0] * 3])


def test_prespecified_contrasts_present():
    contrasts = set(comparisons())
    m = tag("haar_mask2", "SCL")
    assert ("vs_native", m, tag("haar_mask2")) in contrasts
    assert ("both_vs_RGB", m, tag("rgb", "SCL")) in contrasts
    assert ("add_local", m, tag("haar_mask2", "SC")) in contrasts
    assert (
        "attenuate_background",
        tag("haar_mask2", "SCL", "fixed", "masked"),
        m,
    ) in contrasts


def test_geometry_uses_common_intersection(tmp_path):
    df = pd.DataFrame({"block": [1, 2, 3], "class_id": [1, 1, 4]})
    for k in ["rgb", "haar", "mask2", "haar_mask2"]:
        for key in ["box", "mask"]:
            df[k + "_" + key] = [0.6, 0.8, 0.85]
    df.loc[0, ["rgb_mask", "rgb_box"]] = np.nan
    summarize(df, tmp_path)
    m = pd.read_csv(tmp_path / "geometry_summary.csv")
    assert (m.loc[m.group == "18", "n"] == 2).all() and (
        m.loc[m.group == "local", "n"] == 1
    ).all()
    assert (m.rgb_pp == 0).all()
