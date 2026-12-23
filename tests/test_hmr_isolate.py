import numpy as np
import pandas as pd
from hmr_isolate_eval import effects, labels, mapping
from hmr_isolate_fit import feature_sets, fit
from hmr_local_features import features
from sklearn.linear_model import Ridge


def small_data():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        [features((rng.integers(0, 240, (64, 64, 3), dtype=np.uint8), np.ones(4)))[0]]
    )
    masks = feature_sets(frame.columns)
    x = rng.normal(size=(92, 89)).astype(np.float32)
    z = rng.normal(size=(92, 768)).astype(np.float32)
    data = {
        "sem": z,
        "sem640": z.copy(),
        "S_GID": x,
        "S_U": x.copy(),
        "hand640": x.copy(),
    }
    tab = pd.DataFrame({"class_id": np.tile(np.arange(21), 4)})
    tr = np.arange(65)
    return data, tab, masks, tr, np.arange(65, 92)


def test_partition_and_fixed_penalty():
    data, t, masks, i, j = small_data()
    p = fit(data, t, masks, i, j, "core")
    assert masks["SG"].sum() == 37 and masks["SL"].sum() == 52
    assert (masks["SL"] ^ masks["SG"]).all()
    assert masks["S_color"].sum() == 27 and masks["S_shape"].sum() == 10
    y = t.class_id.to_numpy()[i]
    target = np.eye(21)[y]

    def norm(z):
        a = z.astype(float)
        return (
            np.clip((a - a[i].mean(0)) / a[i].std(0).clip(1e-5), -5, 5)
            .astype("float32")
            .astype(float)
        )

    for key in ("S", "SG", "SL", "SGL", "SL_color"):
        design = np.c_[
            norm(data["sem"]) / np.sqrt(768),
            norm(data["S_GID"])[:, masks[key]] / np.sqrt(89),
        ]
        ref = Ridge(alpha=1, solver="cholesky").fit(
            design[i], target, sample_weight=len(y) / (21 * np.bincount(y)[y])
        )
        np.testing.assert_array_equal(p[key], ref.predict(design[j]).argmax(1))


def test_counterfactual_identical_inputs():
    data, t, masks, i, j = small_data()
    first = fit(data, t, masks, i, j, "core")
    variants = fit(data, t, masks, i, j, "resolution")
    for arm, val in variants.items():
        np.testing.assert_array_equal(val, first["S" if arm == "S640" else "SGL"])


def test_target_label_invariance():
    args = small_data()
    orig = fit(*args, "core")
    args[1].loc[65:, "class_id"] = 0
    test = fit(*args, "core")
    for k in test:
        np.testing.assert_array_equal(orig[k], test[k])


def test_frozen_pairs_false_positives_and_misses():
    row = {
        "gt": np.array([0, 1]),
        "conf": np.array([0.22, 0.6, 0.7, 0.01]),
        "box": np.array([[0.96, 0.04, 0.01, 0.1], [0.0, 0.8, 0.05, 0.1]]),
    }
    arrays = [row]
    flags = [row["conf"] >= 0.05]
    high = mapping(arrays, ["photo"], flags, 0.25)
    low = mapping(arrays, ["photo"], flags, 0.2)
    np.testing.assert_array_equal(high.class_id, [0, 1, 21])
    np.testing.assert_array_equal(high.roi, [-1, 1, 2])
    np.testing.assert_array_equal(
        labels(high.roi.to_numpy(), np.array([0, 1, 2])), [21, 1, 2]
    )
    np.testing.assert_array_equal(low.roi, [0, 1, 2])


def test_paired_zero_effect():
    y = np.arange(21)
    t = pd.DataFrame({"class_id": y, "block90": y // 3})
    out = effects(t, [{"SG": y, "SGL": y}], {}, reps=81)
    assert len(out) == 2 and all(
        v["delta_pp"] == v["low_pp"] == v["high_pp"] == 0 for v in out
    )
