import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
import torch
from hmr_convnext_eval import replace_labels
from hmr_convnext_models import ARMS, Fusion, fit_ridge, standard
from hmr_convnext_predict import predict_arrays
from hmr_convnext_stats import weighted_effects
from hmr_local_stats import image_features
from sklearn.linear_model import Ridge


def test_not_learned_from_target():
    a = np.array([[1], [3], [50], [50]], dtype="float32")
    v = standard(a, [0, 1], [2, 3])
    assert v[2] == 2 and v[3] == 1
    assert (v[1] == 5).all()


def test_weighted_ridge_roundtrip(tmp_path):
    rng = np.random.default_rng(8)
    y = np.r_[np.arange(21), np.arange(21), 0, 0, 1]
    w = len(y) / (21 * np.bincount(y))
    x = rng.normal(size=(51, 768)).astype("float32")
    g = rng.normal(size=(51, 89)).astype("float32")
    a = standard(x, np.arange(45), np.arange(45, 51))
    b = standard(g, np.arange(45), np.arange(45, 51))
    f = tmp_path / "head.npz"
    z = fit_ridge(a, b, y, w, "S_GID", export=f)

    def design(i):
        return np.c_[
            a[i].astype(float) / np.sqrt(768), b[i].astype(float) / np.sqrt(89)
        ]

    ref = Ridge(alpha=1.0, solver="cholesky").fit(
        design(0), np.eye(21)[y], sample_weight=w[y]
    )
    np.testing.assert_allclose(ref.predict(design(1)), z, atol=1e-8)
    with np.load(f) as p:
        np.testing.assert_array_equal(predict_arrays(p, x[45:], g[45:]), z.argmax(1))


def test_labels_keep_scores_and_low_confidence():
    r = {"cls": np.array([2, 1, 0]), "conf": np.array([0.02, 0.8, 0.6])}
    o = replace_labels([r], [r["conf"] >= 0.05], np.array([10, 11]))
    np.testing.assert_array_equal(o[0]["cls"], [2, 10, 11])
    np.testing.assert_array_equal(r["cls"], [2, 1, 0])
    np.testing.assert_array_equal(o[0]["conf"], r["conf"])


def test_paired_zero_effect():
    y = np.arange(21)
    line = image_features(y, y, y, 21)
    a = np.array([[line for _ in ARMS]] * 2)
    z = weighted_effects(a, 100)
    assert np.allclose(z[["delta_pp", "low", "high"]], 0)


def test_fusion_masked_descriptor_has_no_activation():
    net = Fusion().eval()
    assert torch.count_nonzero(net.local(torch.zeros(1, 89))) == 0
    assert net(torch.zeros(3, 768), torch.zeros(3, 89)).shape == (3, 21)
