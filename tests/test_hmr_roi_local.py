"""Train-only normalization, negative controls, attribution and paired arithmetic."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hmr_res1280_verify import ROW_KEYS, check_manifest, check_rows, compare_folder
from hmr_roi_local_eval import flips
from hmr_roi_local_fit import ARMS, standardize, treatment

ROOT = Path(__file__).resolve().parents[1] / "docs/evidence/auliya-roi-local-2026-12-24"


def test_normalization_uses_supplied_train_moments_and_handles_constant_columns():
    mu = np.array([1.0, 2.0, 7.0])
    sd = np.array([0.0, 1.0, 0.5])
    e = np.array([[1.0, 4.0, 6.0], [2.0, -14.0, 10.0]])
    z = standardize(e, mu, sd)
    torch.testing.assert_close(z, torch.tensor([[0.0, 2.0, -2.0], [5.0, -5.0, 5.0]]))
    torch.testing.assert_close(standardize(e[:1], mu, sd), z[:1])
    with pytest.raises(ValueError):
        standardize(e, mu, np.array([1.0, -1.0, 1.0]))


def test_basic_and_zero_preserve_shape_and_input():
    z = torch.arange(520).reshape(10, 52)
    original = z.clone()
    for arm in ARMS:
        y = treatment(z, arm, 0, "train")
        assert y.shape == z.shape
        if arm == "BASIC":
            assert not torch.count_nonzero(y[:, 17:])
            assert torch.equal(y[:, :17], z[:, :17])
        if arm == "ZERO":
            assert torch.count_nonzero(y) == 0
        if arm == "LOCAL":
            assert torch.equal(y, z)
    assert torch.equal(original, z)


def test_permutation_is_per_row_per_split_without_disturbing_dropout():
    z = torch.arange(5200).reshape(100, 52)
    prior = torch.get_rng_state()
    a = treatment(z, "SHUFFLE", 0, "train")
    b = treatment(z, "SHUFFLE", 1, "train")
    c = treatment(z, "SHUFFLE", 0, "group_a")
    assert torch.equal(prior, torch.get_rng_state())
    assert torch.equal(a, treatment(z, "SHUFFLE", 0, "train"))
    assert not torch.equal(a, b) and not torch.equal(a, c)
    for p in (a, b, c):
        assert not torch.equal(p, z)
        assert torch.equal(p[p[:, 0].argsort()], z)


@pytest.mark.parametrize(
    "arm,seed,part", [("BAD", 0, "train"), ("ZERO", 3, "train"), ("LOCAL", 0, "other")]
)
def test_reject_invalid_condition(arm, seed, part):
    with pytest.raises(ValueError):
        treatment(torch.zeros(5, 52), arm, seed, part)


def test_counts_include_misses_and_omit_extra_classes():
    y = np.array([0, 0, 10, 1, 1, 17, 18, 20])
    a = np.array([0, 1, 21, 0, 1, 0, 18, 21])
    b = np.array([21, 0, 10, 3, 1, 0, 20, 20])
    assert flips(y, a, b) == {"corrected": 2, "damaged": 1, "net": 1, "changed": 4}


def test_feature_files_share_column_definitions_but_not_digests():
    digests = set()
    reference = None
    for name, n in [("train", 2130), ("bc_iso", 382), ("group_a", 1386)]:
        with np.load(ROOT / "inputs" / f"{name}.npz", allow_pickle=False) as z:
            assert str(z["split"]) == name
            digests.add(str(z["crop_sha256"]))
            assert z["values"].shape == (n, 52) and np.isfinite(z["values"]).all()
            cols = z["columns"].tolist()
            if reference is None:
                reference = cols
            assert cols == reference
            assert len(set(cols)) == 52
            assert all(
                k.startswith("i_" if i < 17 else "d_") for i, k in enumerate(cols)
            )
    assert len(digests) == 3


def test_verifier_detects_modified_results(tmp_path):
    a, b = tmp_path / "new", tmp_path / "base"
    for folder in (a, b):
        folder.mkdir()
        pd.DataFrame({"x": [1.0, 2.0]}).to_csv(folder / "x.csv", index=False)
        np.savez(folder / "y.npz", cm=np.zeros((2, 2), dtype=np.int64))
    files = {"x.csv", "y.npz"}
    compare_folder(a, b, files)
    np.savez(a / "y.npz", cm=np.ones((2, 2), dtype=np.int64))
    with pytest.raises(AssertionError):
        compare_folder(a, b, files)
    (b / "x.csv").unlink()
    with pytest.raises(ValueError):
        compare_folder(a, b, files)


def test_check_rows_rejects_partial_and_changed_archives(tmp_path):
    z = {k: np.array([1]) for k in ROW_KEYS}
    meta = {"count": 1, "shapes": [[1280, 1280]]}
    packed = tmp_path / "rows.npz"
    np.savez(packed, **{"0_" + k: v for k, v in z.items()})
    np.savez(tmp_path / "00000.npz", input_hw=meta["shapes"][0], **z)
    check_rows(packed, meta, tmp_path)
    np.savez(
        tmp_path / "00000.npz",
        input_hw=meta["shapes"][0],
        **{**z, "cls": np.array([2])},
    )
    with pytest.raises(AssertionError):
        check_rows(packed, meta, tmp_path)
    with pytest.raises(ValueError):
        check_rows(packed, {"count": 2})


def test_manifest_checks_real_bc_data():
    check_manifest(ROOT.parent / "auliya-1280-2026-12-24", "bc_iso")
