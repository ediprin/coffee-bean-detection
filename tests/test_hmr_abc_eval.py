"""Analytic checks on the fold decision and 21 vs 18 scoring convention."""

import numpy as np
import pandas as pd
import pytest
from hmr_abc_eval import contrast, counts, summarize
from sklearn.metrics import f1_score


def test_extra_labels_still_change_primary_f1():
    y = np.arange(21)
    p = y.copy()
    p[18] = 0
    m, classes = counts(y, p)
    assert m["correct18"] == 18
    assert m["macro18"] == pytest.approx((17 + 2 / 3) / 18)
    assert classes[0]["fp"] == 1
    assert m["macro21"] == pytest.approx(f1_score(y, p, average="macro"))
    p[0] = 18
    m, _ = counts(y, p)
    assert m["correct18"] == 17 and m["macro18"] == pytest.approx(17 / 18)
    assert m["holes"] == 0.5


def test_pairs_account_for_all_switches():
    y = np.arange(21)
    new = y.copy()
    base = y.copy()
    new[[1, 9, 20]] = 5
    base[[4, 9, 10, 19]] = 7
    c = contrast(y, new, base, counts(y, new)[0], counts(y, base)[0])
    assert (c["gain"], c["loss"], c["net"], c["changed18"]) == (2, 1, 1, 4)
    with pytest.raises(ValueError):
        counts(y, np.full(21, 21))
    assert np.isnan(counts(y[:3], y[:3])[0]["normal"])


@pytest.mark.parametrize(
    "last_seed_deltas,net,verdict",
    [
        ([0.2, 0.1, -0.1], 1, True),
        ([0.2, 0.1, -0.1], 0, False),
        ([4, -0.1, -0.1], 1, False),
        ([0.2, 0.1, -5], 1, False),
    ],
)
def test_requires_three_positive_folds_with_seed_agreement(
    last_seed_deltas, net, verdict
):
    rows = []
    for f in "ABC":
        for i in range(3):
            rows.append(
                {
                    "fold": f,
                    "role": "test",
                    "set": "official",
                    "seed": i,
                    "view": "NATIVE",
                    "comparison": "SCALE-NATIVE",
                    "macro18_pp": last_seed_deltas[i] if f == "C" else 1.0,
                    "net": net if f == "C" else 1,
                }
            )
    pairs = pd.DataFrame(rows)
    metrics = pairs.drop(columns=["comparison"]).assign(mode="NATIVE")
    rule = summarize(metrics, pairs)[-1]
    assert rule["official"]["SCALE-NATIVE"]["consistent"] is verdict


def test_every_saved_metric_against_predictions():
    from pathlib import Path

    from hmr_abc_verify import recheck_detect, recheck_scores

    abc = Path(__file__).resolve().parents[1] / "docs/evidence/auliya-abc-2026-12-24"
    assert recheck_scores(abc)["crop_metric_rows"] == 486
    assert recheck_detect(abc) == {"detector_rows_checked": 37, "a_test_all": 1352}


def test_error_counts_average_over_seeds_and_keep_agreement_separate():
    from hmr_abc_errors import directions

    frame = pd.DataFrame(
        {"y": [0, 0, 0, 0], "a": [1, 1, 0, 2], "b": [1, 1, 0, 1], "c": [1, 0, 0, 2]}
    )
    table = directions(
        "fixture", "A", frame, ["a", "b", "c"], ["truth", "rival", "missed", "unused"]
    )
    r = next(rec for rec in table if rec["assigned"] == 1)
    assert r["mean"] == 2
    assert (r["majority_count"], r["unanimous_count"]) == (2, 1)
