import importlib
from pathlib import Path

import numpy as np

from coffee_detector.analysis.auliya_local_lab_haar import TARGET, corrected_class, fit_reader, local_features, relabel


def test_local_readers_are_capacity_matched_and_ignore_background():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (84, 88, 3), dtype=np.uint8)
    support = np.zeros(image.shape[:2], bool)
    support[9:-9, 9:-9] = True
    alternate = image.copy()
    alternate[~support] = 0
    x, y = local_features(image, support)
    xx, yy = local_features(alternate, support)
    assert x.shape == y.shape == (88,)
    assert np.allclose(x, xx) and np.allclose(y, yy)
    assert not np.array_equal(x, y)


def test_residual_swaps_only_target_rows_and_zero_is_identity():
    labels = [5, 6, 2, 11, 12]
    group = dict(rows=[0, 1, 2], usable=True, rgb=[0.], offset=[1., .95, -.5])
    zero = dict(mean=[0.], scale=[1.], weights=[[0., 0., 0.], [0., 0., 0.]])
    active = dict(mean=[0.], scale=[1.], weights=[[0., 0., 0.], [-2., 2., 0.]])
    assert relabel(labels, [group], zero).tolist() == labels
    assert relabel(labels, [group], active).tolist() == [6, 5, 2, 11, 12]
    group['usable'] = False
    assert relabel(labels, [group], active).tolist() == labels


def test_small_reader_can_recover_three_labels_from_fixed_offsets():
    x = np.repeat(np.eye(3), 5, axis=0)
    y = np.repeat(TARGET, 5)
    offset = np.tile([.10, .02, 0.], (len(y), 1))
    reader = fit_reader(x, offset, y, np.ones(len(y)))
    assert reader['parameters'] == 12
    assert [corrected_class(reader, p, offset[0], TARGET[0]) for p in np.eye(3)] == list(TARGET)


def test_route_opportunity_does_not_credit_unreachable_ground_truth(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'tools'))
    m = importlib.import_module('auliya_bc_local_lab_haar')
    scenes = {'photo': dict(target=[6] * 5, cls=[5, 5, 0, 6],
                            matched_targets=[dict(row=i, target=6) for i in range(4)],
                            groups=[
                                dict(rows=[0], usable=True, offset=[1., .5, .0]),
                                dict(rows=[1], usable=True, offset=[5., .0, .0]),
                            ])}
    result = m.opportunity(scenes)
    assert result == dict(target_ground_truth=5, matched=4, native_wrong_matched=3,
                          wrong_flippable_by_bound=1, wrong_blocked_by_bound=1,
                          wrong_outside_usable_route=1, native_correct_matched=1)
