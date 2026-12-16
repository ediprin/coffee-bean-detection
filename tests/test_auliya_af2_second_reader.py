import importlib.util
from pathlib import Path

import numpy as np


def load():
    path = Path(__file__).resolve().parents[1] / 'tools/auliya_af2_second_reader.py'
    spec = importlib.util.spec_from_file_location('second_reader', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_only_confident_mutual_matches_can_switch_either_target_label():
    m = load()
    overlap = np.diag([.92, .91, .95, .89, .94, .96, .97])
    primary_label = np.array([5, 6, 1, 5, 6, 5, 5])
    af_label = np.array([6, 5, 6, 6, 5, 6, 5])
    primary_score = np.array([.30, .25, .4, .5, .24, .5, .8])
    af_score = np.array([.9, .25, .4, .5, .5, .24, .8])
    assert m.route(overlap, primary_label, primary_score, af_label, af_score) == [(0, 0, .92), (1, 1, .91)]
    assert primary_label.tolist() == [5, 6, 1, 5, 6, 5, 5]


def test_ties_and_better_nontarget_matches_are_abstentions():
    m = load()
    labels = np.array([5, 2])
    conf = np.array([.6, .6])
    af_labels = np.array([6, 1])
    assert not m.route(np.array([[.95, .95], [.6, .7]]), labels, conf, af_labels, conf)
    assert not m.route(np.array([[.95, .94], [.97, .5]]), labels, conf, af_labels, conf)
    assert not m.route(np.empty((2, 0)), labels, conf, af_labels[:0], conf[:0])


def test_rescue_damage_are_based_on_fixed_ground_truth_assignment():
    m = load()
    counts = m.transitions(np.array([6, 5, 2, 5, 6]), np.array([5, 5, 2, 6]),
                           np.array([6, 6, 2, 5]), {0: 0, 1: 1, 2: 2, 3: 3})
    assert counts == {(6, 'rescue'): 1, (5, 'damage'): 1, (2, 'both_correct'): 1,
                      (5, 'rescue'): 1, (6, 'both_wrong'): 1}
